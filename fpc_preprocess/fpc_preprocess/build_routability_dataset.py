"""
Build a layout-level routability dataset from existing FlexChip layout libraries.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np

from routability_metrics import (
    ROUTE_RAW_METRIC_FIELDS,
    ROUTE_SCORE_WEIGHTS,
    build_component_net_metadata,
    finalize_route_scores,
    load_route_reference,
    score_layout_routability,
)
from stress_pipeline_common import read_jsonl, utc_now, write_csv, write_json


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Build a grouped-split routability surrogate dataset.")
    p.add_argument(
        "--layout-glob",
        action="append",
        default=[],
        help="Glob relative to the v3 layout input directory. Defaults to layouts_*.jsonl.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional maximum unique-layout count for smoke runs.",
    )
    p.add_argument("--split-seed", type=int, default=42, help="Grouped split seed.")
    p.add_argument(
        "--extra-split-seed",
        action="append",
        type=int,
        default=[],
        help="Additional grouped split seeds to materialize in the same dataset.",
    )
    p.add_argument("--val-fraction", type=float, default=0.15, help="Validation group fraction.")
    p.add_argument("--test-fraction", type=float, default=0.15, help="Test group fraction.")
    p.add_argument("--min-val-groups", type=int, default=8, help="Minimum validation group count.")
    p.add_argument("--min-test-groups", type=int, default=8, help="Minimum test group count.")
    p.add_argument(
        "--out-dir",
        default=str(PIPELINE_ROOT / "routability_dataset_v5_legal_footprint"),
        help="Output dataset directory.",
    )
    p.add_argument(
        "--allow-invalid",
        action="store_true",
        help="Keep illegal layouts in the dataset. Default is legal-only.",
    )
    p.add_argument(
        "--route-reference-csv",
        default="",
        help=(
            "Optional frozen sample_index.csv used as the percentile reference. "
            "Default: use the primary grouped train split only."
        ),
    )
    p.add_argument(
        "--emit-hetero-graph",
        action="store_true",
        help="Also write component-pad-net-region hetero_graphs.pt samples for the new physical GNN.",
    )
    p.add_argument(
        "--hetero-region-grid",
        type=int,
        default=12,
        help="Coarse board-region grid used by --emit-hetero-graph.",
    )
    return p


def collect_layout_rows(layout_dir: Path, globs: list[str], limit: int) -> tuple[list[dict], list[str]]:
    """Load unique layouts from JSONL files, preserving first-seen records."""
    patterns = globs or ["layouts_*.jsonl"]
    files: list[Path] = []
    for pattern in patterns:
        files.extend(sorted(layout_dir.glob(pattern)))
    files = sorted({path.resolve() for path in files})

    rows: list[dict] = []
    seen_ids: set[str] = set()
    for path in files:
        for row in read_jsonl(path):
            layout_id = str(row.get("layout_id", "") or "")
            if not layout_id or layout_id in seen_ids:
                continue
            row = dict(row)
            row["_layout_source_file"] = path.name
            rows.append(row)
            seen_ids.add(layout_id)
            if limit > 0 and len(rows) >= limit:
                return rows, [path.name for path in files]
    return rows, [path.name for path in files]


def build_grouped_split(
    group_ids: list[str],
    seed: int,
    val_fraction: float,
    test_fraction: float,
    min_val_groups: int,
    min_test_groups: int,
) -> dict:
    """Create a train/val/test split on layout groups."""
    unique_groups = sorted(set(group_ids))
    rng = random.Random(seed)
    rng.shuffle(unique_groups)

    n_groups = len(unique_groups)
    if n_groups == 0:
        return {
            f"split_layout_grouped_seed{seed}": {
                "train": [],
                "val": [],
                "test": [],
                "train_group_ids": [],
                "val_group_ids": [],
                "test_group_ids": [],
            }
        }

    n_val = max(1, int(round(val_fraction * n_groups)))
    n_test = max(1, int(round(test_fraction * n_groups)))
    if n_groups >= 3:
        n_val = max(n_val, min(min_val_groups, max(1, n_groups // 5)))
        n_test = max(n_test, min(min_test_groups, max(1, n_groups // 5)))

    while n_val + n_test >= n_groups:
        if n_val >= n_test and n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            break

    val_group_ids = sorted(unique_groups[:n_val])
    test_group_ids = sorted(unique_groups[n_val:n_val + n_test])
    train_group_ids = sorted(unique_groups[n_val + n_test:])

    val_group_set = set(val_group_ids)
    test_group_set = set(test_group_ids)
    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for idx, group_id in enumerate(group_ids):
        if group_id in test_group_set:
            test_idx.append(idx)
        elif group_id in val_group_set:
            val_idx.append(idx)
        else:
            train_idx.append(idx)

    split_key = f"split_layout_grouped_seed{seed}"
    return {
        split_key: {
            "train": train_idx,
            "val": val_idx,
            "test": test_idx,
            "train_group_ids": train_group_ids,
            "val_group_ids": val_group_ids,
            "test_group_ids": test_group_ids,
            "group_counts": {
                "train": len(train_group_ids),
                "val": len(val_group_ids),
                "test": len(test_group_ids),
            },
        }
    }


def main() -> None:
    args = make_parser().parse_args()
    hetero_builder = None
    hetero_manifest = None
    torch_mod = None
    if args.emit_hetero_graph:
        try:
            import torch as torch_mod  # type: ignore[no-redef]
            from physical_hetero_graph import build_layout_physical_hetero_data, hetero_manifest as make_hetero_manifest
        except ImportError as exc:  # pragma: no cover
            raise ImportError("--emit-hetero-graph requires torch and torch_geometric.") from exc
        hetero_builder = build_layout_physical_hetero_data
        hetero_manifest = make_hetero_manifest

    layout_dir = PIPELINE_ROOT / "inputs" / "layouts"
    layout_rows, scanned_files = collect_layout_rows(layout_dir, args.layout_glob, args.limit)
    net_meta = build_component_net_metadata()

    node_feature_rows: list[np.ndarray] = []
    hetero_graph_rows: list[object] = []
    csv_rows: list[dict] = []
    group_ids: list[str] = []

    skipped_invalid = 0
    for layout in layout_rows:
        result = score_layout_routability(layout, include_graph_context=bool(args.emit_hetero_graph))
        if not args.allow_invalid and int(result.get("legal_flag", 0)) != 1:
            skipped_invalid += 1
            continue
        sample_id = len(csv_rows)
        node_feature_rows.append(result["node_features"])
        if hetero_builder is not None:
            hetero_graph_rows.append(
                hetero_builder(
                    layout,
                    result,
                    region_grid=int(args.hetero_region_grid),
                )
            )
        group_ids.append(result["group_id"])
        csv_rows.append(
            {
                "sample_id": sample_id,
                "layout_id": layout.get("layout_id", ""),
                "group_id": result["group_id"],
                "source_type": layout.get("source_type", ""),
                "source_run": layout.get("source_run", ""),
                "layout_source_file": layout.get("_layout_source_file", ""),
                "layout_hpwl_mm": f"{result['layout_hpwl_mm']:.6f}",
                "route_score": "",
                "route_score_version": "",
                "legal_flag": int(result["legal_flag"]),
                "overlap_cells": int(result["overlap_cells"]),
                "oob_count": int(result["oob_count"]),
                "invalid_mask_count": int(result["invalid_mask_count"]),
                "placed_component_count": int(result["placed_component_count"]),
                "missing_component_count": int(result["missing_component_count"]),
                "extra_component_count": int(result.get("extra_component_count", 0)),
                "duplicate_component_count": int(result.get("duplicate_component_count", 0)),
                "overflow_sum": f"{result['overflow_sum']:.6f}",
                "overflow_p95": f"{result['overflow_p95']:.6f}",
                "overflow_p99": f"{result['overflow_p99']:.6f}",
                "overflow_max": f"{result['overflow_max']:.6f}",
                "congestion_overflow": f"{result['congestion_overflow']:.6f}",
                "capacity_mean": f"{result['capacity_mean']:.6f}",
                "capacity_p05": f"{result['capacity_p05']:.6f}",
                "capacity_low_fraction": f"{result['capacity_low_fraction']:.6f}",
                "capacity_deficit": f"{result['capacity_deficit']:.6f}",
                "escape_penalty": f"{result['escape_penalty']:.6f}",
                "escape_score": f"{result['escape_score']:.6f}",
                "bad_tail_score": f"{result['bad_tail_score']:.6f}",
                "utilization": f"{result['utilization']:.6f}",
                "valid_mask_ratio": f"{result['valid_mask_ratio']:.6f}",
                "routed_net_count": result["routed_net_count"],
                "net_bbox_area_mean": f"{result['net_bbox_area_mean']:.6f}",
                "net_bbox_hpwl_mean": f"{result['net_bbox_hpwl_mean']:.6f}",
                "mean_pad_count": f"{result['mean_pad_count']:.6f}",
                "mean_escape_pressure": f"{result['mean_escape_pressure']:.6f}",
            }
        )

    if not csv_rows:
        raise RuntimeError(
            "No layouts remained after legality filtering. "
            "Use --allow-invalid only for auditing old invalid layout libraries."
        )

    split_seeds = [args.split_seed, *args.extra_split_seed]
    split_seeds = list(dict.fromkeys(int(seed) for seed in split_seeds))
    splits = {}
    for split_seed in split_seeds:
        splits.update(
            build_grouped_split(
                group_ids=group_ids,
                seed=split_seed,
                val_fraction=args.val_fraction,
                test_fraction=args.test_fraction,
                min_val_groups=args.min_val_groups,
                min_test_groups=args.min_test_groups,
            )
        )
    primary_split_key = f"split_layout_grouped_seed{split_seeds[0]}"
    primary_split = splits[primary_split_key]
    route_reference_summary: dict[str, object]
    reference_indices: list[int] = []
    if args.route_reference_csv:
        route_reference = load_route_reference(args.route_reference_csv)
        finalize_route_scores(csv_rows, route_reference=route_reference)
        route_reference_summary = {
            "mode": "frozen_csv",
            "path": str(Path(args.route_reference_csv)),
            "field_counts": {field: int(values.size) for field, values in route_reference.items()},
        }
    else:
        reference_indices = [int(idx) for idx in primary_split["train"]]
        if not reference_indices:
            raise RuntimeError(f"Primary split has no train samples: {primary_split_key}")
        finalize_route_scores(csv_rows, reference_indices=reference_indices)
        route_reference_summary = {
            "mode": "primary_train_split",
            "split_key": primary_split_key,
            "train_sample_count": int(len(reference_indices)),
            "path": "route_score_reference.csv",
        }
        if len(split_seeds) > 1:
            route_reference_summary["extra_split_note"] = (
                "route_score percentiles use the primary split train reference. "
                "Use --route-reference-csv for split-independent frozen references."
            )

    targets = np.asarray([[float(row["route_score"])] for row in csv_rows], dtype=np.float32)
    node_features = np.asarray(node_feature_rows, dtype=np.float32)
    sample_weight = np.ones((targets.shape[0],), dtype=np.float32)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "node_features.npy", node_features)
    np.save(out_dir / "edge_index.npy", net_meta["edge_index"])
    np.save(out_dir / "targets.npy", targets)
    np.save(out_dir / "sample_weight.npy", sample_weight)
    if args.emit_hetero_graph:
        if torch_mod is None or len(hetero_graph_rows) != len(csv_rows):
            raise RuntimeError("Internal error while building hetero graph rows.")
        torch_mod.save(hetero_graph_rows, out_dir / "hetero_graphs.pt")
        write_json(out_dir / "hetero_graph_manifest.json", hetero_manifest(int(args.hetero_region_grid)))
    write_csv(
        out_dir / "sample_index.csv",
        [
            "sample_id",
            "layout_id",
            "group_id",
            "source_type",
            "source_run",
            "layout_source_file",
            "layout_hpwl_mm",
            "route_score",
            "route_score_version",
            "legal_flag",
            "overlap_cells",
            "oob_count",
            "invalid_mask_count",
            "placed_component_count",
            "missing_component_count",
            "extra_component_count",
            "duplicate_component_count",
            "overflow_sum",
            "overflow_p95",
            "overflow_p99",
            "overflow_max",
            "congestion_overflow",
            "capacity_mean",
            "capacity_p05",
            "capacity_low_fraction",
            "capacity_deficit",
            "escape_penalty",
            "escape_score",
            "bad_tail_score",
            "overflow_sum_percentile",
            "overflow_p95_percentile",
            "overflow_p99_percentile",
            "overflow_max_percentile",
            "congestion_overflow_percentile",
            "capacity_deficit_percentile",
            "escape_penalty_percentile",
            "bad_tail_score_percentile",
            "utilization",
            "valid_mask_ratio",
            "routed_net_count",
            "net_bbox_area_mean",
            "net_bbox_hpwl_mean",
            "mean_pad_count",
            "mean_escape_pressure",
        ],
        csv_rows,
    )
    if reference_indices:
        reference_fields = ["sample_id", "layout_id", "group_id", *ROUTE_RAW_METRIC_FIELDS]
        write_csv(
            out_dir / "route_score_reference.csv",
            reference_fields,
            [{field: csv_rows[idx].get(field, "") for field in reference_fields} for idx in reference_indices],
        )
    write_json(out_dir / "splits.json", splits)
    write_json(out_dir / "route_score_config.json", {"weights": ROUTE_SCORE_WEIGHTS, "reference": route_reference_summary})
    write_json(
        out_dir / "manifest.json",
        {
            "schema_version": "routability_dataset_v5_legal_footprint",
            "created_at": utc_now(),
            "layout_input_dir": str(layout_dir),
            "layout_globs": args.layout_glob or ["layouts_*.jsonl"],
            "scanned_files": scanned_files,
            "allow_invalid": bool(args.allow_invalid),
            "skipped_invalid_layouts": int(skipped_invalid),
            "num_samples": int(targets.shape[0]),
            "num_groups": int(len(set(group_ids))),
            "component_count": int(len(net_meta["component_names"])),
            "edge_count": int(net_meta["edge_index"].shape[1]),
            "target_fields": ["route_score"],
            "node_feature_names": [
                "center_x_norm",
                "center_y_norm",
                "width_norm",
                "height_norm",
                "area_norm",
                "pin_degree_norm",
                "boundary_dist_norm",
                "local_density_norm",
                "pad_count_norm",
                "pad_density_norm",
                "is_ic",
                "is_passive",
                "is_connector",
                "is_other",
            ],
            "raw_metric_fields": [
                "overflow_sum",
                "overflow_p95",
                "overflow_p99",
                "overflow_max",
                "congestion_overflow",
                "capacity_deficit",
                "escape_penalty",
                "bad_tail_score",
            ],
            "legality_fields": [
                "legal_flag",
                "overlap_cells",
                "oob_count",
                "invalid_mask_count",
                "placed_component_count",
                "missing_component_count",
                "extra_component_count",
                "duplicate_component_count",
            ],
            "proxy_variant": "hw_v24_route_score_v4_pinaware_physical_footprint",
            "footprint_source": "design_rule_graph body/copper/pad/keepout bbox plus clearance",
            "geometry_summary": str(
                PIPELINE_ROOT / "analysis" / "hw_v24_pcb_geometry" / "HW_V2.4_geometry_summary.json"
            ),
            "rule_summary": str(
                PIPELINE_ROOT / "analysis" / "hw_v24_routing_rules" / "HW_V2.4_summary.json"
            ),
            "route_score_formula": "0.45*congestion_overflow_pct + 0.15*capacity_deficit_pct + 0.25*escape_penalty_pct + 0.15*bad_tail_score_pct",
            "route_score_reference": route_reference_summary,
            "hetero_graphs": {
                "enabled": bool(args.emit_hetero_graph),
                "path": "hetero_graphs.pt" if args.emit_hetero_graph else "",
                "region_grid": int(args.hetero_region_grid),
                "schema": "physical_hetero_graph_v1" if args.emit_hetero_graph else "",
            },
            "grouping_rule": "original/perturbed anchor when available, else layout_id",
            "split_keys": list(splits.keys()),
            "split_seeds": split_seeds,
        },
    )
    print(f"Wrote routability dataset to: {out_dir}")


if __name__ == "__main__":
    main()
