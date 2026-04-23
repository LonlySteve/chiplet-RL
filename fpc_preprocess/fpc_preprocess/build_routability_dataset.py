"""
Build a layout-level routability dataset from existing FlexChip layout libraries.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np

from routability_metrics import ROUTE_SCORE_WEIGHTS, build_component_net_metadata, finalize_route_scores, score_layout_routability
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
        default=str(PIPELINE_ROOT / "routability_dataset_v2_ruleaware"),
        help="Output dataset directory.",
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
    layout_dir = PIPELINE_ROOT / "inputs" / "layouts"
    layout_rows, scanned_files = collect_layout_rows(layout_dir, args.layout_glob, args.limit)
    net_meta = build_component_net_metadata()

    node_feature_rows: list[np.ndarray] = []
    csv_rows: list[dict] = []
    group_ids: list[str] = []

    for sample_id, layout in enumerate(layout_rows):
        result = score_layout_routability(layout)
        node_feature_rows.append(result["node_features"])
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
                "overflow_sum": f"{result['overflow_sum']:.6f}",
                "overflow_p95": f"{result['overflow_p95']:.6f}",
                "overflow_max": f"{result['overflow_max']:.6f}",
                "escape_penalty": f"{result['escape_penalty']:.6f}",
                "utilization": f"{result['utilization']:.6f}",
                "valid_mask_ratio": f"{result['valid_mask_ratio']:.6f}",
                "routed_net_count": result["routed_net_count"],
                "net_bbox_area_mean": f"{result['net_bbox_area_mean']:.6f}",
                "net_bbox_hpwl_mean": f"{result['net_bbox_hpwl_mean']:.6f}",
                "mean_pad_count": f"{result['mean_pad_count']:.6f}",
                "mean_escape_pressure": f"{result['mean_escape_pressure']:.6f}",
            }
        )

    finalize_route_scores(csv_rows)
    targets = np.asarray([[float(row["route_score"])] for row in csv_rows], dtype=np.float32)
    node_features = np.asarray(node_feature_rows, dtype=np.float32)
    sample_weight = np.ones((targets.shape[0],), dtype=np.float32)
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

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "node_features.npy", node_features)
    np.save(out_dir / "edge_index.npy", net_meta["edge_index"])
    np.save(out_dir / "targets.npy", targets)
    np.save(out_dir / "sample_weight.npy", sample_weight)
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
            "overflow_sum",
            "overflow_p95",
            "overflow_max",
            "escape_penalty",
            "overflow_sum_percentile",
            "overflow_p95_percentile",
            "overflow_max_percentile",
            "escape_penalty_percentile",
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
    write_json(out_dir / "splits.json", splits)
    write_json(out_dir / "route_score_config.json", {"weights": ROUTE_SCORE_WEIGHTS})
    write_json(
        out_dir / "manifest.json",
        {
            "schema_version": "routability_dataset_v2_ruleaware",
            "created_at": utc_now(),
            "layout_input_dir": str(layout_dir),
            "layout_globs": args.layout_glob or ["layouts_*.jsonl"],
            "scanned_files": scanned_files,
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
                "overflow_max",
                "escape_penalty",
            ],
            "proxy_variant": "hw_v24_ruleaware_pcbdoc_v1",
            "geometry_summary": str(
                PIPELINE_ROOT / "analysis" / "hw_v24_pcb_geometry" / "HW_V2.4_geometry_summary.json"
            ),
            "rule_summary": str(
                PIPELINE_ROOT / "analysis" / "hw_v24_routing_rules" / "HW_V2.4_summary.json"
            ),
            "route_score_formula": "0.35*overflow_sum_pct + 0.25*overflow_p95_pct + 0.20*overflow_max_pct + 0.20*escape_penalty_pct",
            "grouping_rule": "original/perturbed anchor when available, else layout_id",
            "split_keys": list(splits.keys()),
            "split_seeds": split_seeds,
        },
    )
    print(f"Wrote routability dataset to: {out_dir}")


if __name__ == "__main__":
    main()
