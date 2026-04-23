"""
Build a training-ready stress surrogate dataset with shared real layout rasterization.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np

from stress_pipeline_common import (
    DEFAULT_PIPELINE_ROOT,
    read_csv_rows,
    read_jsonl,
    utc_now,
    write_csv,
    write_json,
)
from stress_risk_labels import default_region_rank_config_v3
from stress_surrogate_preprocess import (
    LAYOUT_CHANNELS,
    TARGET_FIELDS,
    TARGET_FIELDS_REGION_RANK_V3,
    TARGET_FIELDS_RISK_LABEL_V2,
    build_layout_raster,
    build_load_vector,
    collect_raster_stats,
    load_board_mask,
    normalize_hotspot_mm,
    parse_float,
)


def build_splits(n_samples: int, seed: int) -> dict:
    """Build a simple random split for scaffold usage."""
    indices = list(range(n_samples))
    rng = random.Random(seed)
    rng.shuffle(indices)

    n_train = int(0.8 * n_samples)
    n_val = int(0.1 * n_samples)
    return {
        "split_random_v1": {
            "train": indices[:n_train],
            "val": indices[n_train:n_train + n_val],
            "test": indices[n_train + n_val:],
        }
    }


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Build a real-rasterized stress surrogate dataset.")
    p.add_argument(
        "--layouts",
        default=str(DEFAULT_PIPELINE_ROOT / "inputs" / "layouts" / "layouts.jsonl"),
        help="Layouts JSONL path.",
    )
    p.add_argument(
        "--loads",
        default=str(DEFAULT_PIPELINE_ROOT / "inputs" / "load_cases" / "load_cases.csv"),
        help="Load cases CSV path.",
    )
    p.add_argument(
        "--responses",
        default=str(DEFAULT_PIPELINE_ROOT / "aggregated" / "responses.csv"),
        help="Aggregated response CSV path.",
    )
    p.add_argument("--raster-size", type=int, default=64, help="Output raster size.")
    p.add_argument("--split-seed", type=int, default=42, help="Random split seed.")
    p.add_argument(
        "--target-schema",
        default="v1",
        choices=["v1", "risk_label_v2", "region_rank_v3"],
        help="Target schema to export for surrogate training.",
    )
    p.add_argument(
        "--out-dir",
        default=str(DEFAULT_PIPELINE_ROOT / "surrogate_dataset_v1"),
        help="Output dataset directory.",
    )
    return p


def main() -> None:
    args = make_parser().parse_args()

    layout_rows = read_jsonl(args.layouts)
    layouts = {row.get("layout_id", ""): row for row in layout_rows}
    loads = {row.get("load_id", ""): row for row in read_csv_rows(args.loads)}
    responses = [
        row for row in read_csv_rows(args.responses)
        if row.get("solver_status") == "succeeded"
    ]

    board_mask, board_mask_meta, board_mask_raw_shape = load_board_mask(args.raster_size)
    raster_stats = collect_raster_stats(layout_rows)

    bc_vocab = sorted({row.get("bc_type", "") for row in loads.values() if row.get("bc_type")})
    target_fields_by_schema = {
        "v1": TARGET_FIELDS,
        "risk_label_v2": TARGET_FIELDS_RISK_LABEL_V2,
        "region_rank_v3": TARGET_FIELDS_REGION_RANK_V3,
    }
    target_fields = target_fields_by_schema[args.target_schema]

    n_samples = len(responses)
    raster = np.zeros((n_samples, len(LAYOUT_CHANNELS), args.raster_size, args.raster_size), dtype=np.float32)
    load_vec = np.zeros((n_samples, 2 + len(bc_vocab) + 3), dtype=np.float32)
    targets = np.zeros((n_samples, len(target_fields)), dtype=np.float32)
    target_mask = np.zeros_like(targets, dtype=np.float32)
    sample_weight = np.ones((n_samples,), dtype=np.float32)

    raster_cache: dict[str, np.ndarray] = {}
    board_span_cache: dict[str, tuple[float, float]] = {}
    missing_layout_ids: set[str] = set()
    index_rows = []

    for i, row in enumerate(responses):
        layout_id = row.get("layout_id", "")
        load_id = row.get("load_id", "")
        layout = layouts.get(layout_id, {})
        load = loads.get(load_id, {})

        if layout_id not in raster_cache:
            if layout:
                layout_raster, board_spans = build_layout_raster(
                    layout=layout,
                    raster_size=args.raster_size,
                    max_height_mm=raster_stats["max_height_mm"],
                    max_stiffness_proxy=raster_stats["max_stiffness_proxy"],
                    board_mask=board_mask,
                )
            else:
                layout_raster = np.zeros_like(raster[0])
                layout_raster[0] = board_mask
                board_spans = (1.0, 1.0)
                missing_layout_ids.add(layout_id)
            raster_cache[layout_id] = layout_raster
            board_span_cache[layout_id] = board_spans

        raster[i] = raster_cache[layout_id]
        board_span_x_mm, board_span_y_mm = board_span_cache[layout_id]
        load_vec[i] = build_load_vector(load, bc_vocab)

        if args.target_schema in {"risk_label_v2", "region_rank_v3"}:
            target_values = [row.get(field) for field in target_fields]
        else:
            target_values = [
                row.get("sigma_vm_max_mpa"),
                row.get("sigma_vm_p95_mpa"),
                row.get("high_stress_area_ratio"),
                row.get("sigma_interface_max_mpa"),
                normalize_hotspot_mm(row.get("hotspot_x_mm"), board_span_x_mm),
                normalize_hotspot_mm(row.get("hotspot_y_mm"), board_span_y_mm),
            ]
        for j, value in enumerate(target_values):
            if value is not None:
                targets[i, j] = parse_float(value, 0.0)
                target_mask[i, j] = 1.0

        group = load.get("load_group", "typical")
        if group == "extreme":
            sample_weight[i] = 1.5
        elif group == "perturb":
            sample_weight[i] = 1.2

        index_rows.append(
            {
                "sample_id": i,
                "layout_id": layout_id,
                "load_id": load_id,
                "load_group": group,
                "layout_source_type": layout.get("source_type", ""),
                "layout_hpwl_mm": layout.get("hpwl_mm", ""),
                "board_span_x_mm": f"{board_span_x_mm:.6f}",
                "board_span_y_mm": f"{board_span_y_mm:.6f}",
            }
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "layout_raster.npz", layout_raster=raster)
    np.save(out_dir / "load_vec.npy", load_vec)
    np.save(out_dir / "targets.npy", targets)
    np.save(out_dir / "target_mask.npy", target_mask)
    np.save(out_dir / "sample_weight.npy", sample_weight)
    write_csv(
        out_dir / "sample_index.csv",
        [
            "sample_id",
            "layout_id",
            "load_id",
            "load_group",
            "layout_source_type",
            "layout_hpwl_mm",
            "board_span_x_mm",
            "board_span_y_mm",
        ],
        index_rows,
    )
    write_json(out_dir / "splits.json", build_splits(n_samples, args.split_seed))
    if args.target_schema == "region_rank_v3":
        write_json(out_dir / "risk_config_region_rank_v3.json", default_region_rank_config_v3())
    write_json(
        out_dir / "manifest.json",
        {
            "schema_version": "stress_surrogate_dataset_v1",
            "created_at": utc_now(),
            "num_samples": n_samples,
            "num_unique_layouts": len(layouts),
            "num_rasterized_layouts": len(raster_cache),
            "raster_size": args.raster_size,
            "layout_channels": LAYOUT_CHANNELS,
            "load_fields": [
                "k_x_1_per_mm",
                "k_y_1_per_mm",
                *[f"bc_type_onehot[{i}]" for i in range(len(bc_vocab))],
                "t_sub_scale",
                "E_sub_scale",
                "E_pkg_scale",
            ],
            "target_fields": target_fields,
            "target_schema": args.target_schema,
            "recommended_risk_config": (
                "risk_config_region_rank_v3.json" if args.target_schema == "region_rank_v3" else ""
            ),
            "bc_type_vocab": bc_vocab,
            "layout_raster_mode": "shared_real_rect_raster_v1",
            "normalization": {
                "height_max_mm": raster_stats["max_height_mm"],
                "stiffness_proxy_max": raster_stats["max_stiffness_proxy"],
                "hotspot_coordinates": "board_span_normalized",
            },
            "board_mask": {
                "source": "canvas_mask.npy",
                "raw_shape": list(board_mask_raw_shape),
                "rasterized_shape": [args.raster_size, args.raster_size],
                "valid_ratio": float(board_mask.mean()),
                "meta": board_mask_meta,
            },
            "missing_layout_ids": sorted(layout_id for layout_id in missing_layout_ids if layout_id),
            "is_scaffold_only": False,
        },
    )

    print(f"Wrote real-rasterized dataset to: {out_dir}")


if __name__ == "__main__":
    main()
