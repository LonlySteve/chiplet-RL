"""
Scaffold CLI for evaluating a stress surrogate bundle against a dataset split.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from stress_pipeline_common import DEFAULT_PIPELINE_ROOT, read_json, read_csv_rows, utc_now, write_csv, write_json


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Evaluate a scaffold stress surrogate model.")
    p.add_argument(
        "--model-dir",
        default=str(DEFAULT_PIPELINE_ROOT / "models" / "stress_surrogate_v1"),
        help="Trained model directory.",
    )
    p.add_argument(
        "--dataset-dir",
        default=str(DEFAULT_PIPELINE_ROOT / "surrogate_dataset_v1"),
        help="Dataset directory.",
    )
    p.add_argument("--split", default="split_random_v1", help="Split key from splits.json.")
    p.add_argument(
        "--out-dir",
        default=str(DEFAULT_PIPELINE_ROOT / "eval" / "stress_surrogate_v1"),
        help="Evaluation output directory.",
    )
    return p


def main() -> None:
    args = make_parser().parse_args()

    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = read_json(dataset_dir / "splits.json", default={}) or {}
    split = splits.get(args.split, {"train": [], "val": [], "test": []})
    sample_index = read_csv_rows(dataset_dir / "sample_index.csv")
    targets = np.load(dataset_dir / "targets.npy") if (dataset_dir / "targets.npy").exists() else np.zeros((0, 0), dtype=np.float32)

    prediction_rows = []
    for subset_name in ("train", "val", "test"):
        for idx in split.get(subset_name, []):
            row = sample_index[idx] if idx < len(sample_index) else {}
            prediction_rows.append(
                {
                    "sample_id": idx,
                    "subset": subset_name,
                    "layout_id": row.get("layout_id", ""),
                    "load_id": row.get("load_id", ""),
                    "pred_sigma_vm_max_mpa": 0.0,
                    "target_sigma_vm_max_mpa": float(targets[idx, 0]) if targets.ndim == 2 and idx < len(targets) and targets.shape[1] > 0 else 0.0,
                }
            )

    write_csv(
        out_dir / "predictions.csv",
        [
            "sample_id",
            "subset",
            "layout_id",
            "load_id",
            "pred_sigma_vm_max_mpa",
            "target_sigma_vm_max_mpa",
        ],
        prediction_rows,
    )
    write_json(
        out_dir / "metrics.json",
        {
            "schema_version": "stress_surrogate_eval_metrics_v1",
            "created_at": utc_now(),
            "model_dir": str(Path(args.model_dir)),
            "dataset_dir": str(dataset_dir),
            "split": args.split,
            "num_predictions": len(prediction_rows),
            "is_scaffold_only": True,
        },
    )
    write_json(
        out_dir / "ranking_report.json",
        {
            "created_at": utc_now(),
            "note": "Placeholder ranking report. Ranking metrics are not implemented yet.",
            "is_scaffold_only": True,
        },
    )
    write_json(
        out_dir / "calibration_report.json",
        {
            "created_at": utc_now(),
            "note": "Placeholder calibration report. Uncertainty calibration is not implemented yet.",
            "is_scaffold_only": True,
        },
    )

    print(f"Wrote scaffold evaluation outputs to: {out_dir}")


if __name__ == "__main__":
    main()
