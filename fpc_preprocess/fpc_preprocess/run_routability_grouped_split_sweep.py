"""Run a resumable grouped-split seed sweep for the routability surrogate."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from stress_pipeline_common import read_json, utc_now, write_csv, write_json


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"
DEFAULT_DATASET_DIR = PIPELINE_ROOT / "routability_dataset_v2_ruleaware"
DEFAULT_OUT_ROOT = PIPELINE_ROOT / "models"


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run grouped-split seed sweep for routability surrogate training.")
    p.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR), help="Dataset directory with multi-split keys.")
    p.add_argument(
        "--split-seed",
        action="append",
        type=int,
        default=[],
        help="Grouped split seed to train. Defaults to 42-46.",
    )
    p.add_argument("--train-seed", type=int, default=42, help="Model/training random seed.")
    p.add_argument("--device", default="cuda", help="Torch device label.")
    p.add_argument("--epochs", type=int, default=80, help="Training epochs.")
    p.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    p.add_argument("--hidden-dim", type=int, default=64, help="Hidden dimension.")
    p.add_argument("--heads", type=int, default=4, help="GAT heads.")
    p.add_argument("--dropout", type=float, default=0.15, help="Dropout.")
    p.add_argument("--grad-clip", type=float, default=1.0, help="Gradient clipping value.")
    p.add_argument(
        "--out-prefix",
        default="routability_surrogate_v2_ruleaware_split",
        help="Model directory prefix under the models root.",
    )
    p.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT), help="Root directory that will receive per-split runs.")
    return p


def main() -> None:
    args = make_parser().parse_args()
    dataset_dir = Path(args.dataset_dir)
    out_root = Path(args.out_root)
    split_seeds = args.split_seed or [42, 43, 44, 45, 46]
    split_seeds = list(dict.fromkeys(int(seed) for seed in split_seeds))

    aggregate_rows: list[dict] = []
    aggregate_json: dict[str, dict] = {}

    for split_seed in split_seeds:
        split_key = f"split_layout_grouped_seed{split_seed}"
        out_dir = out_root / f"{args.out_prefix}{split_seed}_trainseed{args.train_seed}_cuda"
        summary_path = out_dir / "summary.json"
        if summary_path.exists():
            summary = read_json(summary_path, default={}) or {}
            print(f"[skip] {split_key}: existing summary at {summary_path}")
        else:
            cmd = [
                sys.executable,
                str(SCRIPT_DIR / "train_routability_surrogate.py"),
                "--dataset-dir",
                str(dataset_dir),
                "--split",
                split_key,
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--lr",
                str(args.lr),
                "--weight-decay",
                str(args.weight_decay),
                "--hidden-dim",
                str(args.hidden_dim),
                "--heads",
                str(args.heads),
                "--dropout",
                str(args.dropout),
                "--grad-clip",
                str(args.grad_clip),
                "--seed",
                str(args.train_seed),
                "--device",
                str(args.device),
                "--out-dir",
                str(out_dir),
            ]
            print(f"[run] {split_key} -> {out_dir}")
            subprocess.run(cmd, check=True)
            summary = read_json(summary_path, default={}) or {}

        test_metrics = (summary.get("metrics", {}) or {}).get("test", {}) or {}
        val_metrics = (summary.get("metrics", {}) or {}).get("val", {}) or {}
        aggregate_rows.append(
            {
                "split_seed": split_seed,
                "split_key": split_key,
                "out_dir": str(out_dir),
                "best_epoch": summary.get("best_epoch", ""),
                "best_selection_metric": summary.get("best_selection_metric", ""),
                "val_spearman": val_metrics.get("spearman", ""),
                "val_pairwise_accuracy": val_metrics.get("pairwise_accuracy", ""),
                "val_low_risk_top10_overlap": val_metrics.get("low_risk_top10_overlap", ""),
                "test_spearman": test_metrics.get("spearman", ""),
                "test_pairwise_accuracy": test_metrics.get("pairwise_accuracy", ""),
                "test_low_risk_top10_overlap": test_metrics.get("low_risk_top10_overlap", ""),
                "test_low_risk_top20_overlap": test_metrics.get("low_risk_top20_overlap", ""),
                "test_mae": test_metrics.get("mae", ""),
                "test_rmse": test_metrics.get("rmse", ""),
            }
        )
        aggregate_json[split_key] = summary

    summary_root = out_root / f"{args.out_prefix}_sweep_summary"
    summary_root.mkdir(parents=True, exist_ok=True)
    write_csv(
        summary_root / "grouped_split_seed_sweep.csv",
        [
            "split_seed",
            "split_key",
            "out_dir",
            "best_epoch",
            "best_selection_metric",
            "val_spearman",
            "val_pairwise_accuracy",
            "val_low_risk_top10_overlap",
            "test_spearman",
            "test_pairwise_accuracy",
            "test_low_risk_top10_overlap",
            "test_low_risk_top20_overlap",
            "test_mae",
            "test_rmse",
        ],
        aggregate_rows,
    )
    write_json(
        summary_root / "grouped_split_seed_sweep.json",
        {
            "created_at": utc_now(),
            "dataset_dir": str(dataset_dir),
            "split_seeds": split_seeds,
            "train_seed": args.train_seed,
            "device": args.device,
            "runs": aggregate_rows,
            "summaries": aggregate_json,
        },
    )
    print(f"Wrote grouped-split sweep summary to: {summary_root}")


if __name__ == "__main__":
    main()
