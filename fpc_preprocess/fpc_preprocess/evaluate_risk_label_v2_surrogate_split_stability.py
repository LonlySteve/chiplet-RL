"""
Run repeated grouped-split evaluation for the risk-label-v2 stress surrogate.

This script trains multiple first-pass surrogate models over different train
and grouped-split seeds, then summarizes ranking stability and degeneration
signals. It is intentionally focused on v2 labels and does not touch RL.
"""

from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys
from pathlib import Path

from stress_pipeline_common import read_json, utc_now, write_csv, write_json


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PILOT_ROOT = SCRIPT_DIR / "stress_pipeline_layered_labelv2_pilot_30layouts"
DEFAULT_DATASET_DIR = DEFAULT_PILOT_ROOT / "surrogate_dataset_risk_label_v2"
DEFAULT_ANALYSIS_DIR = DEFAULT_PILOT_ROOT / "analysis" / "risk_label_v2_surrogate_repeated_split"


RUN_FIELDS = [
    "run_id",
    "status",
    "train_seed",
    "split_seed",
    "model_dir",
    "best_epoch",
    "best_selection_metric_name",
    "best_selection_metric",
    "train_layouts",
    "val_layouts",
    "test_layouts",
    "train_spearman",
    "val_spearman",
    "test_spearman",
    "train_score_rmse",
    "val_score_rmse",
    "test_score_rmse",
    "train_pred_score_span",
    "val_pred_score_span",
    "test_pred_score_span",
    "train_true_score_span",
    "val_true_score_span",
    "test_true_score_span",
    "train_top3_overlap",
    "val_top3_overlap",
    "test_top3_overlap",
    "train_bottom3_overlap",
    "val_bottom3_overlap",
    "test_bottom3_overlap",
    "train_top5_overlap",
    "val_top5_overlap",
    "test_top5_overlap",
    "train_bottom5_overlap",
    "val_bottom5_overlap",
    "test_bottom5_overlap",
]


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Evaluate repeated grouped-split v2 surrogate stability.")
    p.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR), help="risk-label-v2 surrogate dataset directory.")
    p.add_argument("--analysis-dir", default=str(DEFAULT_ANALYSIS_DIR), help="Output analysis directory.")
    p.add_argument("--train-seeds", default="42,123", help="Comma-separated training seeds.")
    p.add_argument("--split-seeds", default="11,17,23,29,31", help="Comma-separated grouped split seeds.")
    p.add_argument("--epochs", type=int, default=120, help="Training epochs per run.")
    p.add_argument("--batch-size", type=int, default=16, help="Batch size.")
    p.add_argument("--device", default="cpu", help="Torch device.")
    p.add_argument("--val-layouts", type=int, default=5, help="Validation layout count.")
    p.add_argument("--test-layouts", type=int, default=5, help="Test layout count.")
    p.add_argument("--min-train-layouts", type=int, default=12, help="Minimum train layouts.")
    p.add_argument("--ranking-loss-weight", type=float, default=1.0, help="Ranking loss weight.")
    p.add_argument("--regression-loss-weight", type=float, default=1.0, help="Regression loss weight.")
    p.add_argument("--ranking-gap-floor", type=float, default=0.01, help="Ranking gap floor.")
    p.add_argument("--selection-metric", default="val_layout_score_rmse", help="Checkpoint selection metric.")
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay.")
    p.add_argument("--hidden-dim", type=int, default=128, help="Hidden dimension.")
    p.add_argument("--dropout", type=float, default=0.1, help="Dropout.")
    p.add_argument("--omp-threads", type=int, default=4, help="OMP/MKL thread count.")
    p.add_argument("--pred-span-floor", type=float, default=0.05, help="Predicted score span collapse threshold.")
    p.add_argument("--mean-spearman-floor", type=float, default=0.3, help="Mean val/test Spearman threshold.")
    p.add_argument("--mean-top3-floor", type=float, default=2.0, help="Mean top-3 overlap threshold.")
    p.add_argument("--mean-bottom3-floor", type=float, default=2.0, help="Mean bottom-3 overlap threshold.")
    p.add_argument("--force", action="store_true", help="Re-run completed training outputs.")
    p.add_argument("--keep-going", action="store_true", help="Keep evaluating other runs after a training failure.")
    return p


def parse_int_list(raw: str) -> list[int]:
    """Parse comma-separated integers."""
    return [int(token.strip()) for token in (raw or "").split(",") if token.strip()]


def safe_float(value, default: float | None = None) -> float | None:
    """Parse float-like values safely."""
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def summarize_numeric(values: list[float]) -> dict:
    """Return compact numeric summary."""
    if not values:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": float(statistics.fmean(values)),
        "std": float(statistics.pstdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def split_metric(metrics: dict, split: str, field: str):
    """Read a metric from a split section."""
    return (metrics.get(split, {}) or {}).get(field)


def build_train_command(args: argparse.Namespace, train_seed: int, split_seed: int, model_dir: Path) -> list[str]:
    """Build the training subprocess command."""
    model_name = f"cnn_fusion_risk_label_v2_train{train_seed}_split{split_seed}"
    return [
        sys.executable,
        str(SCRIPT_DIR / "train_stress_surrogate.py"),
        "--dataset-dir",
        str(Path(args.dataset_dir).resolve()),
        "--model",
        model_name,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--device",
        args.device,
        "--split-mode",
        "layout_grouped",
        "--val-layouts",
        str(args.val_layouts),
        "--test-layouts",
        str(args.test_layouts),
        "--min-train-layouts",
        str(args.min_train_layouts),
        "--seed",
        str(train_seed),
        "--split-seed",
        str(split_seed),
        "--ranking-loss-weight",
        str(args.ranking_loss_weight),
        "--regression-loss-weight",
        str(args.regression_loss_weight),
        "--hotspot-loss-weight",
        "1.0",
        "--ranking-gap-floor",
        str(args.ranking_gap_floor),
        "--selection-metric",
        args.selection_metric,
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--hidden-dim",
        str(args.hidden_dim),
        "--dropout",
        str(args.dropout),
        "--out-dir",
        str(model_dir.resolve()),
    ]


def run_training(args: argparse.Namespace, train_seed: int, split_seed: int, model_dir: Path) -> str:
    """Run one training job and return its status."""
    metrics_path = model_dir / "metrics_val.json"
    if metrics_path.exists() and not args.force:
        print(f"[{utc_now()}] SKIP train_seed={train_seed} split_seed={split_seed} -> {metrics_path}")
        return "skipped_existing"

    model_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["OMP_NUM_THREADS"] = str(args.omp_threads)
    env["MKL_NUM_THREADS"] = str(args.omp_threads)

    command = build_train_command(args, train_seed, split_seed, model_dir)
    print(f"[{utc_now()}] START train_seed={train_seed} split_seed={split_seed}")
    print("  " + " ".join(command))
    subprocess.run(command, check=True, cwd=str(SCRIPT_DIR), env=env)
    print(f"[{utc_now()}] DONE  train_seed={train_seed} split_seed={split_seed}")
    return "completed"


def collect_run_row(run_id: str, status: str, train_seed: int, split_seed: int, model_dir: Path) -> dict:
    """Collect one run's metrics into a CSV-friendly row."""
    metrics = read_json(model_dir / "metrics_val.json", default={}) or {}
    row = {
        "run_id": run_id,
        "status": status,
        "train_seed": train_seed,
        "split_seed": split_seed,
        "model_dir": str(model_dir),
        "best_epoch": metrics.get("best_epoch", ""),
        "best_selection_metric_name": metrics.get("best_selection_metric_name", ""),
        "best_selection_metric": metrics.get("best_selection_metric", ""),
        "train_layouts": split_metric(metrics, "train", "num_layouts"),
        "val_layouts": split_metric(metrics, "val", "num_layouts"),
        "test_layouts": split_metric(metrics, "test", "num_layouts"),
    }
    for split in ("train", "val", "test"):
        row[f"{split}_spearman"] = split_metric(metrics, split, "layout_score_spearman")
        row[f"{split}_score_rmse"] = split_metric(metrics, split, "layout_score_rmse")
        row[f"{split}_pred_score_span"] = split_metric(metrics, split, "pred_score_span")
        row[f"{split}_true_score_span"] = split_metric(metrics, split, "true_score_span")
        row[f"{split}_top3_overlap"] = split_metric(metrics, split, "top3_overlap")
        row[f"{split}_bottom3_overlap"] = split_metric(metrics, split, "bottom3_overlap")
        row[f"{split}_top5_overlap"] = split_metric(metrics, split, "top5_overlap")
        row[f"{split}_bottom5_overlap"] = split_metric(metrics, split, "bottom5_overlap")
    return row


def metric_values(rows: list[dict], split: str, field: str) -> list[float]:
    """Collect numeric metric values from successful rows."""
    key = f"{split}_{field}"
    values = []
    for row in rows:
        if row.get("status") == "failed":
            continue
        value = safe_float(row.get(key))
        if value is not None:
            values.append(value)
    return values


def count_collapses(rows: list[dict], split: str, pred_span_floor: float) -> int:
    """Count runs with degenerate predicted score span."""
    count = 0
    for row in rows:
        if row.get("status") == "failed":
            continue
        value = safe_float(row.get(f"{split}_pred_score_span"))
        if value is None or value < pred_span_floor:
            count += 1
    return count


def summarize_runs(rows: list[dict], args: argparse.Namespace) -> dict:
    """Summarize repeated split metrics."""
    summary = {
        "num_runs": len(rows),
        "num_failed_runs": sum(1 for row in rows if row.get("status") == "failed"),
        "pred_score_span_floor": args.pred_span_floor,
        "splits": {},
    }
    for split in ("train", "val", "test"):
        split_summary = {
            "layout_score_spearman": summarize_numeric(metric_values(rows, split, "spearman")),
            "layout_score_rmse": summarize_numeric(metric_values(rows, split, "score_rmse")),
            "pred_score_span": summarize_numeric(metric_values(rows, split, "pred_score_span")),
            "true_score_span": summarize_numeric(metric_values(rows, split, "true_score_span")),
            "top3_overlap": summarize_numeric(metric_values(rows, split, "top3_overlap")),
            "bottom3_overlap": summarize_numeric(metric_values(rows, split, "bottom3_overlap")),
            "top5_overlap": summarize_numeric(metric_values(rows, split, "top5_overlap")),
            "bottom5_overlap": summarize_numeric(metric_values(rows, split, "bottom5_overlap")),
            "pred_span_collapse_count": count_collapses(rows, split, args.pred_span_floor),
        }
        summary["splits"][split] = split_summary

    val_summary = summary["splits"]["val"]
    test_summary = summary["splits"]["test"]
    val_spearman_mean = safe_float(val_summary["layout_score_spearman"]["mean"], 0.0) or 0.0
    test_spearman_mean = safe_float(test_summary["layout_score_spearman"]["mean"], 0.0) or 0.0
    val_top3_mean = safe_float(val_summary["top3_overlap"]["mean"], 0.0) or 0.0
    test_top3_mean = safe_float(test_summary["top3_overlap"]["mean"], 0.0) or 0.0
    val_bottom3_mean = safe_float(val_summary["bottom3_overlap"]["mean"], 0.0) or 0.0
    test_bottom3_mean = safe_float(test_summary["bottom3_overlap"]["mean"], 0.0) or 0.0
    no_val_collapse = val_summary["pred_span_collapse_count"] == 0
    no_test_collapse = test_summary["pred_span_collapse_count"] == 0

    ready_for_reward_probe = bool(
        summary["num_failed_runs"] == 0
        and no_val_collapse
        and no_test_collapse
        and val_spearman_mean >= args.mean_spearman_floor
        and test_spearman_mean >= args.mean_spearman_floor
        and val_top3_mean >= args.mean_top3_floor
        and test_top3_mean >= args.mean_top3_floor
        and val_bottom3_mean >= args.mean_bottom3_floor
        and test_bottom3_mean >= args.mean_bottom3_floor
    )
    summary["decision"] = {
        "ready_for_rl_reward_probe": ready_for_reward_probe,
        "ready_for_direct_rl_integration": False,
        "criteria": {
            "num_failed_runs": 0,
            "val_pred_span_collapse_count": 0,
            "test_pred_span_collapse_count": 0,
            "val_mean_spearman_at_least": args.mean_spearman_floor,
            "test_mean_spearman_at_least": args.mean_spearman_floor,
            "val_mean_top3_overlap_at_least": args.mean_top3_floor,
            "test_mean_top3_overlap_at_least": args.mean_top3_floor,
            "val_mean_bottom3_overlap_at_least": args.mean_bottom3_floor,
            "test_mean_bottom3_overlap_at_least": args.mean_bottom3_floor,
        },
        "observed": {
            "num_failed_runs": summary["num_failed_runs"],
            "val_pred_span_collapse_count": val_summary["pred_span_collapse_count"],
            "test_pred_span_collapse_count": test_summary["pred_span_collapse_count"],
            "val_mean_spearman": val_spearman_mean,
            "test_mean_spearman": test_spearman_mean,
            "val_mean_top3_overlap": val_top3_mean,
            "test_mean_top3_overlap": test_top3_mean,
            "val_mean_bottom3_overlap": val_bottom3_mean,
            "test_mean_bottom3_overlap": test_bottom3_mean,
        },
    }
    return summary


def build_markdown(summary: dict) -> str:
    """Render a concise Markdown report."""
    lines = [
        "# Risk Label V2 Surrogate Repeated Split Evaluation",
        "",
        f"Generated at: {summary['created_at']}",
        f"Dataset: `{summary['dataset_dir']}`",
        f"Train seeds: `{summary['train_seeds']}`",
        f"Split seeds: `{summary['split_seeds']}`",
        "",
        "## Decision",
        "",
        f"- Ready for RL reward probe: `{summary['aggregate']['decision']['ready_for_rl_reward_probe']}`",
        f"- Ready for direct RL integration: `{summary['aggregate']['decision']['ready_for_direct_rl_integration']}`",
        f"- Failed runs: `{summary['aggregate']['num_failed_runs']}`",
        "",
    ]
    for split in ("val", "test", "train"):
        split_summary = summary["aggregate"]["splits"][split]
        lines.extend(
            [
                f"## {split}",
                "",
                f"- Spearman mean/std/min: `{split_summary['layout_score_spearman']['mean']}` / `{split_summary['layout_score_spearman']['std']}` / `{split_summary['layout_score_spearman']['min']}`",
                f"- Score RMSE mean/std: `{split_summary['layout_score_rmse']['mean']}` / `{split_summary['layout_score_rmse']['std']}`",
                f"- Pred score span mean/min: `{split_summary['pred_score_span']['mean']}` / `{split_summary['pred_score_span']['min']}`",
                f"- Pred span collapse count: `{split_summary['pred_span_collapse_count']}`",
                f"- Top-3 overlap mean/min: `{split_summary['top3_overlap']['mean']}` / `{split_summary['top3_overlap']['min']}`",
                f"- Bottom-3 overlap mean/min: `{split_summary['bottom3_overlap']['mean']}` / `{split_summary['bottom3_overlap']['min']}`",
                "",
            ]
        )
    lines.extend(["## Outputs", ""])
    for key, value in summary["outputs"].items():
        lines.append(f"- `{key}`: `{value}`")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = make_parser().parse_args()
    dataset_dir = Path(args.dataset_dir)
    analysis_dir = Path(args.analysis_dir)
    models_dir = analysis_dir / "models"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    train_seeds = parse_int_list(args.train_seeds)
    split_seeds = parse_int_list(args.split_seeds)
    if not train_seeds or not split_seeds:
        raise ValueError("At least one train seed and one split seed are required.")
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    rows: list[dict] = []
    for train_seed in train_seeds:
        for split_seed in split_seeds:
            run_id = f"train{train_seed}_split{split_seed}"
            model_dir = models_dir / run_id
            try:
                status = run_training(args, train_seed, split_seed, model_dir)
            except subprocess.CalledProcessError:
                status = "failed"
                if not args.keep_going:
                    raise
            rows.append(collect_run_row(run_id, status, train_seed, split_seed, model_dir))

    run_csv = analysis_dir / "repeated_split_runs.csv"
    summary_json = analysis_dir / "repeated_split_summary.json"
    summary_md = analysis_dir / "repeated_split_summary.md"
    write_csv(run_csv, RUN_FIELDS, rows)

    aggregate = summarize_runs(rows, args)
    summary = {
        "schema_version": "risk_label_v2_surrogate_repeated_split_v1",
        "created_at": utc_now(),
        "dataset_dir": str(dataset_dir.resolve()),
        "analysis_dir": str(analysis_dir.resolve()),
        "train_seeds": train_seeds,
        "split_seeds": split_seeds,
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "device": args.device,
            "val_layouts": args.val_layouts,
            "test_layouts": args.test_layouts,
            "min_train_layouts": args.min_train_layouts,
            "ranking_loss_weight": args.ranking_loss_weight,
            "regression_loss_weight": args.regression_loss_weight,
            "ranking_gap_floor": args.ranking_gap_floor,
            "selection_metric": args.selection_metric,
        },
        "aggregate": aggregate,
        "outputs": {
            "run_csv": str(run_csv),
            "summary_json": str(summary_json),
            "summary_md": str(summary_md),
            "models_dir": str(models_dir),
        },
    }
    write_json(summary_json, summary)
    summary_md.write_text(build_markdown(summary), encoding="utf-8")
    print(f"Wrote repeated split run CSV to: {run_csv}")
    print(f"Wrote repeated split summary JSON to: {summary_json}")
    print(f"Wrote repeated split summary Markdown to: {summary_md}")


if __name__ == "__main__":
    main()
