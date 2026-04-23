"""
Run repeated grouped-split stability evaluation for the FlexChip A/B surrogate pilot.
"""

from __future__ import annotations

import argparse
import itertools
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

from stress_pipeline_common import default_risk_config, read_json, utc_now, write_json
from summarize_ab_pilot import aggregate_truth_scores, compare_rankings, read_csv_rows, read_ranking_scores


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PILOT_ROOT = SCRIPT_DIR / "stress_pipeline_ab_pilot_v1"


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Evaluate surrogate ranking stability under repeated grouped splits.")
    p.add_argument(
        "--pilot-root",
        default=str(DEFAULT_PILOT_ROOT),
        help="Root directory for the A/B pilot outputs.",
    )
    p.add_argument(
        "--layouts-path",
        default=None,
        help="Optional explicit layouts JSONL path. Defaults to auto-discovery under pilot_root/inputs/layouts/.",
    )
    p.add_argument(
        "--loads-path",
        default=None,
        help="Optional explicit load-case CSV path. Defaults to auto-discovery under pilot_root/inputs/load_cases/.",
    )
    p.add_argument(
        "--analysis-tag",
        default="split_stability_v1",
        help="Output subdirectory name under pilot_root/analysis/.",
    )
    p.add_argument(
        "--arms",
        default="A,B",
        help="Comma-separated pilot arms to evaluate.",
    )
    p.add_argument(
        "--train-seeds",
        default="42,123",
        help="Comma-separated training seeds.",
    )
    p.add_argument(
        "--split-seeds",
        default="11,17,23,29,31",
        help="Comma-separated grouped split seeds.",
    )
    p.add_argument("--epochs", type=int, default=120, help="Training epoch count.")
    p.add_argument("--batch-size", type=int, default=16, help="Training batch size.")
    p.add_argument("--device", default="cpu", help="Training device label.")
    p.add_argument("--val-layouts", type=int, default=2, help="Validation layout count.")
    p.add_argument("--test-layouts", type=int, default=2, help="Test layout count.")
    p.add_argument("--min-train-layouts", type=int, default=6, help="Minimum train layout target.")
    p.add_argument("--ranking-loss-weight", type=float, default=1.0, help="Ranking loss weight.")
    p.add_argument("--regression-loss-weight", type=float, default=1.0, help="Regression loss weight.")
    p.add_argument("--hotspot-loss-weight", type=float, default=0.15, help="Hotspot loss weight.")
    p.add_argument("--ranking-gap-floor", type=float, default=5e-4, help="Ranking gap floor.")
    p.add_argument("--force", action="store_true", help="Re-run even when outputs already exist.")
    return p


def parse_int_list(raw: str) -> list[int]:
    """Parse a comma-separated integer list."""
    values = []
    for token in (raw or "").split(","):
        token = token.strip()
        if not token:
            continue
        values.append(int(token))
    return values


def parse_str_list(raw: str) -> list[str]:
    """Parse a comma-separated string list."""
    return [token.strip() for token in (raw or "").split(",") if token.strip()]


def resolve_input_file(explicit_path: str | None, base_dir: Path, preferred_names: list[str], glob_pattern: str) -> Path:
    """Resolve an input file from an explicit path or a small set of expected names."""
    if explicit_path:
        resolved = Path(explicit_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Configured input file does not exist: {resolved}")
        return resolved

    for name in preferred_names:
        candidate = base_dir / name
        if candidate.exists():
            return candidate

    matches = sorted(base_dir.glob(glob_pattern))
    if matches:
        return matches[0]

    raise FileNotFoundError(
        f"Could not locate input file in {base_dir}. Tried names={preferred_names} and glob={glob_pattern!r}."
    )


def run_step(name: str, command: list[str], env: dict[str, str] | None = None) -> None:
    """Run a subprocess with readable logging."""
    print(f"[{utc_now()}] START {name}")
    print("  " + " ".join(command))
    subprocess.run(command, check=True, cwd=str(SCRIPT_DIR), env=env)
    print(f"[{utc_now()}] DONE  {name}")


def run_if_missing(
    name: str,
    output_path: Path,
    command: list[str],
    *,
    force: bool,
    env: dict[str, str] | None = None,
) -> None:
    """Skip completed steps unless force is requested."""
    if output_path.exists() and not force:
        print(f"[{utc_now()}] SKIP  {name} -> {output_path}")
        return
    run_step(name, command, env=env)


def summarize_metric(values: list[float]) -> dict:
    """Return mean/std/min/max for a list of floats."""
    if not values:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": float(statistics.fmean(values)),
        "std": float(statistics.pstdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def topk_overlap_from_dict(scores_a: dict[str, float], scores_b: dict[str, float], k: int) -> int | None:
    """Count overlap among the k lowest-risk layouts."""
    common = sorted(set(scores_a) & set(scores_b))
    if not common:
        return None
    k = min(k, len(common))
    if k <= 0:
        return None
    top_a = {layout_id for layout_id, _ in sorted(((k_, scores_a[k_]) for k_ in common), key=lambda item: item[1])[:k]}
    top_b = {layout_id for layout_id, _ in sorted(((k_, scores_b[k_]) for k_ in common), key=lambda item: item[1])[:k]}
    return len(top_a & top_b)


def pairwise_summary(run_entries: list[dict]) -> dict:
    """Summarize pairwise ranking stability across repeated splits."""
    spearman_values: list[float] = []
    top5_values: list[float] = []

    for left, right in itertools.combinations(run_entries, 2):
        comparison = compare_rankings(left["pred_scores"], right["pred_scores"])
        spearman = comparison.get("spearman_vs_truth")
        top5 = comparison.get("top5_overlap_vs_truth")
        if spearman is not None:
            spearman_values.append(float(spearman))
        if top5 is not None:
            top5_values.append(float(top5))

    return {
        "num_pairs": math.comb(len(run_entries), 2) if len(run_entries) >= 2 else 0,
        "spearman": summarize_metric(spearman_values),
        "top5_overlap": summarize_metric(top5_values),
    }


def build_markdown(summary: dict) -> str:
    """Render a short markdown report."""
    lines = [
        "# Repeated Split Stability Summary",
        "",
        f"Generated at: {summary['created_at']}",
        f"Pilot root: `{summary['pilot_root']}`",
        f"Train seeds: `{summary['train_seeds']}`",
        f"Split seeds: `{summary['split_seeds']}`",
        "",
    ]

    for arm, arm_summary in summary["arms"].items():
        overall = arm_summary["overall"]
        lines.extend(
            [
                f"## Arm {arm}",
                "",
                f"- Runs: `{overall['num_runs']}`",
                f"- Truth score span: `{arm_summary['truth_score_span']}`",
                f"- Spearman vs truth mean/std: `{overall['spearman_vs_truth']['mean']}` / `{overall['spearman_vs_truth']['std']}`",
                f"- Top-5 overlap vs truth mean/std: `{overall['top5_overlap_vs_truth']['mean']}` / `{overall['top5_overlap_vs_truth']['std']}`",
                f"- Pred score span mean/std: `{overall['pred_score_span']['mean']}` / `{overall['pred_score_span']['std']}`",
                f"- Degenerate val splits: `{overall['degenerate_val_splits']}`",
                f"- Degenerate test splits: `{overall['degenerate_test_splits']}`",
                f"- Pairwise split Spearman mean/std: `{overall['pairwise_split_stability']['spearman']['mean']}` / `{overall['pairwise_split_stability']['spearman']['std']}`",
                "",
            ]
        )
        for seed_key, seed_summary in arm_summary["per_train_seed"].items():
            lines.extend(
                [
                    f"### Train Seed {seed_key}",
                    "",
                    f"- Runs: `{seed_summary['num_runs']}`",
                    f"- Spearman vs truth mean/std: `{seed_summary['spearman_vs_truth']['mean']}` / `{seed_summary['spearman_vs_truth']['std']}`",
                    f"- Top-5 overlap vs truth mean/std: `{seed_summary['top5_overlap_vs_truth']['mean']}` / `{seed_summary['top5_overlap_vs_truth']['std']}`",
                    f"- Pairwise split Spearman mean/std: `{seed_summary['pairwise_split_stability']['spearman']['mean']}` / `{seed_summary['pairwise_split_stability']['spearman']['std']}`",
                    "",
                ]
            )

    return "\n".join(lines)


def main() -> None:
    args = make_parser().parse_args()
    pilot_root = Path(args.pilot_root)
    analysis_root = pilot_root / "analysis" / args.analysis_tag
    models_root = analysis_root / "models"
    bundles_root = analysis_root / "bundles"
    rankings_root = analysis_root / "rankings"
    analysis_root.mkdir(parents=True, exist_ok=True)
    models_root.mkdir(parents=True, exist_ok=True)
    bundles_root.mkdir(parents=True, exist_ok=True)
    rankings_root.mkdir(parents=True, exist_ok=True)

    arms = parse_str_list(args.arms)
    train_seeds = parse_int_list(args.train_seeds)
    split_seeds = parse_int_list(args.split_seeds)
    py = sys.executable
    train_env = os.environ.copy()
    train_env["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    layouts_path = resolve_input_file(
        args.layouts_path,
        pilot_root / "inputs" / "layouts",
        preferred_names=[
            "layouts_ab30_mix.jsonl",
            "layouts_ab_mix.jsonl",
        ],
        glob_pattern="layouts_*mix*.jsonl",
    )
    loads_path = resolve_input_file(
        args.loads_path,
        pilot_root / "inputs" / "load_cases",
        preferred_names=[
            "load_cases_ab30.csv",
            "load_cases_ab.csv",
        ],
        glob_pattern="load_cases*.csv",
    )
    risk_cfg = default_risk_config()

    arm_results: dict[str, dict] = {}

    for arm in arms:
        dataset_dir = pilot_root / f"surrogate_dataset_{arm}"
        responses_path = pilot_root / f"aggregated_{arm}" / "responses.csv"
        truth_scores = aggregate_truth_scores(read_csv_rows(responses_path), risk_cfg)
        run_entries: list[dict] = []

        for train_seed in train_seeds:
            for split_seed in split_seeds:
                stem = f"arm{arm}_train{train_seed}_split{split_seed}"
                model_dir = models_root / stem
                bundle_dir = bundles_root / f"{stem}_bundle"
                ranking_path = rankings_root / f"{stem}.csv"

                run_if_missing(
                    f"train_{stem}",
                    model_dir / "metrics_val.json",
                    [
                        py,
                        str(SCRIPT_DIR / "train_stress_surrogate.py"),
                        "--dataset-dir",
                        str(dataset_dir),
                        "--epochs",
                        str(args.epochs),
                        "--batch-size",
                        str(args.batch_size),
                        "--device",
                        args.device,
                        "--split-mode",
                        "auto",
                        "--val-layouts",
                        str(args.val_layouts),
                        "--test-layouts",
                        str(args.test_layouts),
                        "--min-train-layouts",
                        str(args.min_train_layouts),
                        "--ranking-loss-weight",
                        str(args.ranking_loss_weight),
                        "--regression-loss-weight",
                        str(args.regression_loss_weight),
                        "--hotspot-loss-weight",
                        str(args.hotspot_loss_weight),
                        "--ranking-gap-floor",
                        str(args.ranking_gap_floor),
                        "--seed",
                        str(train_seed),
                        "--split-seed",
                        str(split_seed),
                        "--out-dir",
                        str(model_dir),
                    ],
                    force=args.force,
                    env=train_env,
                )
                run_if_missing(
                    f"bundle_{stem}",
                    bundle_dir / "bundle_manifest.json",
                    [
                        py,
                        str(SCRIPT_DIR / "export_stress_surrogate_bundle.py"),
                        "--model-dir",
                        str(model_dir),
                        "--dataset-dir",
                        str(dataset_dir),
                        "--out-dir",
                        str(bundle_dir),
                    ],
                    force=args.force,
                )
                run_if_missing(
                    f"ranking_{stem}",
                    ranking_path,
                    [
                        py,
                        str(SCRIPT_DIR / "rank_layouts_by_stress.py"),
                        "--bundle-dir",
                        str(bundle_dir),
                        "--layouts",
                        str(layouts_path),
                        "--loads",
                        str(loads_path),
                        "--out",
                        str(ranking_path),
                    ],
                    force=args.force,
                    env=train_env,
                )

                pred_scores = read_ranking_scores(ranking_path)
                ranking_compare = compare_rankings(truth_scores, pred_scores)
                metrics = read_json(model_dir / "metrics_val.json", default={}) or {}
                val_metrics = metrics.get("val", {}) or {}
                test_metrics = metrics.get("test", {}) or {}

                run_entries.append(
                    {
                        "arm": arm,
                        "train_seed": train_seed,
                        "split_seed": split_seed,
                        "model_dir": str(model_dir),
                        "bundle_dir": str(bundle_dir),
                        "ranking_path": str(ranking_path),
                        "pred_scores": pred_scores,
                        "ranking_compare": ranking_compare,
                        "best_epoch": metrics.get("best_epoch"),
                        "best_selection_metric_name": metrics.get("best_selection_metric_name"),
                        "best_selection_metric": metrics.get("best_selection_metric"),
                        "val_true_score_span": val_metrics.get("true_score_span"),
                        "test_true_score_span": test_metrics.get("true_score_span"),
                    }
                )

        per_train_seed: dict[str, dict] = {}
        overall_spearman: list[float] = []
        overall_top5: list[float] = []
        overall_pred_span: list[float] = []
        degenerate_val_splits = 0
        degenerate_test_splits = 0

        for train_seed in train_seeds:
            seed_runs = [entry for entry in run_entries if entry["train_seed"] == train_seed]
            spearman_values = []
            top5_values = []
            pred_spans = []
            for entry in seed_runs:
                compare = entry["ranking_compare"]
                spearman = compare.get("spearman_vs_truth")
                top5 = compare.get("top5_overlap_vs_truth")
                pred_span = compare.get("pred_score_span")
                if spearman is not None:
                    spearman_values.append(float(spearman))
                    overall_spearman.append(float(spearman))
                if top5 is not None:
                    top5_values.append(float(top5))
                    overall_top5.append(float(top5))
                if pred_span is not None:
                    pred_spans.append(float(pred_span))
                    overall_pred_span.append(float(pred_span))
                if (entry.get("val_true_score_span") or 0.0) <= 1e-12:
                    degenerate_val_splits += 1
                if (entry.get("test_true_score_span") or 0.0) <= 1e-12:
                    degenerate_test_splits += 1

            per_train_seed[str(train_seed)] = {
                "num_runs": len(seed_runs),
                "spearman_vs_truth": summarize_metric(spearman_values),
                "top5_overlap_vs_truth": summarize_metric(top5_values),
                "pred_score_span": summarize_metric(pred_spans),
                "pairwise_split_stability": pairwise_summary(seed_runs),
            }

        overall = {
            "num_runs": len(run_entries),
            "spearman_vs_truth": summarize_metric(overall_spearman),
            "top5_overlap_vs_truth": summarize_metric(overall_top5),
            "pred_score_span": summarize_metric(overall_pred_span),
            "degenerate_val_splits": degenerate_val_splits,
            "degenerate_test_splits": degenerate_test_splits,
            "pairwise_split_stability": pairwise_summary(run_entries),
        }

        arm_results[arm] = {
            "truth_layout_count": len(truth_scores),
            "truth_score_span": max(truth_scores.values()) - min(truth_scores.values()) if truth_scores else None,
            "per_train_seed": per_train_seed,
            "overall": overall,
            "runs": [
                {
                    key: value
                    for key, value in entry.items()
                    if key != "pred_scores"
                }
                for entry in run_entries
            ],
        }

    summary = {
        "schema_version": "ab_split_stability_summary_v1",
        "created_at": utc_now(),
        "pilot_root": str(pilot_root),
        "analysis_root": str(analysis_root),
        "arms": arm_results,
        "train_seeds": train_seeds,
        "split_seeds": split_seeds,
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "device": args.device,
            "val_layouts": args.val_layouts,
            "test_layouts": args.test_layouts,
            "min_train_layouts": args.min_train_layouts,
            "ranking_loss_weight": args.ranking_loss_weight,
            "regression_loss_weight": args.regression_loss_weight,
            "hotspot_loss_weight": args.hotspot_loss_weight,
            "ranking_gap_floor": args.ranking_gap_floor,
        },
    }

    summary_json = analysis_root / "split_stability_summary.json"
    summary_md = analysis_root / "split_stability_summary.md"
    write_json(summary_json, summary)
    summary_md.write_text(build_markdown(summary), encoding="utf-8")

    print(f"Wrote split stability summary JSON to: {summary_json}")
    print(f"Wrote split stability summary Markdown to: {summary_md}")


if __name__ == "__main__":
    main()
