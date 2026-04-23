"""
Run Phase 4 v3b high-tail surrogate stability across grouped layout splits.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

from stress_pipeline_common import read_csv_rows, utc_now, write_json


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_V3_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate surrogate v3b high-tail grouped-split stability.")
    p.add_argument("--pipeline-root", default=str(DEFAULT_V3_ROOT), help="Phase 4 v3 reliability root.")
    p.add_argument("--analysis-tag", default="surrogate_v3b_high_tail_stability", help="Analysis output subdir.")
    p.add_argument("--run-prefix", default="surrogate_v3b_high_tail", help="Model/bundle/ranking filename prefix.")
    p.add_argument("--dataset-dir", default="", help="Surrogate dataset dir.")
    p.add_argument("--layouts", default="", help="Layouts JSONL path.")
    p.add_argument("--loads", default="", help="Load cases CSV path.")
    p.add_argument("--mesh20-layout-scores", default="", help="Mesh20 layout score CSV.")
    p.add_argument("--mesh15-layout-scores", default="", help="Mesh15 spot-check layout score CSV.")
    p.add_argument("--split-seeds", default="11,17,23,29,31,37,41,43,47,53", help="Comma-separated split seeds.")
    p.add_argument("--train-seed", type=int, default=42, help="Training seed reused across split seeds.")
    p.add_argument("--epochs", type=int, default=80, help="Training epochs per split.")
    p.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    p.add_argument("--device", default="cpu", help="Training device.")
    p.add_argument("--val-layouts", type=int, default=20, help="Validation layout count.")
    p.add_argument("--test-layouts", type=int, default=20, help="Test layout count.")
    p.add_argument("--min-train-layouts", type=int, default=80, help="Minimum train layouts.")
    p.add_argument("--ranking-loss-weight", type=float, default=1.0, help="Ranking loss weight.")
    p.add_argument("--regression-loss-weight", type=float, default=1.0, help="Regression loss weight.")
    p.add_argument("--ranking-gap-floor", type=float, default=5e-4, help="Ranking gap floor.")
    p.add_argument("--selection-metric", default="auto", help="Checkpoint selection metric passed to training.")
    p.add_argument("--high-tail-target", default="region_stress_rank_combo_load_percentile", help="High-tail target.")
    p.add_argument("--high-tail-threshold", type=float, default=0.8, help="High-tail threshold.")
    p.add_argument("--high-tail-weight", type=float, default=2.5, help="High-tail sample weight multiplier.")
    p.add_argument("--tail-layout-top-k", type=int, default=0, help="True top-K layouts for tail objective.")
    p.add_argument("--tail-layout-sample-weight", type=float, default=1.0, help="Sample weight multiplier for top-K layouts.")
    p.add_argument("--hard-layout-ids", default="", help="Comma-separated hard false-negative layout ids.")
    p.add_argument("--hard-layout-weight", type=float, default=1.0, help="Weight multiplier for hard false-negative layouts.")
    p.add_argument("--hard-layout-weight-map", default="", help="Per-layout hard weights passed to training.")
    p.add_argument("--tail-pairwise-loss-weight", type=float, default=0.0, help="Extra tail-weighted pairwise loss weight.")
    p.add_argument("--tail-listwise-loss-weight", type=float, default=0.0, help="Tail listwise loss weight.")
    p.add_argument("--tail-topk-loss-weight", type=float, default=0.0, help="Tail top-K push loss weight.")
    p.add_argument("--tail-listwise-temperature", type=float, default=0.08, help="Tail listwise softmax temperature.")
    p.add_argument("--tail-topk-margin", type=float, default=0.02, help="Tail top-K push margin.")
    p.add_argument("--force", action="store_true", help="Re-run steps even when outputs exist.")
    return p


def parse_int_list(raw: str) -> list[int]:
    return [int(token.strip()) for token in str(raw).split(",") if token.strip()]


def read_scores(path: Path, field: str) -> dict[str, float]:
    rows = read_csv_rows(path)
    scores = {}
    for row in rows:
        layout_id = row.get("layout_id", "")
        if not layout_id:
            continue
        value = row.get(field)
        if value in ("", None):
            continue
        scores[layout_id] = float(value)
    return scores


def rankdata(values: list[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: (values[i], i))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def corr(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2:
        return None
    left_mean = statistics.fmean(left)
    right_mean = statistics.fmean(right)
    left_var = sum((x - left_mean) ** 2 for x in left)
    right_var = sum((y - right_mean) ** 2 for y in right)
    if left_var <= 0 or right_var <= 0:
        return None
    cov = sum((x - left_mean) * (y - right_mean) for x, y in zip(left, right))
    return float(cov / math.sqrt(left_var * right_var))


def pairwise_agreement(pred_values: list[float], true_values: list[float]) -> dict:
    concordant = 0
    discordant = 0
    ties = 0
    for i in range(len(pred_values)):
        for j in range(i + 1, len(pred_values)):
            pred_diff = pred_values[i] - pred_values[j]
            true_diff = true_values[i] - true_values[j]
            if pred_diff == 0 or true_diff == 0:
                ties += 1
            elif pred_diff * true_diff > 0:
                concordant += 1
            else:
                discordant += 1
    comparable = concordant + discordant
    return {
        "agreement": None if comparable == 0 else float(concordant / comparable),
        "concordant": concordant,
        "discordant": discordant,
        "ties": ties,
        "comparable_pairs": comparable,
    }


def top_overlap(layout_ids: list[str], pred_values: list[float], true_values: list[float], k: int, high: bool) -> int | None:
    k = min(k, len(layout_ids))
    if k <= 0:
        return None
    pred_order = sorted(range(len(layout_ids)), key=lambda i: (pred_values[i], layout_ids[i]), reverse=high)[:k]
    true_order = sorted(range(len(layout_ids)), key=lambda i: (true_values[i], layout_ids[i]), reverse=high)[:k]
    return int(len(set(pred_order) & set(true_order)))


def compare_scores(pred_scores: dict[str, float], true_scores: dict[str, float], layout_subset: list[str] | None = None) -> dict:
    layout_ids = sorted(set(pred_scores) & set(true_scores))
    if layout_subset is not None:
        allowed = set(layout_subset)
        layout_ids = [layout_id for layout_id in layout_ids if layout_id in allowed]
    pred_values = [pred_scores[layout_id] for layout_id in layout_ids]
    true_values = [true_scores[layout_id] for layout_id in layout_ids]
    diffs = [pred - truth for pred, truth in zip(pred_values, true_values)]
    return {
        "num_layouts": len(layout_ids),
        "mae": None if not diffs else float(statistics.fmean(abs(v) for v in diffs)),
        "rmse": None if not diffs else float(math.sqrt(statistics.fmean(v * v for v in diffs))),
        "pearson": corr(pred_values, true_values),
        "spearman": corr(rankdata(pred_values), rankdata(true_values)),
        "pairwise": pairwise_agreement(pred_values, true_values),
        "pred_score_span": None if not pred_values else float(max(pred_values) - min(pred_values)),
        "true_score_span": None if not true_values else float(max(true_values) - min(true_values)),
        "low_top3_overlap": top_overlap(layout_ids, pred_values, true_values, 3, high=False),
        "low_top5_overlap": top_overlap(layout_ids, pred_values, true_values, 5, high=False),
        "low_top10_overlap": top_overlap(layout_ids, pred_values, true_values, 10, high=False),
        "high_top3_overlap": top_overlap(layout_ids, pred_values, true_values, 3, high=True),
        "high_top5_overlap": top_overlap(layout_ids, pred_values, true_values, 5, high=True),
        "high_top10_overlap": top_overlap(layout_ids, pred_values, true_values, 10, high=True),
    }


def read_prediction_scores(path: Path) -> dict[str, float]:
    return read_scores(path, "score_total")


def write_status(path: Path, payload: dict) -> None:
    payload = dict(payload)
    payload["updated_at"] = utc_now()
    write_json(path, payload)


def run_step(name: str, command: list[str], *, cwd: Path, env: dict[str, str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"[{utc_now()}] START {name}\n")
        log.write(" ".join(command) + "\n")
        log.flush()
        subprocess.run(command, cwd=str(cwd), env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        log.write(f"[{utc_now()}] DONE {name}\n")


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def split_layout_sets(dataset_dir: Path, effective_split_path: Path) -> dict[str, list[str]]:
    sample_rows = read_csv_rows(dataset_dir / "sample_index.csv")
    sample_to_layout = {}
    for row in sample_rows:
        sample_to_layout[int(row["sample_id"])] = row.get("layout_id", "")
    split = read_json(effective_split_path)
    layout_sets = {}
    for key in ("train", "val", "test"):
        layout_sets[key] = sorted({sample_to_layout[idx] for idx in split.get(key, []) if idx in sample_to_layout})
    layout_sets["all"] = sorted({row.get("layout_id", "") for row in sample_rows if row.get("layout_id", "")})
    return layout_sets


def summarize(values: list[float | int | None]) -> dict:
    numeric = [float(v) for v in values if v is not None]
    if not numeric:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "count": len(numeric),
        "mean": float(statistics.fmean(numeric)),
        "std": float(statistics.pstdev(numeric)) if len(numeric) > 1 else 0.0,
        "min": float(min(numeric)),
        "max": float(max(numeric)),
    }


def build_markdown(summary: dict) -> str:
    lines = [
        "# Surrogate V3B High-Tail Stability",
        "",
        f"Generated at: `{summary['created_at']}`",
        f"Dataset: `{summary['dataset_dir']}`",
        f"Split seeds: `{summary['split_seeds']}`",
        f"High-tail: `{summary['high_tail']}`",
        f"Tail objective: `{summary.get('tail_objective', {})}`",
        "",
        "## Mesh20 Stability",
        "",
        "| split_seed | test Spearman | test pairwise | test high top5 | all Spearman | all high top10 | mesh15 Spearman | mesh15 high top5 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in summary["runs"]:
        test = run["mesh20_split_metrics"]["test"]
        all_metrics = run["mesh20_split_metrics"]["all"]
        mesh15 = run["mesh15_sanity"]["pred_vs_mesh15"]
        lines.append(
            f"| {run['split_seed']} | "
            f"{test['spearman']:.6f} | "
            f"{test['pairwise']['agreement']:.6f} | "
            f"{test['high_top5_overlap']} | "
            f"{all_metrics['spearman']:.6f} | "
            f"{all_metrics['high_top10_overlap']} | "
            f"{mesh15['spearman']:.6f} | "
            f"{mesh15['high_top5_overlap']} |"
        )

    aggregate = summary["aggregate"]
    lines.extend(
        [
            "",
            "## Aggregate",
            "",
            f"- Test Spearman mean/std: `{aggregate['test_spearman']['mean']}` / `{aggregate['test_spearman']['std']}`",
            f"- Test pairwise mean/std: `{aggregate['test_pairwise_agreement']['mean']}` / `{aggregate['test_pairwise_agreement']['std']}`",
            f"- Test high top5 mean/std: `{aggregate['test_high_top5_overlap']['mean']}` / `{aggregate['test_high_top5_overlap']['std']}`",
            f"- All-layout Spearman mean/std: `{aggregate['all_spearman']['mean']}` / `{aggregate['all_spearman']['std']}`",
            f"- All-layout high top10 mean/std: `{aggregate['all_high_top10_overlap']['mean']}` / `{aggregate['all_high_top10_overlap']['std']}`",
            f"- Mesh15 spot-check Spearman mean/std: `{aggregate['mesh15_spearman']['mean']}` / `{aggregate['mesh15_spearman']['std']}`",
            f"- Mesh15 high top5 mean/std: `{aggregate['mesh15_high_top5_overlap']['mean']}` / `{aggregate['mesh15_high_top5_overlap']['std']}`",
            "",
            "## Mesh15 Reference",
            "",
            f"- Mesh20 truth vs mesh15 truth on common layouts: `{summary['mesh20_vs_mesh15_reference']}`",
            "",
            "## Notes",
            "",
            "- Mesh20 truth is `region_stress_rank_combo_mean` from v3a mesh20 batch.",
            "- Mesh15 sanity uses the 18 spot-check layouts only.",
            "- High-risk overlap means overlap among highest-risk layouts, where larger score means higher risk.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = make_parser().parse_args()
    pipeline_root = Path(args.pipeline_root)
    dataset_dir = Path(args.dataset_dir) if args.dataset_dir else pipeline_root / "surrogate_dataset_region_rank_v3a_mesh20"
    layouts_path = Path(args.layouts) if args.layouts else pipeline_root / "inputs" / "layouts" / "layouts_v3a_mix150.jsonl"
    loads_path = Path(args.loads) if args.loads else pipeline_root / "inputs" / "load_cases" / "load_cases_v3_smoke6.csv"
    mesh20_scores_path = (
        Path(args.mesh20_layout_scores)
        if args.mesh20_layout_scores
        else pipeline_root / "aggregated" / "v3a_mesh20" / "scores" / "layout_region_score_v3.csv"
    )
    mesh15_scores_path = (
        Path(args.mesh15_layout_scores)
        if args.mesh15_layout_scores
        else pipeline_root / "aggregated" / "v3a_mesh15_spotcheck" / "scores" / "layout_region_score_v3.csv"
    )

    analysis_root = pipeline_root / "analysis" / args.analysis_tag
    rankings_root = analysis_root / "rankings"
    logs_root = analysis_root / "logs"
    models_root = pipeline_root / "models"
    bundles_root = pipeline_root / "bundles"
    analysis_root.mkdir(parents=True, exist_ok=True)
    rankings_root.mkdir(parents=True, exist_ok=True)
    logs_root.mkdir(parents=True, exist_ok=True)

    status_path = analysis_root / "run_status.json"
    split_seeds = parse_int_list(args.split_seeds)
    py = sys.executable
    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    mesh20_truth = read_scores(mesh20_scores_path, "region_stress_rank_combo_mean")
    mesh15_truth = read_scores(mesh15_scores_path, "region_stress_rank_combo_mean")
    mesh20_vs_mesh15_reference = compare_scores(mesh20_truth, mesh15_truth)

    runs = []
    for run_index, split_seed in enumerate(split_seeds, start=1):
        stem = f"{args.run_prefix}_train{args.train_seed}_split{split_seed}"
        model_dir = models_root / stem
        bundle_dir = bundles_root / f"{stem}_bundle"
        ranking_path = rankings_root / f"{stem}_ranking.csv"
        log_path = logs_root / f"{stem}.log"

        write_status(
            status_path,
            {
                "state": "running",
                "run_index": run_index,
                "run_count": len(split_seeds),
                "split_seed": split_seed,
                "step": "train",
                "model_dir": str(model_dir),
            },
        )

        if args.force or not (model_dir / "metrics_val.json").exists():
            train_cmd = [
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
                "layout_grouped",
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
                "--ranking-gap-floor",
                str(args.ranking_gap_floor),
                "--selection-metric",
                args.selection_metric,
                "--high-tail-target",
                args.high_tail_target,
                "--high-tail-threshold",
                str(args.high_tail_threshold),
                "--high-tail-weight",
                str(args.high_tail_weight),
                "--tail-layout-top-k",
                str(args.tail_layout_top_k),
                "--tail-layout-sample-weight",
                str(args.tail_layout_sample_weight),
                "--hard-layout-ids",
                args.hard_layout_ids,
                "--hard-layout-weight",
                str(args.hard_layout_weight),
                "--hard-layout-weight-map",
                args.hard_layout_weight_map,
                "--tail-pairwise-loss-weight",
                str(args.tail_pairwise_loss_weight),
                "--tail-listwise-loss-weight",
                str(args.tail_listwise_loss_weight),
                "--tail-topk-loss-weight",
                str(args.tail_topk_loss_weight),
                "--tail-listwise-temperature",
                str(args.tail_listwise_temperature),
                "--tail-topk-margin",
                str(args.tail_topk_margin),
                "--seed",
                str(args.train_seed),
                "--split-seed",
                str(split_seed),
                "--out-dir",
                str(model_dir),
            ]
            run_step(f"train split {split_seed}", train_cmd, cwd=SCRIPT_DIR, env=env, log_path=log_path)

        write_status(
            status_path,
            {
                "state": "running",
                "run_index": run_index,
                "run_count": len(split_seeds),
                "split_seed": split_seed,
                "step": "export_bundle",
                "model_dir": str(model_dir),
            },
        )
        if args.force or not (bundle_dir / "bundle_manifest.json").exists():
            run_step(
                f"bundle split {split_seed}",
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
                cwd=SCRIPT_DIR,
                env=env,
                log_path=log_path,
            )

        write_status(
            status_path,
            {
                "state": "running",
                "run_index": run_index,
                "run_count": len(split_seeds),
                "split_seed": split_seed,
                "step": "rank_layouts",
                "model_dir": str(model_dir),
            },
        )
        if args.force or not ranking_path.exists():
            run_step(
                f"rank split {split_seed}",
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
                cwd=SCRIPT_DIR,
                env=env,
                log_path=log_path,
            )

        metrics = read_json(model_dir / "metrics_val.json")
        pred_scores = read_prediction_scores(ranking_path)
        layout_sets = split_layout_sets(dataset_dir, model_dir / "effective_split.json")
        mesh20_split_metrics = {
            split_name: compare_scores(pred_scores, mesh20_truth, layout_ids)
            for split_name, layout_ids in layout_sets.items()
        }
        mesh15_sanity = {
            "pred_vs_mesh15": compare_scores(pred_scores, mesh15_truth),
            "mesh20_truth_vs_mesh15": mesh20_vs_mesh15_reference,
        }
        run_entry = {
            "split_seed": split_seed,
            "train_seed": args.train_seed,
            "model_dir": str(model_dir.resolve()),
            "bundle_dir": str(bundle_dir.resolve()),
            "ranking_path": str(ranking_path.resolve()),
            "best_epoch": metrics.get("best_epoch"),
            "best_selection_metric_name": metrics.get("best_selection_metric_name"),
            "best_selection_metric": metrics.get("best_selection_metric"),
            "high_tail_weighting": metrics.get("high_tail_weighting"),
            "tail_layout_weighting": metrics.get("tail_layout_weighting"),
            "tail_objective": metrics.get("tail_objective"),
            "trainer_metrics": {
                key: {
                    "layout_score_spearman": (metrics.get(key) or {}).get("layout_score_spearman"),
                    "layout_score_mae": (metrics.get(key) or {}).get("layout_score_mae"),
                    "layout_score_rmse": (metrics.get(key) or {}).get("layout_score_rmse"),
                    "top5_overlap": (metrics.get(key) or {}).get("top5_overlap"),
                    "bottom5_overlap": (metrics.get(key) or {}).get("bottom5_overlap"),
                }
                for key in ("train", "val", "test")
            },
            "mesh20_split_metrics": mesh20_split_metrics,
            "mesh15_sanity": mesh15_sanity,
        }
        runs.append(run_entry)

        partial = {
            "schema_version": "surrogate_v3b_high_tail_stability_v1",
            "created_at": utc_now(),
            "dataset_dir": str(dataset_dir.resolve()),
            "analysis_root": str(analysis_root.resolve()),
            "split_seeds": split_seeds,
            "runs": runs,
        }
        write_json(analysis_root / "stability_summary_partial.json", partial)

    aggregate = {
        "test_spearman": summarize([run["mesh20_split_metrics"]["test"]["spearman"] for run in runs]),
        "test_pairwise_agreement": summarize(
            [run["mesh20_split_metrics"]["test"]["pairwise"]["agreement"] for run in runs]
        ),
        "test_high_top5_overlap": summarize([run["mesh20_split_metrics"]["test"]["high_top5_overlap"] for run in runs]),
        "all_spearman": summarize([run["mesh20_split_metrics"]["all"]["spearman"] for run in runs]),
        "all_pairwise_agreement": summarize(
            [run["mesh20_split_metrics"]["all"]["pairwise"]["agreement"] for run in runs]
        ),
        "all_high_top10_overlap": summarize([run["mesh20_split_metrics"]["all"]["high_top10_overlap"] for run in runs]),
        "mesh15_spearman": summarize([run["mesh15_sanity"]["pred_vs_mesh15"]["spearman"] for run in runs]),
        "mesh15_pairwise_agreement": summarize(
            [run["mesh15_sanity"]["pred_vs_mesh15"]["pairwise"]["agreement"] for run in runs]
        ),
        "mesh15_high_top5_overlap": summarize(
            [run["mesh15_sanity"]["pred_vs_mesh15"]["high_top5_overlap"] for run in runs]
        ),
    }
    summary = {
        "schema_version": "surrogate_v3b_high_tail_stability_v1",
        "created_at": utc_now(),
        "dataset_dir": str(dataset_dir.resolve()),
        "layouts": str(layouts_path.resolve()),
        "loads": str(loads_path.resolve()),
        "mesh20_layout_scores": str(mesh20_scores_path.resolve()),
        "mesh15_layout_scores": str(mesh15_scores_path.resolve()),
        "analysis_root": str(analysis_root.resolve()),
        "split_seeds": split_seeds,
        "train_seed": args.train_seed,
        "config": vars(args),
        "high_tail": {
            "target": args.high_tail_target,
            "threshold": args.high_tail_threshold,
            "weight": args.high_tail_weight,
        },
        "tail_objective": {
            "tail_layout_top_k": args.tail_layout_top_k,
            "tail_layout_sample_weight": args.tail_layout_sample_weight,
            "hard_layout_ids": args.hard_layout_ids,
            "hard_layout_weight": args.hard_layout_weight,
            "hard_layout_weight_map": args.hard_layout_weight_map,
            "tail_pairwise_loss_weight": args.tail_pairwise_loss_weight,
            "tail_listwise_loss_weight": args.tail_listwise_loss_weight,
            "tail_topk_loss_weight": args.tail_topk_loss_weight,
            "tail_listwise_temperature": args.tail_listwise_temperature,
            "tail_topk_margin": args.tail_topk_margin,
        },
        "mesh20_vs_mesh15_reference": mesh20_vs_mesh15_reference,
        "aggregate": aggregate,
        "runs": runs,
    }
    write_json(analysis_root / "stability_summary.json", summary)
    (analysis_root / "stability_summary.md").write_text(build_markdown(summary), encoding="utf-8")
    write_status(
        status_path,
        {
            "state": "completed",
            "run_index": len(split_seeds),
            "run_count": len(split_seeds),
            "step": "completed",
            "summary": str((analysis_root / "stability_summary.json").resolve()),
        },
    )
    print(f"Wrote stability summary to: {analysis_root / 'stability_summary.json'}")
    print(f"Wrote stability markdown to: {analysis_root / 'stability_summary.md'}")


if __name__ == "__main__":
    main()
