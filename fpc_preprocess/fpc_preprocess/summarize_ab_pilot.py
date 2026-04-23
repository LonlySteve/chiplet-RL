"""
Summarize the FlexChip A/B pilot into morning-friendly JSON and Markdown reports.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from stress_pipeline_common import default_risk_config, read_json, utc_now, write_json


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Summarize an A/B stress pilot run.")
    p.add_argument(
        "--pilot-root",
        default=str(Path(__file__).resolve().parent / "stress_pipeline_ab_pilot_v1"),
        help="Root directory for the A/B pilot outputs.",
    )
    p.add_argument("--seed", type=int, default=42, help="Seed label used in model/ranking file names.")
    return p


def read_csv_rows(path: Path) -> list[dict]:
    """Read a CSV file into rows."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def safe_float(value, default: float = 0.0) -> float:
    """Parse float-like values with a safe fallback."""
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def rankdata_average(values: list[float]) -> list[float]:
    """Average-rank helper without scipy."""
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def spearman_corr(a: list[float], b: list[float]) -> float | None:
    """Compute Spearman correlation."""
    if len(a) < 2 or len(b) < 2 or len(a) != len(b):
        return None
    ra = rankdata_average(a)
    rb = rankdata_average(b)
    mean_a = sum(ra) / len(ra)
    mean_b = sum(rb) / len(rb)
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(ra, rb))
    std_a = math.sqrt(sum((x - mean_a) ** 2 for x in ra))
    std_b = math.sqrt(sum((y - mean_b) ** 2 for y in rb))
    if std_a <= 0 or std_b <= 0:
        return None
    return cov / (std_a * std_b)


def topk_overlap(pred_scores: list[float], truth_scores: list[float], k: int) -> int | None:
    """Count overlap of the k lowest-risk layouts."""
    if not pred_scores or not truth_scores:
        return None
    k = min(k, len(pred_scores), len(truth_scores))
    if k <= 0:
        return None
    pred_idx = sorted(range(len(pred_scores)), key=lambda i: pred_scores[i])[:k]
    truth_idx = sorted(range(len(truth_scores)), key=lambda i: truth_scores[i])[:k]
    return len(set(pred_idx) & set(truth_idx))


def summarize_numeric(values: list[float]) -> dict:
    """Return a compact numeric summary."""
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "span": None}
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
        "span": max(values) - min(values),
    }


def tail_mean(values: list[float], tail_quantile: float = 0.95) -> float:
    """Return a CVaR-style upper tail mean."""
    if not values:
        return 0.0
    tail_fraction = max(0.0, min(1.0, 1.0 - tail_quantile))
    tail_count = max(1, int(math.ceil(len(values) * tail_fraction)))
    return sum(sorted(values)[-tail_count:]) / float(tail_count)


def compute_row_risk(row: dict, risk_cfg: dict) -> float:
    """Compute the per-load scalar risk used by ranking."""
    metric_weights = risk_cfg.get("metric_weights", {}) or {}
    sigma_ref = max(safe_float(risk_cfg.get("sigma_ref_mpa"), 100.0), 1e-6)
    return (
        safe_float(metric_weights.get("sigma_vm_max"), 1.0) * safe_float(row.get("sigma_vm_max_mpa"), 0.0) / sigma_ref
        + safe_float(metric_weights.get("sigma_vm_p95"), 1.0) * safe_float(row.get("sigma_vm_p95_mpa"), 0.0) / sigma_ref
        + safe_float(metric_weights.get("high_stress_area_ratio"), 1.0) * safe_float(row.get("high_stress_area_ratio"), 0.0)
    )


def aggregate_truth_scores(responses: list[dict], risk_cfg: dict) -> dict[str, float]:
    """Aggregate responses.csv rows into layout-level truth scores."""
    grouped: dict[str, list[float]] = {}
    for row in responses:
        if row.get("solver_status") != "succeeded":
            continue
        layout_id = row.get("layout_id", "")
        grouped.setdefault(layout_id, []).append(compute_row_risk(row, risk_cfg))

    alpha = safe_float(risk_cfg.get("alpha"), 1.0)
    beta = safe_float(risk_cfg.get("beta"), 1.0)
    gamma = safe_float(risk_cfg.get("gamma"), 1.0)

    scores: dict[str, float] = {}
    for layout_id, risk_values in grouped.items():
        risk_mean = sum(risk_values) / len(risk_values)
        risk_cvar95 = tail_mean(risk_values, tail_quantile=0.95)
        risk_worst = max(risk_values)
        scores[layout_id] = alpha * risk_mean + beta * risk_cvar95 + gamma * risk_worst
    return scores


def read_ranking_scores(path: Path) -> dict[str, float]:
    """Load layout score_total from a ranking CSV."""
    rows = read_csv_rows(path)
    return {row.get("layout_id", ""): safe_float(row.get("score_total"), 0.0) for row in rows}


def compare_rankings(truth_scores: dict[str, float], pred_scores: dict[str, float]) -> dict:
    """Compare predicted and truth rankings over the common layout set."""
    common_layouts = sorted(set(truth_scores) & set(pred_scores))
    if not common_layouts:
        return {
            "num_common_layouts": 0,
            "spearman_vs_truth": None,
            "top5_overlap_vs_truth": None,
            "top10_overlap_vs_truth": None,
            "pred_score_span": None,
            "truth_score_span": None,
        }

    truth_vals = [truth_scores[k] for k in common_layouts]
    pred_vals = [pred_scores[k] for k in common_layouts]
    pred_summary = summarize_numeric(pred_vals)
    truth_summary = summarize_numeric(truth_vals)
    return {
        "num_common_layouts": len(common_layouts),
        "spearman_vs_truth": spearman_corr(pred_vals, truth_vals),
        "top5_overlap_vs_truth": topk_overlap(pred_vals, truth_vals, 5),
        "top10_overlap_vs_truth": topk_overlap(pred_vals, truth_vals, 10),
        "pred_score_span": pred_summary["span"],
        "truth_score_span": truth_summary["span"],
    }


def summarize_arm(pilot_root: Path, arm: str, seed: int, risk_cfg: dict) -> dict:
    """Collect one arm's aggregated, training, and ranking summaries."""
    agg_dir = pilot_root / f"aggregated_{arm}"
    responses = read_csv_rows(agg_dir / "responses.csv")
    manifest = read_json(agg_dir / "dataset_build_manifest.json", default={}) or {}
    metrics_path = pilot_root / "models" / f"stress_surrogate_ab_{arm}_seed{seed}" / "metrics_val.json"
    ranking_path = pilot_root / "analysis" / f"ranking_ab_{arm}_seed{seed}.csv"

    sigma_vm_max = [safe_float(row.get("sigma_vm_max_mpa")) for row in responses]
    sigma_vm_p95 = [safe_float(row.get("sigma_vm_p95_mpa")) for row in responses]
    area_ratio = [safe_float(row.get("high_stress_area_ratio")) for row in responses]

    truth_scores = aggregate_truth_scores(responses, risk_cfg)
    truth_summary = summarize_numeric(list(truth_scores.values()))
    pred_scores = read_ranking_scores(ranking_path) if ranking_path.exists() else {}
    ranking_compare = compare_rankings(truth_scores, pred_scores)
    metrics = read_json(metrics_path, default={}) or {}

    return {
        "arm": arm,
        "responses_count": len(responses),
        "dataset_manifest": manifest,
        "response_stats": {
            "sigma_vm_max_mpa": summarize_numeric(sigma_vm_max),
            "sigma_vm_p95_mpa": summarize_numeric(sigma_vm_p95),
            "high_stress_area_ratio": summarize_numeric(area_ratio),
        },
        "truth_layout_scores": {
            "count": len(truth_scores),
            "span": truth_summary["span"],
        },
        "training_metrics": metrics,
        "ranking_compare": ranking_compare,
    }


def build_markdown(summary: dict) -> str:
    """Render a short markdown report."""
    arm_a = summary["arm_A"]
    arm_b = summary["arm_B"]
    lines = [
        "# A/B Pilot Morning Summary",
        "",
        f"Generated at: {summary['created_at']}",
        "",
        "## Snapshot",
        "",
        f"- Seed: `{summary['seed']}`",
        f"- A responses: `{arm_a['responses_count']}`",
        f"- B responses: `{arm_b['responses_count']}`",
        f"- A truth score span: `{arm_a['truth_layout_scores']['span']}`",
        f"- B truth score span: `{arm_b['truth_layout_scores']['span']}`",
        f"- A predicted score span: `{arm_a['ranking_compare']['pred_score_span']}`",
        f"- B predicted score span: `{arm_b['ranking_compare']['pred_score_span']}`",
        f"- A vs truth Spearman: `{arm_a['ranking_compare']['spearman_vs_truth']}`",
        f"- B vs truth Spearman: `{arm_b['ranking_compare']['spearman_vs_truth']}`",
        "",
        "## Quick Read",
        "",
        "优先看这三件事：",
        f"- B 组 `sigma_vm_max` span 是否高于 A：`{summary['comparisons']['sigma_vm_max_span_ratio_B_over_A']}`",
        f"- B 组 truth score span 是否高于 A：`{summary['comparisons']['truth_score_span_ratio_B_over_A']}`",
        f"- B 组 predicted score span 是否高于 A：`{summary['comparisons']['pred_score_span_ratio_B_over_A']}`",
        "",
        "## Recommendation",
        "",
        summary["recommendation"],
        "",
    ]
    return "\n".join(lines)


def ratio(numerator: float | None, denominator: float | None) -> float | None:
    """Safe ratio helper."""
    if numerator is None or denominator in (None, 0):
        return None
    return numerator / denominator


def main() -> None:
    args = make_parser().parse_args()
    pilot_root = Path(args.pilot_root)
    analysis_dir = pilot_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    risk_cfg = default_risk_config()
    arm_a = summarize_arm(pilot_root, "A", args.seed, risk_cfg)
    arm_b = summarize_arm(pilot_root, "B", args.seed, risk_cfg)

    a_truth_span = arm_a["truth_layout_scores"]["span"]
    b_truth_span = arm_b["truth_layout_scores"]["span"]
    a_pred_span = arm_a["ranking_compare"]["pred_score_span"]
    b_pred_span = arm_b["ranking_compare"]["pred_score_span"]
    a_sigma_span = arm_a["response_stats"]["sigma_vm_max_mpa"]["span"]
    b_sigma_span = arm_b["response_stats"]["sigma_vm_max_mpa"]["span"]

    comparisons = {
        "sigma_vm_max_span_ratio_B_over_A": ratio(b_sigma_span, a_sigma_span),
        "truth_score_span_ratio_B_over_A": ratio(b_truth_span, a_truth_span),
        "pred_score_span_ratio_B_over_A": ratio(b_pred_span, a_pred_span),
    }

    recommendation = (
        "B 组更值得继续推进 refined mesh 方向。"
        if (comparisons["truth_score_span_ratio_B_over_A"] or 0.0) > 1.05
        and (comparisons["pred_score_span_ratio_B_over_A"] or 0.0) > 1.05
        else "B 组尚未明显优于 A 组；下一步要谨慎评估是否继续加密网格，还是转向更高保真建模。"
    )

    summary = {
        "schema_version": "ab_pilot_summary_v1",
        "created_at": utc_now(),
        "seed": args.seed,
        "arm_A": arm_a,
        "arm_B": arm_b,
        "comparisons": comparisons,
        "recommendation": recommendation,
    }

    json_path = analysis_dir / f"ab_pilot_summary_seed{args.seed}.json"
    md_path = analysis_dir / f"ab_pilot_summary_seed{args.seed}.md"
    write_json(json_path, summary)
    md_path.write_text(build_markdown(summary), encoding="utf-8")

    print(f"Wrote A/B pilot summary JSON to: {json_path}")
    print(f"Wrote A/B pilot summary Markdown to: {md_path}")


if __name__ == "__main__":
    main()
