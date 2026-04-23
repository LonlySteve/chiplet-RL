"""
Compare two RL stress probe CSV files.

The comparison is intentionally lightweight: it reports HPWL, placement quality,
stress_score_v2, source-to-source deltas, and within-source correlations.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from stress_pipeline_common import read_csv_rows, read_json, utc_now, write_json


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Compare two stress probe CSV outputs.")
    p.add_argument("--left-csv", required=True, help="Left/source A probe CSV.")
    p.add_argument("--right-csv", required=True, help="Right/source B probe CSV.")
    p.add_argument("--left-summary", default="", help="Optional left summary JSON.")
    p.add_argument("--right-summary", default="", help="Optional right summary JSON.")
    p.add_argument("--left-label", default="left", help="Left label.")
    p.add_argument("--right-label", default="right", help="Right label.")
    p.add_argument("--out-json", required=True, help="Output comparison JSON.")
    p.add_argument("--out-md", required=True, help="Output comparison Markdown.")
    return p


def safe_float(value, default=None):
    """Parse a float safely."""
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def values(rows: list[dict], field: str) -> list[float]:
    """Collect numeric field values."""
    result = []
    for row in rows:
        value = safe_float(row.get(field))
        if value is not None:
            result.append(value)
    return result


def summarize(nums: list[float]) -> dict:
    """Summarize numeric values."""
    if not nums:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None, "span": None}
    arr = np.asarray(nums, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "span": float(arr.max() - arr.min()),
    }


def corr(left: list[float], right: list[float]) -> float | None:
    """Compute Pearson correlation when defined."""
    if len(left) < 2 or len(left) != len(right):
        return None
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.std() <= 0 or b.std() <= 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def summarize_source(rows: list[dict], source_summary: dict | None = None) -> dict:
    """Summarize one source's probe rows."""
    hpwl = values(rows, "hpwl_mm")
    quality = values(rows, "placement_quality")
    stress = values(rows, "stress_score_v2")
    return {
        "count": len(rows),
        "hpwl_mm": summarize(hpwl),
        "placement_quality": summarize(quality),
        "stress_score_v2": summarize(stress),
        "correlations": {
            "hpwl_vs_stress_score_v2": corr(hpwl, stress),
            "placement_quality_vs_stress_score_v2": corr(quality, stress),
        },
        "source_summary": source_summary or {},
    }


def relative_delta(right_mean: float | None, left_mean: float | None) -> float | None:
    """Return fractional right-vs-left delta."""
    if right_mean is None or left_mean in (None, 0):
        return None
    return float((right_mean - left_mean) / left_mean)


def build_markdown(summary: dict) -> str:
    """Render comparison Markdown."""
    left_label = summary["left_label"]
    right_label = summary["right_label"]
    left = summary["sources"][left_label]
    right = summary["sources"][right_label]
    delta = summary["right_vs_left_delta"]
    lines = [
        "# RL Stress Probe Comparison",
        "",
        f"Generated at: {summary['created_at']}",
        f"Left: `{left_label}`",
        f"Right: `{right_label}`",
        "",
        "## Snapshot",
        "",
        f"- `{left_label}` count: `{left['count']}`",
        f"- `{right_label}` count: `{right['count']}`",
        f"- HPWL mean delta right-vs-left: `{delta['hpwl_mean_delta_frac']}`",
        f"- placement_quality mean delta right-vs-left: `{delta['placement_quality_mean_delta_frac']}`",
        f"- stress_score_v2 mean delta right-vs-left: `{delta['stress_score_mean_delta_frac']}`",
        "",
        f"## {left_label}",
        "",
        f"- HPWL mean/std/min/max: `{left['hpwl_mm']['mean']}` / `{left['hpwl_mm']['std']}` / `{left['hpwl_mm']['min']}` / `{left['hpwl_mm']['max']}`",
        f"- placement_quality mean/std: `{left['placement_quality']['mean']}` / `{left['placement_quality']['std']}`",
        f"- stress_score_v2 mean/std/min/max: `{left['stress_score_v2']['mean']}` / `{left['stress_score_v2']['std']}` / `{left['stress_score_v2']['min']}` / `{left['stress_score_v2']['max']}`",
        f"- HPWL vs stress corr: `{left['correlations']['hpwl_vs_stress_score_v2']}`",
        f"- placement_quality vs stress corr: `{left['correlations']['placement_quality_vs_stress_score_v2']}`",
        "",
        f"## {right_label}",
        "",
        f"- HPWL mean/std/min/max: `{right['hpwl_mm']['mean']}` / `{right['hpwl_mm']['std']}` / `{right['hpwl_mm']['min']}` / `{right['hpwl_mm']['max']}`",
        f"- placement_quality mean/std: `{right['placement_quality']['mean']}` / `{right['placement_quality']['std']}`",
        f"- stress_score_v2 mean/std/min/max: `{right['stress_score_v2']['mean']}` / `{right['stress_score_v2']['std']}` / `{right['stress_score_v2']['min']}` / `{right['stress_score_v2']['max']}`",
        f"- HPWL vs stress corr: `{right['correlations']['hpwl_vs_stress_score_v2']}`",
        f"- placement_quality vs stress corr: `{right['correlations']['placement_quality_vs_stress_score_v2']}`",
        "",
        "## Interpretation",
        "",
        summary["interpretation"],
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    args = make_parser().parse_args()
    left_rows = read_csv_rows(args.left_csv)
    right_rows = read_csv_rows(args.right_csv)
    left_summary = read_json(args.left_summary, default={}) if args.left_summary else {}
    right_summary = read_json(args.right_summary, default={}) if args.right_summary else {}

    left = summarize_source(left_rows, left_summary)
    right = summarize_source(right_rows, right_summary)
    delta = {
        "hpwl_mean_delta_frac": relative_delta(right["hpwl_mm"]["mean"], left["hpwl_mm"]["mean"]),
        "placement_quality_mean_delta_frac": relative_delta(
            right["placement_quality"]["mean"],
            left["placement_quality"]["mean"],
        ),
        "stress_score_mean_delta_frac": relative_delta(
            right["stress_score_v2"]["mean"],
            left["stress_score_v2"]["mean"],
        ),
    }

    stress_lower = (delta["stress_score_mean_delta_frac"] or 0.0) < -0.02
    hpwl_lower = (delta["hpwl_mean_delta_frac"] or 0.0) < -0.02
    no_collapse = (
        (left["stress_score_v2"]["span"] or 0.0) > 0.02
        and (right["stress_score_v2"]["span"] or 0.0) > 0.02
    )
    if hpwl_lower and stress_lower and no_collapse:
        interpretation = (
            "The right source improves HPWL and stress_score_v2 at the group level, while stress_score_v2 "
            "does not collapse to a constant. This is stable enough to design a small-weight reward experiment, "
            "but the weak within-source correlations mean the first reward run should be conservative."
        )
    else:
        interpretation = (
            "The trend is not stable enough for reward coupling. Continue probe-only evaluation or expand samples."
        )

    summary = {
        "schema_version": "rl_stress_probe_comparison_v1",
        "created_at": utc_now(),
        "left_label": args.left_label,
        "right_label": args.right_label,
        "sources": {
            args.left_label: left,
            args.right_label: right,
        },
        "right_vs_left_delta": delta,
        "decision": {
            "stable_enough_for_small_weight_reward_experiment": bool(hpwl_lower and stress_lower and no_collapse),
            "direct_reward_integration_recommended": False,
            "hpwl_lower": bool(hpwl_lower),
            "stress_lower": bool(stress_lower),
            "stress_score_not_collapsed": bool(no_collapse),
        },
        "interpretation": interpretation,
        "inputs": {
            "left_csv": str(Path(args.left_csv).resolve()),
            "right_csv": str(Path(args.right_csv).resolve()),
            "left_summary": str(Path(args.left_summary).resolve()) if args.left_summary else "",
            "right_summary": str(Path(args.right_summary).resolve()) if args.right_summary else "",
        },
    }
    write_json(args.out_json, summary)
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text(build_markdown(summary), encoding="utf-8")
    print(f"Wrote probe comparison JSON to: {args.out_json}")
    print(f"Wrote probe comparison Markdown to: {args.out_md}")


if __name__ == "__main__":
    main()
