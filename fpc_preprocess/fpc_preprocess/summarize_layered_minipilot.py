"""
Summarize the layered-shell mini pilot into morning-friendly JSON and Markdown.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from stress_pipeline_common import default_risk_config, read_json, read_jsonl, utc_now, write_json


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_LAYERED_ROOT = SCRIPT_DIR / "stress_pipeline_layered_minipilot_v1"
DEFAULT_BASELINE_AGG = SCRIPT_DIR / "stress_pipeline_ab_pilot_v2_30layouts" / "aggregated_A"


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Summarize the layered-shell mini pilot.")
    p.add_argument(
        "--layered-root",
        default=str(DEFAULT_LAYERED_ROOT),
        help="Root directory for the layered mini pilot.",
    )
    p.add_argument(
        "--baseline-agg-dir",
        default=str(DEFAULT_BASELINE_AGG),
        help="Baseline equivalent-shell aggregated_A directory used for common-case comparison.",
    )
    p.add_argument(
        "--selection-summary",
        default="",
        help="Optional selection summary JSON path. Defaults to inputs/layouts/layered_minipilot_selection_summary.json.",
    )
    p.add_argument(
        "--aggregated-dir-name",
        default="aggregated_layered_minipilot",
        help="Aggregated response directory name under the layered root.",
    )
    p.add_argument(
        "--summary-stem",
        default="layered_minipilot_summary",
        help="Output summary filename stem under analysis/.",
    )
    return p


def read_csv_rows(path: Path) -> list[dict]:
    """Read CSV rows safely."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def safe_float(value, default: float | None = None) -> float | None:
    """Parse float-like values with a fallback."""
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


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


def count_non_null(rows: list[dict], field: str) -> int:
    """Count non-empty field values."""
    return sum(1 for row in rows if row.get(field) not in ("", None))


def tail_mean(values: list[float], tail_quantile: float = 0.95) -> float:
    """Return a CVaR-style upper tail mean."""
    if not values:
        return 0.0
    tail_fraction = max(0.0, min(1.0, 1.0 - tail_quantile))
    tail_count = max(1, int(math.ceil(len(values) * tail_fraction)))
    return sum(sorted(values)[-tail_count:]) / float(tail_count)


def compute_row_stress_risk(row: dict, risk_cfg: dict) -> float:
    """Compute the legacy stress-only scalar risk."""
    metric_weights = risk_cfg.get("metric_weights", {}) or {}
    sigma_ref = max(safe_float(risk_cfg.get("sigma_ref_mpa"), 100.0) or 100.0, 1e-6)
    return (
        (safe_float(metric_weights.get("sigma_vm_max"), 1.0) or 1.0)
        * (safe_float(row.get("sigma_vm_max_mpa"), 0.0) or 0.0)
        / sigma_ref
        + (safe_float(metric_weights.get("sigma_vm_p95"), 1.0) or 1.0)
        * (safe_float(row.get("sigma_vm_p95_mpa"), 0.0) or 0.0)
        / sigma_ref
        + (safe_float(metric_weights.get("high_stress_area_ratio"), 1.0) or 1.0)
        * (safe_float(row.get("high_stress_area_ratio"), 0.0) or 0.0)
    )


def aggregate_layout_scores(rows: list[dict], score_fn) -> dict[str, float]:
    """Aggregate per-load rows into layout-level robust scores."""
    grouped: dict[str, list[float]] = {}
    for row in rows:
        if row.get("solver_status") != "succeeded":
            continue
        grouped.setdefault(row.get("layout_id", ""), []).append(score_fn(row))

    scores: dict[str, float] = {}
    for layout_id, values in grouped.items():
        if not layout_id or not values:
            continue
        scores[layout_id] = (sum(values) / len(values)) + tail_mean(values, 0.95) + max(values)
    return scores


def filter_common_cases(rows: list[dict], selected_layouts: set[str], selected_loads: set[str]) -> list[dict]:
    """Keep only rows in the selected mini-pilot case set."""
    return [
        row
        for row in rows
        if row.get("layout_id") in selected_layouts and row.get("load_id") in selected_loads and row.get("solver_status") == "succeeded"
    ]


def build_metric_block(rows: list[dict], fields: list[str]) -> dict:
    """Summarize a metric list over the provided rows."""
    block = {}
    for field in fields:
        values = [safe_float(row.get(field)) for row in rows]
        numeric_values = [value for value in values if value is not None]
        block[field] = {
            "non_null_count": len(numeric_values),
            "summary": summarize_numeric(numeric_values),
        }
    return block


def build_markdown(summary: dict) -> str:
    """Render a concise markdown report."""
    lines = [
        "# Layered Mini Pilot Summary",
        "",
        f"Generated at: {summary['created_at']}",
        "",
        "## Snapshot",
        "",
        f"- Solver success: `{summary['solver']['succeeded_jobs']}/{summary['solver']['expected_jobs']}`",
        f"- Selected layouts: `{summary['selection']['layout_count']}`",
        f"- Selected loads: `{summary['selection']['load_count']}`",
        f"- Layered stress-score span: `{summary['layered_layout_scores']['stress_only']['span']}`",
        f"- Baseline common stress-score span: `{summary['baseline_common_layout_scores']['stress_only']['span']}`",
        f"- Non-null `sigma_interface_max_mpa`: `{summary['layered_metrics']['sigma_interface_max_mpa']['non_null_count']}`",
        f"- Non-null `sigma_ic_region_max_mpa`: `{summary['layered_metrics']['sigma_ic_region_max_mpa']['non_null_count']}`",
        f"- Non-null `strain_ic_region_max`: `{summary['layered_metrics']['strain_ic_region_max']['non_null_count']}`",
        f"- Non-null `sigma_connector_region_max_mpa`: `{summary['layered_metrics']['sigma_connector_region_max_mpa']['non_null_count']}`",
        "",
        "## Readout",
        "",
        f"- Layered `sigma_vm_max_mpa` span: `{summary['layered_metrics']['sigma_vm_max_mpa']['summary']['span']}`",
        f"- Layered `strain_max_principal_abs` span: `{summary['layered_metrics']['strain_max_principal_abs']['summary']['span']}`",
        f"- Layered `sigma_interface_max_mpa` span: `{summary['layered_metrics']['sigma_interface_max_mpa']['summary']['span']}`",
        f"- Layered `sigma_ic_region_max_mpa` span: `{summary['layered_metrics']['sigma_ic_region_max_mpa']['summary']['span']}`",
        "",
        "## Notes",
        "",
    ]
    for note in summary["notes"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = make_parser().parse_args()
    layered_root = Path(args.layered_root)
    baseline_agg_dir = Path(args.baseline_agg_dir)
    analysis_dir = layered_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    selection_summary_path = (
        Path(args.selection_summary)
        if args.selection_summary
        else layered_root / "inputs" / "layouts" / "layered_minipilot_selection_summary.json"
    )
    selection_summary = read_json(selection_summary_path, default={}) or {}
    selected_layouts = {row.get("layout_id", "") for row in selection_summary.get("layouts", [])}
    selected_loads = {row.get("load_id", "") for row in selection_summary.get("loads", [])}

    layered_agg_dir = layered_root / args.aggregated_dir_name
    layered_manifest = read_json(layered_agg_dir / "dataset_build_manifest.json", default={}) or {}
    layered_rows = read_csv_rows(layered_agg_dir / "responses.csv")
    baseline_rows = read_csv_rows(baseline_agg_dir / "responses.csv")
    baseline_common_rows = filter_common_cases(baseline_rows, selected_layouts, selected_loads)

    metric_fields = [
        "sigma_vm_max_mpa",
        "sigma_vm_p95_mpa",
        "high_stress_area_ratio",
        "sigma_interface_max_mpa",
        "sigma_ic_region_max_mpa",
        "sigma_connector_region_max_mpa",
        "strain_max_principal_abs",
        "strain_max_principal_p95",
        "high_strain_area_ratio",
        "strain_ic_region_max",
        "strain_connector_region_max",
    ]

    risk_cfg = default_risk_config()
    layered_layout_scores = aggregate_layout_scores(layered_rows, lambda row: compute_row_stress_risk(row, risk_cfg))
    baseline_layout_scores = aggregate_layout_scores(
        baseline_common_rows,
        lambda row: compute_row_stress_risk(row, risk_cfg),
    )

    notes = []
    if count_non_null(layered_rows, "sigma_interface_max_mpa") > 0:
        notes.append("Interface-region stress has started to produce real non-null values in the layered-shell route.")
    else:
        notes.append("Interface-region stress is still null; region-set coverage or postprocess matching still needs work.")
    if count_non_null(layered_rows, "strain_ic_region_max") > 0:
        notes.append("IC-region strain extraction is live, which makes the next label-design iteration much easier.")
    if count_non_null(layered_rows, "sigma_connector_region_max_mpa") == 0:
        notes.append("Connector-region metrics are still null because the current exported board has no `type=Connector` components.")
    if summarize_numeric(list(layered_layout_scores.values()))["span"] is not None and summarize_numeric(list(baseline_layout_scores.values()))["span"] is not None:
        layered_span = summarize_numeric(list(layered_layout_scores.values()))["span"]
        baseline_span = summarize_numeric(list(baseline_layout_scores.values()))["span"]
        if layered_span >= baseline_span:
            notes.append("On this selected case subset, layered-shell did not reduce the legacy stress-score span versus the equivalent-shell baseline.")
        else:
            notes.append("On this selected case subset, layered-shell legacy stress-score span is narrower than the equivalent-shell baseline, so strain/interface labels matter even more.")

    summary = {
        "schema_version": "layered_minipilot_summary_v1",
        "created_at": utc_now(),
        "layered_root": str(layered_root.resolve()),
        "baseline_agg_dir": str(baseline_agg_dir.resolve()),
        "selection_summary_path": str(selection_summary_path.resolve()),
        "layered_aggregated_dir": str(layered_agg_dir.resolve()),
        "selection": {
            "layout_count": len(selected_layouts),
            "load_count": len(selected_loads),
            "expected_jobs": selection_summary.get("expected_job_count"),
        },
        "solver": {
            "expected_jobs": selection_summary.get("expected_job_count"),
            "succeeded_jobs": (layered_manifest.get("status_counts", {}) or {}).get("succeeded", 0),
            "failed_jobs": layered_manifest.get("failures_count", 0),
        },
        "layered_metrics": build_metric_block(layered_rows, metric_fields),
        "baseline_common_metrics": build_metric_block(
            baseline_common_rows,
            ["sigma_vm_max_mpa", "sigma_vm_p95_mpa", "high_stress_area_ratio"],
        ),
        "layered_layout_scores": {
            "stress_only": summarize_numeric(list(layered_layout_scores.values())),
        },
        "baseline_common_layout_scores": {
            "stress_only": summarize_numeric(list(baseline_layout_scores.values())),
        },
        "notes": notes,
    }

    json_path = analysis_dir / f"{args.summary_stem}.json"
    md_path = analysis_dir / f"{args.summary_stem}.md"
    write_json(json_path, summary)
    md_path.write_text(build_markdown(summary), encoding="utf-8")
    print(f"Wrote layered mini pilot summary JSON to: {json_path}")
    print(f"Wrote layered mini pilot summary Markdown to: {md_path}")


if __name__ == "__main__":
    main()
