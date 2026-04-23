"""
Summarize a risk-label-v2 layered-shell pilot without comparing by reused layout IDs.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from stress_pipeline_common import read_json, utc_now, write_json


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Summarize a risk-label-v2 pilot.")
    p.add_argument("--pilot-root", required=True, help="Pilot root directory.")
    p.add_argument("--selection-summary", required=True, help="Selection summary JSON path.")
    p.add_argument("--responses", required=True, help="Aggregated responses.csv path.")
    p.add_argument("--risk-labels-dir", required=True, help="Directory containing risk_labels_v2.csv and layout_scores_v2.csv.")
    p.add_argument("--summary-stem", default="risk_label_v2_pilot_summary", help="Output summary stem under analysis/.")
    return p


def read_csv_rows(path: Path) -> list[dict]:
    """Read CSV rows safely."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def safe_float(value, default=None):
    """Parse float-like values."""
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def summarize_numeric(values: list[float]) -> dict:
    """Return compact numeric summary."""
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "span": None}
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
        "span": max(values) - min(values),
    }


def metric_summary(rows: list[dict], fields: list[str]) -> dict:
    """Summarize selected numeric response fields."""
    output = {}
    for field in fields:
        values = [safe_float(row.get(field)) for row in rows]
        numeric = [value for value in values if value is not None]
        output[field] = {
            "non_null_count": len(numeric),
            "summary": summarize_numeric(numeric),
        }
    return output


def group_layout_scores(layout_scores: list[dict], layout_source: dict[str, str]) -> dict:
    """Summarize layout-level scores by source type."""
    groups: dict[str, list[float]] = {}
    for row in layout_scores:
        layout_id = row.get("layout_id", "")
        source_type = layout_source.get(layout_id, "unknown")
        score = safe_float(row.get("score_total_v2"))
        if score is not None:
            groups.setdefault(source_type, []).append(score)
    return {group: summarize_numeric(values) for group, values in sorted(groups.items())}


def build_markdown(summary: dict) -> str:
    """Render a readable Markdown summary."""
    lines = [
        "# Risk Label V2 Pilot Summary",
        "",
        f"Generated at: {summary['created_at']}",
        "",
        "## Snapshot",
        "",
        f"- Solver success: `{summary['solver']['succeeded_jobs']}/{summary['solver']['expected_jobs']}`",
        f"- Layouts: `{summary['selection']['layout_count']}`",
        f"- Loads: `{summary['selection']['load_count']}`",
        f"- Response rows: `{summary['response_count']}`",
        f"- Layout score span v2: `{summary['layout_score_v2']['summary']['span']}`",
        f"- Missing metric count total: `{summary['missing_metrics']['total_missing_metric_count']}`",
        "",
        "## Key Metric Coverage",
        "",
    ]
    for field in [
        "sigma_interface_max_mpa",
        "sigma_ic_region_max_mpa",
        "sigma_connector_region_max_mpa",
        "strain_max_principal_abs",
        "strain_ic_region_max",
        "strain_connector_region_max",
    ]:
        block = summary["response_metrics"][field]
        lines.append(f"- `{field}` non-null: `{block['non_null_count']}`, span: `{block['summary']['span']}`")

    lines += [
        "",
        "## Source Groups",
        "",
    ]
    for source_type, block in summary["layout_score_by_source_type"].items():
        lines.append(f"- `{source_type}` score span: `{block['span']}`, mean: `{block['mean']}`")

    lines += [
        "",
        "## Best Layouts",
        "",
    ]
    for row in summary["top_layouts_low_risk"]:
        lines.append(f"- rank `{row['rank']}` `{row['layout_id']}` score `{row['score_total_v2']}` source `{row['source_type']}`")

    lines += [
        "",
        "## Highest-Risk Layouts",
        "",
    ]
    for row in summary["bottom_layouts_high_risk"]:
        lines.append(f"- rank `{row['rank']}` `{row['layout_id']}` score `{row['score_total_v2']}` source `{row['source_type']}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = make_parser().parse_args()
    pilot_root = Path(args.pilot_root)
    analysis_dir = pilot_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    selection = read_json(args.selection_summary, default={}) or {}
    responses = read_csv_rows(Path(args.responses))
    risk_dir = Path(args.risk_labels_dir)
    per_load_labels = read_csv_rows(risk_dir / "risk_labels_v2.csv")
    layout_scores = read_csv_rows(risk_dir / "layout_scores_v2.csv")
    risk_manifest = read_json(risk_dir / "risk_label_manifest.json", default={}) or {}

    layout_source = {
        row.get("layout_id", ""): row.get("source_type", "unknown")
        for row in selection.get("layouts", [])
    }
    for row in layout_scores:
        row["source_type"] = layout_source.get(row.get("layout_id", ""), "unknown")

    status_counts: dict[str, int] = {}
    for row in responses:
        status_counts[row.get("solver_status", "")] = status_counts.get(row.get("solver_status", ""), 0) + 1

    metric_fields = [
        "sigma_vm_max_mpa",
        "sigma_vm_p95_mpa",
        "sigma_interface_max_mpa",
        "sigma_ic_region_max_mpa",
        "sigma_connector_region_max_mpa",
        "strain_max_principal_abs",
        "strain_max_principal_p95",
        "strain_ic_region_max",
        "strain_connector_region_max",
    ]

    score_values = [safe_float(row.get("score_total_v2")) for row in layout_scores]
    score_values = [value for value in score_values if value is not None]
    sorted_scores = sorted(layout_scores, key=lambda row: safe_float(row.get("score_total_v2"), 0.0) or 0.0)

    total_missing = sum(int(safe_float(row.get("missing_metric_count_total"), 0.0) or 0) for row in layout_scores)
    summary = {
        "schema_version": "risk_label_v2_pilot_summary_v1",
        "created_at": utc_now(),
        "pilot_root": str(pilot_root.resolve()),
        "selection_summary": str(Path(args.selection_summary).resolve()),
        "risk_manifest": risk_manifest,
        "selection": {
            "layout_count": selection.get("layout_count"),
            "load_count": selection.get("load_count"),
            "expected_jobs": selection.get("expected_job_count"),
            "layout_mix": selection.get("layout_mix", {}),
        },
        "solver": {
            "expected_jobs": selection.get("expected_job_count"),
            "succeeded_jobs": status_counts.get("succeeded", 0),
            "status_counts": status_counts,
        },
        "response_count": len(responses),
        "response_metrics": metric_summary(responses, metric_fields),
        "layout_score_v2": {
            "summary": summarize_numeric(score_values),
        },
        "layout_score_by_source_type": group_layout_scores(layout_scores, layout_source),
        "missing_metrics": {
            "total_missing_metric_count": total_missing,
        },
        "top_layouts_low_risk": [
            {
                "rank": row.get("rank", ""),
                "layout_id": row.get("layout_id", ""),
                "source_type": row.get("source_type", "unknown"),
                "score_total_v2": row.get("score_total_v2", ""),
            }
            for row in sorted_scores[:5]
        ],
        "bottom_layouts_high_risk": [
            {
                "rank": row.get("rank", ""),
                "layout_id": row.get("layout_id", ""),
                "source_type": row.get("source_type", "unknown"),
                "score_total_v2": row.get("score_total_v2", ""),
            }
            for row in sorted_scores[-5:][::-1]
        ],
    }

    json_path = analysis_dir / f"{args.summary_stem}.json"
    md_path = analysis_dir / f"{args.summary_stem}.md"
    write_json(json_path, summary)
    md_path.write_text(build_markdown(summary), encoding="utf-8")
    print(f"Wrote risk-label-v2 pilot summary JSON to: {json_path}")
    print(f"Wrote risk-label-v2 pilot summary Markdown to: {md_path}")


if __name__ == "__main__":
    main()
