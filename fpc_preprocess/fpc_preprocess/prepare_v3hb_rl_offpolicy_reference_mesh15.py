"""Prepare a mesh15 reference subset for the v3h-b RL/off-policy sanity set."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from prepare_v3a_expansion import JOB_FIELDS, build_jobs
from stress_pipeline_common import read_csv_rows, read_jsonl, utc_now, write_csv, write_json, write_jsonl


def make_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Prepare v3h-b RL/off-policy mesh15 reference layouts and jobs.")
    p.add_argument("--pipeline-root", default=str(script_dir / "stress_pipeline_v3_reliability"))
    p.add_argument("--analysis-tag", default="rl_offpolicy_v3hb_balanced_recall")
    p.add_argument("--reference-analysis-tag", default="rl_offpolicy_v3hb_reference_mesh15")
    p.add_argument("--output-stem", default="v3hb_rl_offpolicy_reference_mesh15")
    p.add_argument("--layout-count", type=int, default=16)
    p.add_argument("--material-version", default="02_layered")
    p.add_argument("--reference-mesh-version", default="v3_mesh15")
    return p


def to_float(value, default: float = 0.0) -> float:
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def to_bool(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def main() -> None:
    args = make_parser().parse_args()
    pipeline_root = Path(args.pipeline_root).resolve()
    base_analysis = pipeline_root / "analysis" / args.analysis_tag
    reference_analysis = pipeline_root / "analysis" / args.reference_analysis_tag
    reference_analysis.mkdir(parents=True, exist_ok=True)

    candidates_path = base_analysis / "abaqus_sanity_candidates.jsonl"
    sanity_csv = base_analysis / "abaqus_sanity_vs_surrogate.csv"
    loads_path = pipeline_root / "inputs" / "load_cases" / "load_cases_v3_smoke6.csv"

    layout_by_id = {row.get("layout_id", ""): row for row in read_jsonl(candidates_path)}
    rows_by_id = {}
    for row in read_csv_rows(sanity_csv):
        layout_id = row.get("layout_id", "")
        if not layout_id:
            continue
        row = dict(row)
        row["_true_score"] = to_float(row.get("true_score"))
        row["_objective_cost"] = to_float(row.get("objective_cost"))
        row["_balanced_score"] = to_float(row.get("balanced_score"))
        row["_high_recall_score"] = to_float(row.get("high_recall_score"))
        row["_true_rank_low"] = to_float(row.get("true_rank_low_to_high"))
        row["_objective_rank_low"] = to_float(row.get("objective_cost_rank_low_to_high"))
        row["_balanced_rank_high"] = to_float(row.get("balanced_score_rank_high_to_low"))
        row["_high_recall_rank_high"] = to_float(row.get("high_recall_score_rank_high_to_low"))
        row["_filtered"] = to_bool(row.get("high_recall_filtered"))
        rows_by_id[layout_id] = row

    if not rows_by_id:
        raise FileNotFoundError(f"No sanity comparison rows found: {sanity_csv}")

    layout_count = max(1, int(args.layout_count))
    selected: list[str] = []
    reasons: dict[str, list[str]] = {}

    def add(layout_id: str, reason: str) -> None:
        if layout_id not in layout_by_id:
            return
        reasons.setdefault(layout_id, [])
        if reason not in reasons[layout_id]:
            reasons[layout_id].append(reason)
        if layout_id not in selected and len(selected) < layout_count:
            selected.append(layout_id)

    all_rows = list(rows_by_id.values())
    predicted_best = sorted(all_rows, key=lambda row: (row["_objective_cost"], row["layout_id"]))[:4]
    mesh20_best = sorted(all_rows, key=lambda row: (row["_true_score"], row["layout_id"]))[:4]
    filtered_high_risk = sorted(
        [row for row in all_rows if row["_filtered"]],
        key=lambda row: (-row["_high_recall_score"], row["layout_id"]),
    )
    mesh20_high_risk = sorted(all_rows, key=lambda row: (-row["_true_score"], row["layout_id"]))[:6]

    n = len(all_rows)
    disagreement_rows = []
    for row in all_rows:
        true_high_rank = n + 1 - row["_true_rank_low"]
        high_gap = abs(row["_balanced_rank_high"] - true_high_rank)
        low_gap = abs(row["_objective_rank_low"] - row["_true_rank_low"])
        disagreement_rows.append((max(high_gap, low_gap), high_gap, low_gap, row["_true_score"], row["layout_id"]))
    disagreement_rows.sort(reverse=True)

    for row in predicted_best:
        add(row["layout_id"], "predicted_best_objective_top4")
    for row in mesh20_best:
        add(row["layout_id"], "mesh20_best_true_low_top4")
    for row in filtered_high_risk:
        add(row["layout_id"], "high_recall_filtered_control")
    for row in mesh20_high_risk:
        add(row["layout_id"], "mesh20_true_high_top6")
    for _gap, _high_gap, _low_gap, _true_score, layout_id in disagreement_rows:
        if len(selected) >= layout_count:
            break
        add(layout_id, "surrogate_mesh20_rank_disagreement")

    selected = selected[:layout_count]
    selected_layouts = [layout_by_id[layout_id] for layout_id in selected]
    jobs = build_jobs(selected_layouts, read_csv_rows(loads_path), args.material_version, args.reference_mesh_version)

    output_stem = args.output_stem
    layouts_out = pipeline_root / "inputs" / "layouts" / f"layouts_{output_stem}.jsonl"
    jobs_out = pipeline_root / "inputs" / "job_manifest" / f"jobs_{output_stem}.csv"
    selection_json = pipeline_root / "inputs" / "layouts" / f"layout_selection_{output_stem}.json"
    selection_csv = reference_analysis / "reference_selection_mesh15.csv"

    selection_rows = []
    for index, layout_id in enumerate(selected, start=1):
        row = rows_by_id[layout_id]
        true_high_rank = n + 1 - row["_true_rank_low"]
        selection_rows.append(
            {
                "selection_index": index,
                "layout_id": layout_id,
                "reason_tags": ";".join(reasons.get(layout_id, [])),
                "selection_role": row.get("selection_role", ""),
                "source_type": row.get("source_type", ""),
                "hpwl_mm": row.get("hpwl_mm", ""),
                "mesh20_true_score": row.get("true_score", ""),
                "mesh20_true_low_rank": row.get("true_rank_low_to_high", ""),
                "mesh20_true_high_rank": true_high_rank,
                "balanced_score": row.get("balanced_score", ""),
                "balanced_high_rank": row.get("balanced_score_rank_high_to_low", ""),
                "high_recall_score": row.get("high_recall_score", ""),
                "high_recall_high_rank": row.get("high_recall_score_rank_high_to_low", ""),
                "objective_cost": row.get("objective_cost", ""),
                "objective_low_rank": row.get("objective_cost_rank_low_to_high", ""),
                "high_recall_filtered": row.get("high_recall_filtered", ""),
            }
        )

    write_jsonl(layouts_out, selected_layouts)
    write_csv(jobs_out, JOB_FIELDS, jobs)
    write_csv(
        selection_csv,
        [
            "selection_index",
            "layout_id",
            "reason_tags",
            "selection_role",
            "source_type",
            "hpwl_mm",
            "mesh20_true_score",
            "mesh20_true_low_rank",
            "mesh20_true_high_rank",
            "balanced_score",
            "balanced_high_rank",
            "high_recall_score",
            "high_recall_high_rank",
            "objective_cost",
            "objective_low_rank",
            "high_recall_filtered",
        ],
        selection_rows,
    )

    reason_counts = Counter(tag for row in selection_rows for tag in row["reason_tags"].split(";") if tag)
    manifest = {
        "schema_version": "layout_selection_v3hb_rl_offpolicy_reference_mesh15_v1",
        "created_at": utc_now(),
        "layout_count": len(selected_layouts),
        "job_count": len(jobs),
        "mesh_version": args.reference_mesh_version,
        "material_version": args.material_version,
        "analysis_tag": args.analysis_tag,
        "reference_analysis_tag": args.reference_analysis_tag,
        "output_stem": output_stem,
        "source_candidates": str(candidates_path),
        "source_sanity_csv": str(sanity_csv),
        "output_layouts": str(layouts_out),
        "job_manifest": str(jobs_out),
        "selection_csv": str(selection_csv),
        "selection_reason_counts": dict(reason_counts),
        "selection": selection_rows,
    }
    write_json(selection_json, manifest)

    lines = [
        "# V3H-B RL Off-Policy Mesh15 Reference Selection",
        "",
        f"Layouts: `{len(selected_layouts)}`",
        f"Jobs: `{len(jobs)}`",
        f"Mesh: `{args.reference_mesh_version}`",
        "",
        "## Reason Counts",
        "",
        "| reason | count |",
        "|---|---:|",
    ]
    for reason, count in sorted(reason_counts.items()):
        lines.append(f"| {reason} | {count} |")
    lines.extend(["", "## Selection", "", "| index | layout_id | reasons |", "|---:|---|---|"])
    for row in selection_rows:
        lines.append(f"| {row['selection_index']} | `{row['layout_id']}` | {row['reason_tags']} |")
    (reference_analysis / "reference_selection_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote mesh15 reference layouts: {layouts_out} ({len(selected_layouts)} rows)")
    print(f"Wrote mesh15 reference jobs: {jobs_out} ({len(jobs)} rows)")
    print(f"Wrote mesh15 reference selection: {selection_json}")


if __name__ == "__main__":
    main()
