"""Prepare a small mesh15 reference subset for v3j constrained-local results."""

from __future__ import annotations

import argparse
from pathlib import Path

from prepare_v3a_expansion import JOB_FIELDS, build_jobs
from stress_pipeline_common import read_csv_rows, read_jsonl, utc_now, write_csv, write_json, write_jsonl


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"
DEFAULT_ANALYSIS_TAG = "rl_offpolicy_v3j_constrained_local_000031"
DEFAULT_REFERENCE_TAG = "rl_offpolicy_v3j_constrained_local_ref15"
DEFAULT_OUTPUT_STEM = "v3j_constrained_local_ref15"
DEFAULT_LAYOUT_IDS = ",".join(
    [
        "layout_rlckpt_ppo30k_s44_000031",
        "layout_perturb_000075",
        "layout_perturb_000291",
        "layout_perturb_000300",
        "layout_perturb_000443",
        "layout_perturb_000339",
        "layout_perturb_000215",
        "layout_perturb_000014",
        "layout_perturb_000475",
        "layout_perturb_000202",
        "layout_perturb_000197",
        "layout_perturb_000460",
    ]
)


SELECTION_FIELDS = [
    "selection_index",
    "layout_id",
    "reason_tags",
    "selection_role",
    "source_type",
    "hpwl_mm",
    "mesh20_true_score",
    "mesh20_delta_vs_primary",
    "sigma_interface_max_mpa_p95",
    "sigma_interface_max_mpa_max",
    "balanced_score",
    "high_recall_score",
    "objective_cost",
    "high_recall_filtered",
]


REASON_BY_ID = {
    "layout_rlckpt_ppo30k_s44_000031": "baseline_primary",
    "layout_perturb_000075": "mesh20_composite_beat_check_raw_interface_not_clean",
    "layout_perturb_000291": "hpwl_tiebreak_stress_tie_best_hpwl",
    "layout_perturb_000300": "hpwl_tiebreak_stress_tie",
    "layout_perturb_000443": "hpwl_tiebreak_stress_tie",
    "layout_perturb_000339": "near_hpwl_tiebreak_stress_tie",
    "layout_perturb_000215": "v3i_stress_tie_hpwl_worse_control",
    "layout_perturb_000014": "v3i_low_hpwl_worse_stress_control",
    "layout_perturb_000475": "surrogate_objective_rank1_worse_mesh20_control",
    "layout_perturb_000202": "surrogate_balanced_best_worse_mesh20_control",
    "layout_perturb_000197": "mesh20_true_high_false_negative_control",
    "layout_perturb_000460": "high_recall_filtered_high_risk_control",
}


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pipeline-root", default=str(PIPELINE_ROOT))
    p.add_argument("--analysis-tag", default=DEFAULT_ANALYSIS_TAG)
    p.add_argument("--reference-analysis-tag", default=DEFAULT_REFERENCE_TAG)
    p.add_argument("--output-stem", default=DEFAULT_OUTPUT_STEM)
    p.add_argument("--layout-ids", default=DEFAULT_LAYOUT_IDS)
    p.add_argument("--material-version", default="02_layered")
    p.add_argument("--reference-mesh-version", default="v3_mesh15")
    return p


def parse_csv_list(value: str) -> list[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def main() -> None:
    args = make_parser().parse_args()
    root = Path(args.pipeline_root).resolve()
    analysis_dir = root / "analysis" / args.analysis_tag
    reference_dir = root / "analysis" / args.reference_analysis_tag
    reference_dir.mkdir(parents=True, exist_ok=True)

    candidates_path = analysis_dir / "abaqus_sanity_candidates.jsonl"
    comparison_path = analysis_dir / "abaqus_sanity_vs_surrogate.csv"
    loads_path = root / "inputs" / "load_cases" / "load_cases_v3_smoke6.csv"

    layouts_by_id = {row.get("layout_id", ""): row for row in read_jsonl(candidates_path)}
    rows_by_id = {row.get("layout_id", ""): row for row in read_csv_rows(comparison_path)}
    requested = parse_csv_list(args.layout_ids)
    missing_layouts = [layout_id for layout_id in requested if layout_id not in layouts_by_id]
    missing_rows = [layout_id for layout_id in requested if layout_id not in rows_by_id]
    if missing_layouts:
        raise KeyError(f"Missing candidate layouts: {missing_layouts}")
    if missing_rows:
        raise KeyError(f"Missing comparison rows: {missing_rows}")

    selected_layouts = [layouts_by_id[layout_id] for layout_id in requested]
    loads = read_csv_rows(loads_path)
    jobs = build_jobs(selected_layouts, loads, args.material_version, args.reference_mesh_version)

    output_stem = args.output_stem
    layouts_out = root / "inputs" / "layouts" / f"layouts_{output_stem}.jsonl"
    jobs_out = root / "inputs" / "job_manifest" / f"jobs_{output_stem}.csv"
    selection_json = root / "inputs" / "layouts" / f"layout_selection_{output_stem}.json"
    selection_csv = reference_dir / "reference_selection_mesh15.csv"

    selection_rows = []
    for index, layout_id in enumerate(requested, start=1):
        row = rows_by_id[layout_id]
        selection_rows.append(
            {
                "selection_index": index,
                "layout_id": layout_id,
                "reason_tags": REASON_BY_ID.get(layout_id, "manual_v3j_reference"),
                "selection_role": row.get("selection_role", ""),
                "source_type": row.get("source_type", ""),
                "hpwl_mm": row.get("hpwl_mm", ""),
                "mesh20_true_score": row.get("true_score", ""),
                "mesh20_delta_vs_primary": row.get("delta_true_vs_baseline", ""),
                "sigma_interface_max_mpa_p95": row.get("sigma_interface_max_mpa_p95", ""),
                "sigma_interface_max_mpa_max": row.get("sigma_interface_max_mpa_max", ""),
                "balanced_score": row.get("balanced_score", ""),
                "high_recall_score": row.get("high_recall_score", ""),
                "objective_cost": row.get("objective_cost", ""),
                "high_recall_filtered": row.get("high_recall_filtered", ""),
            }
        )

    write_jsonl(layouts_out, selected_layouts)
    write_csv(jobs_out, JOB_FIELDS, jobs)
    write_csv(selection_csv, SELECTION_FIELDS, selection_rows)

    manifest = {
        "schema_version": "v3j_reference_mesh15_selection_v1",
        "created_at": utc_now(),
        "layout_count": len(selected_layouts),
        "job_count": len(jobs),
        "mesh_version": args.reference_mesh_version,
        "material_version": args.material_version,
        "analysis_tag": args.analysis_tag,
        "reference_analysis_tag": args.reference_analysis_tag,
        "output_stem": output_stem,
        "source_candidates": str(candidates_path),
        "source_comparison_csv": str(comparison_path),
        "output_layouts": str(layouts_out),
        "job_manifest": str(jobs_out),
        "selection_csv": str(selection_csv),
        "selection": selection_rows,
    }
    write_json(selection_json, manifest)

    lines = [
        "# V3J Mesh15 Reference Selection",
        "",
        f"Generated at: `{manifest['created_at']}`",
        f"Layouts: `{len(selected_layouts)}`",
        f"Jobs: `{len(jobs)}`",
        f"Mesh: `{args.reference_mesh_version}`",
        "",
        "| index | layout_id | reason | mesh20 delta | hpwl |",
        "|---:|---|---|---:|---:|",
    ]
    for row in selection_rows:
        lines.append(
            f"| {row['selection_index']} | `{row['layout_id']}` | {row['reason_tags']} | "
            f"{row['mesh20_delta_vs_primary']} | {row['hpwl_mm']} |"
        )
    (reference_dir / "reference_selection_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote v3j mesh15 reference layouts: {layouts_out} ({len(selected_layouts)} rows)")
    print(f"Wrote v3j mesh15 reference jobs: {jobs_out} ({len(jobs)} rows)")
    print(f"Wrote v3j mesh15 reference selection: {selection_json}")


if __name__ == "__main__":
    main()
