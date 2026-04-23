"""Freeze the v3j HPWL tie-break primary after mesh20 and mesh15 reference."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from stress_pipeline_common import read_csv_rows, read_json, utc_now, write_csv, write_json


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"
DEFAULT_V3J_TAG = "rl_offpolicy_v3j_constrained_local_000031"
DEFAULT_REF_TAG = "rl_offpolicy_v3j_constrained_local_ref15"
DEFAULT_OUT_TAG = "final_candidate_selection_v3j_tiebreak_000291"
DEFAULT_PRIMARY = "layout_perturb_000291"
DEFAULT_PREVIOUS_PRIMARY = "layout_rlckpt_ppo30k_s44_000031"


SHORTLIST_FIELDS = [
    "final_rank",
    "decision_tier",
    "role",
    "layout_id",
    "reason_tags",
    "hpwl_mm",
    "hpwl_delta_vs_previous_primary",
    "hpwl_delta_frac_vs_previous_primary",
    "mesh20_true_score",
    "mesh20_delta_vs_previous_primary",
    "mesh20_rank_low_to_high_42",
    "mesh20_interface_p95",
    "mesh20_interface_max",
    "mesh15_reference_score",
    "mesh15_rank_low_to_high_12",
    "mesh15_interface_p95",
    "mesh15_interface_max",
    "selection_role",
    "source_type",
    "notes",
]


FOCUS_ORDER = [
    DEFAULT_PRIMARY,
    "layout_perturb_000300",
    "layout_perturb_000443",
    "layout_perturb_000339",
    DEFAULT_PREVIOUS_PRIMARY,
    "layout_perturb_000215",
    "layout_perturb_000075",
    "layout_perturb_000014",
    "layout_perturb_000475",
    "layout_perturb_000202",
    "layout_perturb_000197",
    "layout_perturb_000460",
]


ROLE_BY_ID = {
    DEFAULT_PRIMARY: ("primary_hpwl_tiebreak_mesh15_supported", "current_primary_candidate"),
    "layout_perturb_000300": ("sibling_hpwl_tiebreak_mesh15_supported", "backup_tiebreak_candidate"),
    "layout_perturb_000443": ("sibling_hpwl_tiebreak_mesh15_supported", "backup_tiebreak_candidate"),
    "layout_perturb_000339": ("near_tiebreak_reference_context", "backup_or_context"),
    DEFAULT_PREVIOUS_PRIMARY: ("previous_primary_baseline_anchor", "previous_primary_baseline"),
    "layout_perturb_000215": ("v3i_stress_tie_hpwl_worse_control", "control"),
    "layout_perturb_000075": ("mesh20_composite_beat_not_raw_interface_clean", "control"),
    "layout_perturb_000014": ("low_hpwl_worse_stress_control", "control"),
    "layout_perturb_000475": ("surrogate_objective_rank1_worse_stress_control", "control"),
    "layout_perturb_000202": ("surrogate_balanced_best_worse_mesh20_control", "control"),
    "layout_perturb_000197": ("mesh20_true_high_false_negative_control", "risk_control"),
    "layout_perturb_000460": ("high_recall_filtered_high_risk_control", "risk_control"),
}


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pipeline-root", default=str(PIPELINE_ROOT))
    p.add_argument("--v3j-analysis-tag", default=DEFAULT_V3J_TAG)
    p.add_argument("--reference-analysis-tag", default=DEFAULT_REF_TAG)
    p.add_argument("--out-tag", default=DEFAULT_OUT_TAG)
    p.add_argument("--primary-layout-id", default=DEFAULT_PRIMARY)
    p.add_argument("--previous-primary-layout-id", default=DEFAULT_PREVIOUS_PRIMARY)
    return p


def to_float(value, default: float | None = None) -> float | None:
    try:
        if value in ("", None, "None", "nan"):
            return default
        number = float(value)
        if not math.isfinite(number):
            return default
        return number
    except (TypeError, ValueError):
        return default


def fmt(value, digits: int = 6) -> str:
    number = to_float(value)
    if number is None:
        return ""
    return f"{number:.{digits}f}"


def read_by_layout(path: Path) -> dict[str, dict]:
    return {row.get("layout_id", ""): row for row in read_csv_rows(path) if row.get("layout_id", "")}


def build_shortlist(
    layout_ids: list[str],
    mesh20_rows: dict[str, dict],
    mesh15_ref_rows: dict[str, dict],
    mesh15_score_rows: dict[str, dict],
    previous_primary_id: str,
) -> list[dict]:
    previous = mesh20_rows[previous_primary_id]
    previous_hpwl = to_float(previous.get("hpwl_mm"), 0.0) or 0.0
    previous_mesh20 = to_float(previous.get("true_score"), 0.0) or 0.0
    rows: list[dict] = []
    for index, layout_id in enumerate(layout_ids, start=1):
        mesh20 = mesh20_rows.get(layout_id, {})
        ref = mesh15_ref_rows.get(layout_id, {})
        score15 = mesh15_score_rows.get(layout_id, {})
        hpwl = to_float(mesh20.get("hpwl_mm"))
        mesh20_score = to_float(mesh20.get("true_score"))
        tier, role = ROLE_BY_ID.get(layout_id, ("context", "context"))
        hpwl_delta = None if hpwl is None else hpwl - previous_hpwl
        hpwl_frac = None if hpwl is None or abs(previous_hpwl) <= 1e-12 else hpwl_delta / previous_hpwl
        mesh20_delta = None if mesh20_score is None else mesh20_score - previous_mesh20
        rows.append(
            {
                "final_rank": index,
                "decision_tier": tier,
                "role": role,
                "layout_id": layout_id,
                "reason_tags": ref.get("reason_tags", tier),
                "hpwl_mm": mesh20.get("hpwl_mm", ""),
                "hpwl_delta_vs_previous_primary": "" if hpwl_delta is None else hpwl_delta,
                "hpwl_delta_frac_vs_previous_primary": "" if hpwl_frac is None else hpwl_frac,
                "mesh20_true_score": mesh20.get("true_score", ""),
                "mesh20_delta_vs_previous_primary": "" if mesh20_delta is None else mesh20_delta,
                "mesh20_rank_low_to_high_42": mesh20.get("true_rank_low_to_high", ""),
                "mesh20_interface_p95": mesh20.get("sigma_interface_max_mpa_p95", ""),
                "mesh20_interface_max": mesh20.get("sigma_interface_max_mpa_max", ""),
                "mesh15_reference_score": ref.get("mesh15_region_stress_rank_combo_mean", ""),
                "mesh15_rank_low_to_high_12": ref.get("mesh15_rank_low_to_high_within_reference", ""),
                "mesh15_interface_p95": score15.get("sigma_interface_max_mpa_p95", ""),
                "mesh15_interface_max": score15.get("sigma_interface_max_mpa_max", ""),
                "selection_role": mesh20.get("selection_role", ""),
                "source_type": mesh20.get("source_type", ""),
                "notes": "",
            }
        )
    return rows


def render_markdown(summary: dict, shortlist: list[dict]) -> str:
    primary = summary["frozen_primary"]
    previous = summary["previous_primary_baseline"]
    gate = summary["freeze_gate"]
    v3k = summary["v3k_next_stage"]
    lines = [
        "# V3J Tie-Break Final Candidate Selection",
        "",
        f"Generated at: `{summary['created_at']}`",
        "",
        "## Frozen Decision",
        "",
        f"- Frozen primary: `{primary['layout_id']}`",
        f"- Decision type: `{primary['decision_type']}`",
        f"- Previous primary / baseline anchor: `{previous['layout_id']}`",
        f"- HPWL: `{fmt(primary['hpwl_mm'], 6)}` vs previous `{fmt(previous['hpwl_mm'], 6)}`",
        f"- HPWL delta: `{fmt(primary['hpwl_delta_vs_previous_primary'], 6)}` "
        f"({fmt(100.0 * primary['hpwl_delta_frac_vs_previous_primary'], 3)}%)",
        f"- Mesh20 stress claim: `{primary['mesh20_stress_claim']}`",
        f"- Mesh15 reference claim: `{primary['mesh15_reference_claim']}`",
        "",
        "## Freeze Gate",
        "",
        f"- Mesh20 jobs: `{gate['mesh20_jobs_succeeded']}/{gate['mesh20_jobs_expected']}` succeeded, failures `{gate['mesh20_failures']}`.",
        f"- Mesh15 jobs: `{gate['mesh15_jobs_succeeded']}/{gate['mesh15_jobs_expected']}` succeeded, failures `{gate['mesh15_failures']}`.",
        f"- Gate passed: `{gate['passed']}`.",
        "",
        "## Guardrails",
        "",
        "- Do not claim v3j found a strictly lower-interface-stress layout.",
        "- The supported claim is a mesh20 stress tie with mesh15-supported HPWL tie-break.",
        "- Keep `region_score_v3` comparisons within the same candidate pool; use raw stress metrics and mesh15 reference for engineering claims.",
        "- Keep `layout_rlckpt_ppo30k_s44_000031` as the previous strict-stress baseline anchor.",
        "",
        "## Shortlist",
        "",
        "| rank | tier | role | layout_id | HPWL | mesh20 score | mesh15 rank | mesh15 score | notes |",
        "|---:|---|---|---|---:|---:|---:|---:|---|",
    ]
    for row in shortlist:
        lines.append(
            "| "
            f"{row['final_rank']} | {row['decision_tier']} | {row['role']} | `{row['layout_id']}` | "
            f"{fmt(row['hpwl_mm'], 3)} | {fmt(row['mesh20_true_score'])} | "
            f"{row['mesh15_rank_low_to_high_12']} | {fmt(row['mesh15_reference_score'])} | "
            f"{row['reason_tags']} |"
        )
    lines.extend(
        [
            "",
            "## V3K Next Stage",
            "",
            f"- Stage name: `{v3k['stage_name']}`",
            f"- Objective: {v3k['objective']}",
            f"- Baseline to beat: `{v3k['baseline_to_beat']}`",
            f"- Previous strict-stress anchor: `{v3k['previous_strict_stress_anchor']}`",
            f"- Mesh20 trigger: {v3k['mesh20_trigger']}",
            f"- Mesh15 trigger: {v3k['mesh15_trigger']}",
            "",
            "Recommended v3k stance:",
            "",
            "- Generate candidates with longer PPO and off-policy ranking, but do not promote surrogate rank alone.",
            "- Export multi-bucket Abaqus sanity candidates: low stress, high-recall conservative, novelty/new-basin, HPWL controls, and baseline anchors.",
            "- Treat HPWL improvement alone as insufficient in v3k; v3k is about a genuinely lower stress basin.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = make_parser().parse_args()
    root = Path(args.pipeline_root).resolve()
    v3j_dir = root / "analysis" / args.v3j_analysis_tag
    ref_dir = root / "analysis" / args.reference_analysis_tag
    mesh20_agg = root / "aggregated" / "v3j_constrained_local_mesh20"
    mesh15_agg = root / "aggregated" / "v3j_constrained_local_ref15"
    out_dir = root / "analysis" / args.out_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh20_rows = read_by_layout(v3j_dir / "abaqus_sanity_vs_surrogate.csv")
    mesh15_ref_rows = read_by_layout(ref_dir / "reference_layout_score_comparison.csv")
    mesh15_score_rows = read_by_layout(mesh15_agg / "scores" / "layout_region_score_v3.csv")
    mesh20_manifest = read_json(mesh20_agg / "dataset_build_manifest.json", default={}) or {}
    mesh15_manifest = read_json(mesh15_agg / "dataset_build_manifest.json", default={}) or {}
    if args.primary_layout_id not in mesh20_rows or args.primary_layout_id not in mesh15_ref_rows:
        raise KeyError(f"Primary is missing from v3j mesh20/mesh15 rows: {args.primary_layout_id}")
    if args.previous_primary_layout_id not in mesh20_rows or args.previous_primary_layout_id not in mesh15_ref_rows:
        raise KeyError(f"Previous primary is missing from v3j mesh20/mesh15 rows: {args.previous_primary_layout_id}")

    layout_ids = [layout_id for layout_id in FOCUS_ORDER if layout_id in mesh20_rows and layout_id in mesh15_ref_rows]
    if args.primary_layout_id not in layout_ids:
        layout_ids.insert(0, args.primary_layout_id)
    shortlist = build_shortlist(layout_ids, mesh20_rows, mesh15_ref_rows, mesh15_score_rows, args.previous_primary_layout_id)
    primary_row = next(row for row in shortlist if row["layout_id"] == args.primary_layout_id)
    previous_row = next(row for row in shortlist if row["layout_id"] == args.previous_primary_layout_id)

    primary_payload = dict(primary_row)
    primary_payload.update(
        {
            "decision_type": "mesh20_stress_tie_mesh15_supported_hpwl_tiebreak",
            "mesh20_stress_claim": "ties previous primary on mesh20 score and raw interface p95/max",
            "mesh15_reference_claim": "tie-break family ranks above previous primary in focused mesh15 reference subset",
        }
    )
    freeze_gate = {
        "mesh20_jobs_expected": 252,
        "mesh20_jobs_succeeded": int((mesh20_manifest.get("status_counts") or {}).get("succeeded", 0)),
        "mesh20_failures": int(mesh20_manifest.get("failures_count", 0) or 0),
        "mesh15_jobs_expected": 72,
        "mesh15_jobs_succeeded": int((mesh15_manifest.get("status_counts") or {}).get("succeeded", 0)),
        "mesh15_failures": int(mesh15_manifest.get("failures_count", 0) or 0),
    }
    freeze_gate["passed"] = (
        freeze_gate["mesh20_jobs_succeeded"] == freeze_gate["mesh20_jobs_expected"]
        and freeze_gate["mesh20_failures"] == 0
        and freeze_gate["mesh15_jobs_succeeded"] == freeze_gate["mesh15_jobs_expected"]
        and freeze_gate["mesh15_failures"] == 0
    )

    summary = {
        "schema_version": "v3j_tiebreak_final_candidate_selection_v1",
        "created_at": utc_now(),
        "frozen_primary": primary_payload,
        "previous_primary_baseline": previous_row,
        "freeze_gate": freeze_gate,
        "guardrails": {
            "do_not_claim_strict_lower_interface_stress": True,
            "region_score_v3_scope": "same-pool rank/percentile composite; do not compare absolute values across batches alone",
            "surrogate_role": "candidate generation and filtering only",
        },
        "v3k_next_stage": {
            "stage_name": "v3k_longer_ppo_true_stress_basin",
            "objective": "Find a genuinely lower-stress basin, not another HPWL tie-break around the current basin.",
            "baseline_to_beat": args.primary_layout_id,
            "previous_strict_stress_anchor": args.previous_primary_layout_id,
            "mesh20_trigger": "strictly lower raw stress or clearly lower same-batch stress composite than the v3j primary, with HPWL not catastrophically worse",
            "mesh15_trigger": "run focused mesh15 reference only after a mesh20 strict stress beat, or a new basin with compelling raw metric improvement",
        },
        "inputs": {
            "v3j_mesh20_summary_csv": str((v3j_dir / "abaqus_sanity_vs_surrogate.csv").resolve()),
            "v3j_mesh15_reference_csv": str((ref_dir / "reference_layout_score_comparison.csv").resolve()),
            "mesh20_manifest": str((mesh20_agg / "dataset_build_manifest.json").resolve()),
            "mesh15_manifest": str((mesh15_agg / "dataset_build_manifest.json").resolve()),
        },
        "outputs": {
            "summary_json": str((out_dir / "final_candidate_selection.json").resolve()),
            "summary_md": str((out_dir / "final_candidate_selection.md").resolve()),
            "shortlist_csv": str((out_dir / "final_candidate_shortlist.csv").resolve()),
        },
    }

    write_csv(out_dir / "final_candidate_shortlist.csv", SHORTLIST_FIELDS, shortlist)
    write_json(out_dir / "final_candidate_selection.json", summary)
    (out_dir / "final_candidate_selection.md").write_text(render_markdown(summary, shortlist), encoding="utf-8")
    print(f"Wrote v3j freeze summary: {out_dir / 'final_candidate_selection.md'}")
    print(f"Wrote v3j freeze shortlist: {out_dir / 'final_candidate_shortlist.csv'}")


if __name__ == "__main__":
    main()
