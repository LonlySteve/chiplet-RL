"""Finalize v3h-b candidate selection after Abaqus mesh20/mesh15 sanity.

This script is intentionally post-hoc: the surrogate/off-policy loop proposes
candidates, while Abaqus mesh20 and mesh15 reference results decide final claims.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from stress_pipeline_common import read_csv_rows, read_json, utc_now, write_csv, write_json


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"
DEFAULT_OFFPOLICY_TAG = "rl_offpolicy_v3hb_ppo30k_treat_search"
DEFAULT_REFERENCE_TAG = "rl_offpolicy_v3hb_ppo30k_ref15"


SHORTLIST_FIELDS = [
    "final_rank",
    "decision_tier",
    "layout_id",
    "role",
    "source_type",
    "selection_role",
    "hpwl_mm",
    "high_recall_filtered",
    "balanced_score",
    "high_recall_score",
    "objective_cost",
    "mesh20_true_score",
    "mesh20_rank_low_to_high_36",
    "mesh20_reference_rank_low_to_high_18",
    "mesh15_score",
    "mesh15_rank_low_to_high_18",
    "rank_delta_mesh15_minus_mesh20_reference",
    "abaqus_pareto_mesh20_hpwl",
    "reason_tags",
    "notes",
]


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Finalize v3h-b Abaqus-backed candidate selection.")
    p.add_argument("--pipeline-root", default=str(PIPELINE_ROOT))
    p.add_argument("--offpolicy-analysis-tag", default=DEFAULT_OFFPOLICY_TAG)
    p.add_argument("--reference-analysis-tag", default=DEFAULT_REFERENCE_TAG)
    p.add_argument("--out-tag", default="final_candidate_selection_v3hb_ppo30k")
    p.add_argument("--current-primary-layout", default="layout_rlckpt_ppo30k_s44_000031")
    p.add_argument("--mesh15-confirm-rank-max", type=int, default=5)
    p.add_argument("--reference-spearman-min", type=float, default=0.85)
    p.add_argument("--reference-pairwise-min", type=float, default=0.85)
    return p


def to_float(value, default: float | None = None) -> float | None:
    try:
        if value in ("", None):
            return default
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return default
        return number
    except (TypeError, ValueError):
        return default


def to_int(value, default: int | None = None) -> int | None:
    number = to_float(value)
    if number is None:
        return default
    return int(number)


def to_bool(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def read_by_layout(path: Path) -> dict[str, dict]:
    rows = {}
    for row in read_csv_rows(path):
        layout_id = row.get("layout_id", "")
        if layout_id:
            rows[layout_id] = dict(row)
    return rows


def pareto_minimize(rows: list[dict], score_field: str, hpwl_field: str) -> set[str]:
    candidates = []
    for row in rows:
        score = to_float(row.get(score_field))
        hpwl = to_float(row.get(hpwl_field))
        if score is None or hpwl is None:
            continue
        candidates.append((row.get("layout_id", ""), score, hpwl))

    pareto: set[str] = set()
    for layout_id, score, hpwl in candidates:
        dominated = False
        for other_id, other_score, other_hpwl in candidates:
            if other_id == layout_id:
                continue
            no_worse = other_score <= score and other_hpwl <= hpwl
            strictly_better = other_score < score or other_hpwl < hpwl
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            pareto.add(layout_id)
    return pareto


def metric(summary: dict, *keys, default=None):
    current = summary
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key)
    return default if current is None else current


def fmt_float(value, digits: int = 6) -> str:
    number = to_float(value)
    if number is None:
        return ""
    return f"{number:.{digits}f}"


def decision_tier(mesh20: dict, ref: dict | None, pareto_ids: set[str], mesh15_confirm_rank_max: int) -> tuple[str, str]:
    layout_id = mesh20.get("layout_id", "")
    filtered = to_bool(mesh20.get("high_recall_filtered"))
    if filtered:
        return "reject_high_recall_filter", "Conservative high-risk filter flagged this layout."

    mesh20_rank = to_int(mesh20.get("true_rank_low_to_high"))
    if ref:
        mesh15_rank = to_int(ref.get("mesh15_rank_low_to_high_within_reference"))
        mesh20_ref_rank = to_int(ref.get("mesh20_rank_low_to_high_within_reference"))
        if mesh15_rank == 1 and mesh20_ref_rank == 1:
            return "primary_mesh15_confirmed", "Best in both mesh20 full sanity and mesh15 reference subset."
        if mesh15_rank is not None and mesh15_rank <= mesh15_confirm_rank_max:
            return "mesh15_confirmed_shortlist", f"Within mesh15 reference top{mesh15_confirm_rank_max}."
        return "mesh15_checked_not_top", "Mesh15 checked, but not in the reference low-risk top tier."

    if mesh20_rank is not None and mesh20_rank <= 5:
        return "mesh20_provisional_shortlist", "Mesh20 top5 candidate without mesh15 reference yet."
    if layout_id in pareto_ids:
        return "mesh20_pareto_watchlist", "Mesh20/HPWL Pareto candidate without mesh15 reference yet."
    return "surrogate_generated_no_final_claim", "Generated by surrogate/off-policy; no final claim without Abaqus rank support."


def build_shortlist(mesh20_rows: dict[str, dict], reference_rows: dict[str, dict], mesh15_confirm_rank_max: int) -> list[dict]:
    pareto_ids = pareto_minimize(list(mesh20_rows.values()), "true_score", "hpwl_mm")
    output_rows = []
    for layout_id, mesh20 in mesh20_rows.items():
        ref = reference_rows.get(layout_id)
        tier, notes = decision_tier(mesh20, ref, pareto_ids, mesh15_confirm_rank_max)
        mesh15_rank = to_int(ref.get("mesh15_rank_low_to_high_within_reference")) if ref else None
        mesh20_rank = to_int(mesh20.get("true_rank_low_to_high"))
        output_rows.append(
            {
                "final_rank": "",
                "decision_tier": tier,
                "layout_id": layout_id,
                "role": "",
                "source_type": mesh20.get("source_type", ""),
                "selection_role": mesh20.get("selection_role", ""),
                "hpwl_mm": mesh20.get("hpwl_mm", ""),
                "high_recall_filtered": mesh20.get("high_recall_filtered", ""),
                "balanced_score": mesh20.get("balanced_score", ""),
                "high_recall_score": mesh20.get("high_recall_score", ""),
                "objective_cost": mesh20.get("objective_cost", ""),
                "mesh20_true_score": mesh20.get("true_score", ""),
                "mesh20_rank_low_to_high_36": mesh20.get("true_rank_low_to_high", ""),
                "mesh20_reference_rank_low_to_high_18": "" if not ref else ref.get("mesh20_rank_low_to_high_within_reference", ""),
                "mesh15_score": "" if not ref else ref.get("mesh15_region_stress_rank_combo_mean", ""),
                "mesh15_rank_low_to_high_18": "" if not ref else ref.get("mesh15_rank_low_to_high_within_reference", ""),
                "rank_delta_mesh15_minus_mesh20_reference": "" if not ref else ref.get("rank_delta_mesh15_minus_mesh20", ""),
                "abaqus_pareto_mesh20_hpwl": layout_id in pareto_ids,
                "reason_tags": "" if not ref else ref.get("reason_tags", ""),
                "notes": notes,
                "_sort_mesh15_rank": mesh15_rank if mesh15_rank is not None else 10_000,
                "_sort_mesh20_rank": mesh20_rank if mesh20_rank is not None else 10_000,
                "_sort_filtered": 1 if to_bool(mesh20.get("high_recall_filtered")) else 0,
            }
        )

    tier_order = {
        "primary_mesh15_confirmed": 0,
        "mesh15_confirmed_shortlist": 1,
        "mesh20_provisional_shortlist": 2,
        "mesh20_pareto_watchlist": 3,
        "mesh15_checked_not_top": 4,
        "surrogate_generated_no_final_claim": 5,
        "reject_high_recall_filter": 6,
    }
    output_rows.sort(
        key=lambda row: (
            tier_order.get(row["decision_tier"], 99),
            row["_sort_filtered"],
            row["_sort_mesh15_rank"],
            row["_sort_mesh20_rank"],
            row["layout_id"],
        )
    )
    for idx, row in enumerate(output_rows, start=1):
        row["final_rank"] = idx
        row.pop("_sort_mesh15_rank", None)
        row.pop("_sort_mesh20_rank", None)
        row.pop("_sort_filtered", None)
        if idx == 1:
            row["role"] = "current_primary_candidate"
        elif row["decision_tier"] in {"mesh15_confirmed_shortlist", "mesh20_provisional_shortlist", "mesh20_pareto_watchlist"}:
            row["role"] = "backup_or_local_search_seed"
        elif row["decision_tier"] == "reject_high_recall_filter":
            row["role"] = "risk_filter_control"
        else:
            row["role"] = "context_only"
    return output_rows


def render_markdown(summary: dict, shortlist: list[dict]) -> str:
    primary = summary["current_primary_candidate"]
    ref = summary["reference_quality"]
    lines = [
        "# V3H-B Final Candidate Selection",
        "",
        f"Generated at: `{summary['created_at']}`",
        "",
        "## Current Decision",
        "",
        f"- Primary candidate: `{primary['layout_id']}`",
        f"- Decision tier: `{primary['decision_tier']}`",
        f"- Source: `{primary['source_type']}`",
        f"- Mesh20 rank/score: `{primary['mesh20_rank_low_to_high_36']}` / `{primary['mesh20_true_score']}`",
        f"- Mesh15 reference rank/score: `{primary['mesh15_rank_low_to_high_18']}` / `{primary['mesh15_score']}`",
        f"- HPWL: `{primary['hpwl_mm']}`",
        "",
        "## Final Selection Rules",
        "",
        "1. Use surrogate/off-policy only to generate and filter candidates; do not make final best-layout claims from surrogate rank alone.",
        "2. Reject high-recall-filtered layouts from final low-risk candidates; keep them as high-risk controls.",
        "3. Rank Abaqus-evaluated candidates by mesh20 `region_stress_rank_combo_mean` as the production truth.",
        "4. Promote a final candidate only when mesh15 reference agrees on the critical subset, especially when the candidate is claiming top rank.",
        "5. Keep HPWL as a Pareto constraint, not the primary stress-reliability label.",
        "",
        "## Reference Quality Gate",
        "",
        f"- Mesh20-vs-mesh15 Spearman: `{fmt_float(ref.get('spearman'))}`",
        f"- Pairwise agreement: `{fmt_float(ref.get('pairwise_agreement'))}`",
        f"- Low top5 overlap: `{ref.get('low_top5_overlap')}/5`",
        f"- High top5 overlap: `{ref.get('high_top5_overlap')}/5`",
        f"- Gate passed: `{summary['reference_quality_gate_passed']}`",
        "",
        "## Next Experiment Decision",
        "",
        f"- Recommended next path: `{summary['next_experiment']['recommended_path']}`",
        f"- Rationale: {summary['next_experiment']['rationale']}",
        "",
        "## Shortlist",
        "",
        "| final rank | tier | role | layout_id | mesh20 rank | mesh15 rank | mesh20 score | mesh15 score | hpwl |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in shortlist[:12]:
        lines.append(
            "| "
            f"{row['final_rank']} | "
            f"{row['decision_tier']} | "
            f"{row['role']} | "
            f"`{row['layout_id']}` | "
            f"{row['mesh20_rank_low_to_high_36']} | "
            f"{row['mesh15_rank_low_to_high_18']} | "
            f"{fmt_float(row['mesh20_true_score'])} | "
            f"{fmt_float(row['mesh15_score'])} | "
            f"{fmt_float(row['hpwl_mm'], 3)} |"
        )
    lines.extend(
        [
            "",
            "## Guardrail",
            "",
            f"- Surrogate/off-policy rank1 `{summary['guardrails']['surrogate_rank1_layout_id']}` is not the current final best: "
            f"mesh20 rank `{summary['guardrails']['surrogate_rank1_mesh20_rank']}`, "
            f"mesh15 reference rank `{summary['guardrails']['surrogate_rank1_mesh15_rank']}`.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = make_parser().parse_args()
    root = Path(args.pipeline_root).resolve()
    offpolicy_dir = root / "analysis" / args.offpolicy_analysis_tag
    ref_dir = root / "analysis" / args.reference_analysis_tag
    out_dir = root / "analysis" / args.out_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    mesh20_rows = read_by_layout(offpolicy_dir / "abaqus_sanity_vs_surrogate.csv")
    reference_rows = read_by_layout(ref_dir / "reference_layout_score_comparison.csv")
    reference_summary = read_json(ref_dir / "reference_mesh15_results.json", default={}) or {}
    if not mesh20_rows:
        raise FileNotFoundError(offpolicy_dir / "abaqus_sanity_vs_surrogate.csv")
    if not reference_rows:
        raise FileNotFoundError(ref_dir / "reference_layout_score_comparison.csv")

    shortlist = build_shortlist(mesh20_rows, reference_rows, args.mesh15_confirm_rank_max)
    primary = next((row for row in shortlist if row["layout_id"] == args.current_primary_layout), shortlist[0])
    surrogate_rank1 = min(
        mesh20_rows.values(),
        key=lambda row: (to_float(row.get("objective_cost"), 1e9), row.get("layout_id", "")),
    )
    surrogate_rank1_ref = reference_rows.get(surrogate_rank1.get("layout_id", ""))

    layout_metrics = reference_summary.get("layout_score_comparison", {}) or {}
    pairwise = layout_metrics.get("pairwise", {}) or {}
    spearman = to_float(layout_metrics.get("spearman"))
    pairwise_agreement = to_float(pairwise.get("agreement"))
    low_top5 = to_int(layout_metrics.get("low_top5_overlap"))
    high_top5 = to_int(layout_metrics.get("high_top5_overlap"))
    reference_quality_gate_passed = bool(
        spearman is not None
        and spearman >= args.reference_spearman_min
        and pairwise_agreement is not None
        and pairwise_agreement >= args.reference_pairwise_min
        and low_top5 is not None
        and low_top5 >= 4
        and high_top5 is not None
        and high_top5 >= 4
    )

    next_experiment = {
        "recommended_path": "local_perturb_search_first",
        "rationale": (
            "The Abaqus-backed best is stable across mesh20 and mesh15, while surrogate low-risk top5 ordering remains weak. "
            "A focused local perturbation search around the mesh15-confirmed best and stable backup candidates is more sample-efficient "
            "than immediately extending PPO."
        ),
        "local_search_seeds": [
            row["layout_id"]
            for row in shortlist
            if row["decision_tier"] in {"primary_mesh15_confirmed", "mesh15_confirmed_shortlist"}
        ][:5],
        "longer_ppo_condition": (
            "Run longer PPO after local perturbation plateaus, or if a new reward setting produces candidates that survive "
            "mesh20 and mesh15 checks rather than only improving surrogate objective rank."
        ),
    }

    summary = {
        "schema_version": "v3hb_final_candidate_selection_v1",
        "created_at": utc_now(),
        "current_primary_candidate": primary,
        "reference_quality": {
            "spearman": spearman,
            "pairwise_agreement": pairwise_agreement,
            "low_top5_overlap": low_top5,
            "high_top5_overlap": high_top5,
            "low_top10_overlap": to_int(layout_metrics.get("low_top10_overlap")),
            "high_top10_overlap": to_int(layout_metrics.get("high_top10_overlap")),
        },
        "reference_quality_gate_passed": reference_quality_gate_passed,
        "guardrails": {
            "surrogate_rank1_layout_id": surrogate_rank1.get("layout_id", ""),
            "surrogate_rank1_mesh20_rank": surrogate_rank1.get("true_rank_low_to_high", ""),
            "surrogate_rank1_mesh15_rank": ""
            if not surrogate_rank1_ref
            else surrogate_rank1_ref.get("mesh15_rank_low_to_high_within_reference", ""),
            "surrogate_rank1_note": "Surrogate/off-policy rank alone is not sufficient for final best-layout claims.",
        },
        "next_experiment": next_experiment,
        "inputs": {
            "mesh20_sanity_csv": str((offpolicy_dir / "abaqus_sanity_vs_surrogate.csv").resolve()),
            "mesh15_reference_csv": str((ref_dir / "reference_layout_score_comparison.csv").resolve()),
            "mesh15_reference_summary": str((ref_dir / "reference_mesh15_results.json").resolve()),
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
    print(f"Wrote: {out_dir / 'final_candidate_selection.md'}")
    print(f"Wrote: {out_dir / 'final_candidate_shortlist.csv'}")


if __name__ == "__main__":
    main()
