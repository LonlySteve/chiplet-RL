"""Select v3j constrained-local Abaqus candidates from scored layouts."""

from __future__ import annotations

import argparse
import math
import shutil
from collections import Counter
from pathlib import Path

from stress_pipeline_common import read_csv_rows, read_jsonl, utc_now, write_csv, write_json, write_jsonl


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"
DEFAULT_ANALYSIS_TAG = "rl_offpolicy_v3j_constrained_local_000031"
DEFAULT_PRIMARY = "layout_rlckpt_ppo30k_s44_000031"
DEFAULT_TIE = "layout_perturb_000215"
DEFAULT_LOW_HPWL = "layout_perturb_000014"


SCORE_FIELDS = [
    "layout_id",
    "original_layout_id",
    "source_type",
    "source_run",
    "seed",
    "policy_mode",
    "hpwl_mm",
    "placement_quality",
    "score_total_mean",
    "score_total_std",
    "score_total_min",
    "score_total_max",
    "balanced_score",
    "high_recall_score",
    "hpwl_norm",
    "balanced_score_norm",
    "high_recall_score_norm",
    "objective_cost",
    "main_reward",
    "high_recall_filter_threshold",
    "high_recall_filtered",
    "pareto_feasible",
    "rank_objective_all",
    "rank_objective_feasible",
    "rank_balanced_low_to_high",
    "rank_high_recall_high_to_low",
    "n_models",
    "n_loads_evaluated",
]


SELECTION_FIELDS = SCORE_FIELDS + [
    "selection_role",
    "v3j_selection_order",
    "v3j_selection_bucket",
    "v3j_selection_reason",
    "v3j_baseline_hpwl_mm",
    "v3j_max_hpwl_mm",
    "v3j_hpwl_tiebreak_threshold_mm",
]


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pipeline-root", default=str(PIPELINE_ROOT))
    p.add_argument("--analysis-tag", default=DEFAULT_ANALYSIS_TAG)
    p.add_argument("--baseline-layout-id", default=DEFAULT_PRIMARY)
    p.add_argument("--stress-tie-layout-id", default=DEFAULT_TIE)
    p.add_argument("--low-hpwl-control-layout-id", default=DEFAULT_LOW_HPWL)
    p.add_argument("--num-candidates", type=int, default=42)
    p.add_argument("--num-high-risk-controls", type=int, default=6)
    p.add_argument("--max-hpwl-factor", type=float, default=1.02)
    p.add_argument("--hpwl-tiebreak-factor", type=float, default=0.995)
    p.add_argument("--high-recall-slack", type=float, default=0.020)
    p.add_argument("--primary-neighborhood-budget", type=int, default=8)
    p.add_argument("--hpwl-tiebreak-budget", type=int, default=8)
    p.add_argument("--stress-probe-budget", type=int, default=12)
    p.add_argument("--conservative-probe-budget", type=int, default=8)
    p.add_argument("--tie-neighborhood-budget", type=int, default=4)
    p.add_argument("--low-hpwl-control-budget", type=int, default=4)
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


def to_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def sort_key(*fields: str):
    def key(row: dict) -> tuple:
        values = []
        for field in fields:
            values.append(to_float(row.get(field), math.inf))
        values.append(str(row.get("layout_id", "")))
        return tuple(values)

    return key


def preserve_generic(path: Path) -> None:
    if not path.exists():
        return
    backup = path.with_name(f"generic_{path.name}")
    if not backup.exists():
        shutil.copy2(path, backup)


def main() -> None:
    args = make_parser().parse_args()
    root = Path(args.pipeline_root).resolve()
    analysis_dir = root / "analysis" / args.analysis_tag

    scores_path = analysis_dir / "candidate_scores.csv"
    layouts_path = analysis_dir / "candidate_layouts.jsonl"
    rows = read_csv_rows(scores_path)
    layouts = read_jsonl(layouts_path)
    layouts_by_id = {str(layout.get("layout_id", "")): layout for layout in layouts}
    if not rows:
        raise FileNotFoundError(f"No candidate scores found: {scores_path}")
    if not layouts_by_id:
        raise FileNotFoundError(f"No candidate layouts found: {layouts_path}")

    rows_by_id = {str(row.get("layout_id", "")): row for row in rows}
    baseline = rows_by_id.get(args.baseline_layout_id)
    if baseline is None:
        raise KeyError(f"Baseline layout not found in candidate scores: {args.baseline_layout_id}")
    baseline_hpwl = to_float(baseline.get("hpwl_mm"))
    baseline_high_recall = to_float(baseline.get("high_recall_score"))
    if baseline_hpwl is None or baseline_high_recall is None:
        raise ValueError("Baseline must have hpwl_mm and high_recall_score.")

    max_hpwl = baseline_hpwl * float(args.max_hpwl_factor)
    hpwl_tiebreak_threshold = baseline_hpwl * float(args.hpwl_tiebreak_factor)
    high_recall_limit = baseline_high_recall + float(args.high_recall_slack)
    high_risk_budget = max(0, min(int(args.num_high_risk_controls), int(args.num_candidates)))
    feasible_budget = max(0, int(args.num_candidates) - high_risk_budget)

    selected_ids: set[str] = set()
    selected_rows: list[dict] = []

    def selected_feasible_count() -> int:
        return sum(1 for row in selected_rows if row["selection_role"] != "high_recall_filter_control")

    def add(row: dict | None, role: str, bucket: str, reason: str, force: bool = False) -> None:
        if row is None:
            return
        layout_id = str(row.get("layout_id", ""))
        if not layout_id or layout_id in selected_ids:
            return
        if role != "high_recall_filter_control" and not force and selected_feasible_count() >= feasible_budget:
            return
        if role == "high_recall_filter_control" and len(selected_rows) >= int(args.num_candidates):
            return
        out = {field: row.get(field, "") for field in SCORE_FIELDS}
        out["selection_role"] = role
        out["v3j_selection_order"] = len(selected_rows) + 1
        out["v3j_selection_bucket"] = bucket
        out["v3j_selection_reason"] = reason
        out["v3j_baseline_hpwl_mm"] = baseline_hpwl
        out["v3j_max_hpwl_mm"] = max_hpwl
        out["v3j_hpwl_tiebreak_threshold_mm"] = hpwl_tiebreak_threshold
        selected_ids.add(layout_id)
        selected_rows.append(out)

    def is_not_filtered(row: dict) -> bool:
        return not to_bool(row.get("high_recall_filtered"))

    def within_hpwl(row: dict) -> bool:
        hpwl = to_float(row.get("hpwl_mm"))
        return hpwl is not None and hpwl <= max_hpwl

    def feasible(row: dict) -> bool:
        return is_not_filtered(row) and within_hpwl(row)

    def original_is(row: dict, layout_id: str) -> bool:
        return str(row.get("original_layout_id", "")) == layout_id

    anchors = [
        (
            args.baseline_layout_id,
            "anchor_primary",
            "anchor",
            "current mesh15-confirmed primary; required same-batch baseline",
        ),
        (
            args.stress_tie_layout_id,
            "anchor_stress_tie_hpwl_worse",
            "anchor",
            "v3i mesh20 stress tie with higher HPWL; useful tie control",
        ),
        (
            args.low_hpwl_control_layout_id,
            "anchor_low_hpwl_control",
            "anchor",
            "v3i lower-HPWL but worse-stress Pareto/control anchor",
        ),
    ]
    for layout_id, role, bucket, reason in anchors:
        add(rows_by_id.get(layout_id), role, bucket, reason, force=True)

    def add_many(candidates: list[dict], limit: int, role: str, bucket: str, reason: str) -> None:
        before = selected_feasible_count()
        target = before + max(0, int(limit))
        for row in candidates:
            if selected_feasible_count() >= feasible_budget or selected_feasible_count() >= target:
                break
            add(row, role, bucket, reason)

    primary_neighborhood = sorted(
        [row for row in rows if feasible(row) and original_is(row, args.baseline_layout_id)],
        key=sort_key("balanced_score", "high_recall_score", "hpwl_mm"),
    )
    add_many(
        primary_neighborhood,
        args.primary_neighborhood_budget,
        "primary_neighborhood_stress_probe",
        "primary_neighborhood",
        "perturbation from current primary, ranked by balanced/high-recall surrogate stress",
    )

    hpwl_tiebreak = sorted(
        [
            row
            for row in rows
            if feasible(row)
            and (to_float(row.get("hpwl_mm"), math.inf) or math.inf) < baseline_hpwl
            and (to_float(row.get("high_recall_score"), math.inf) or math.inf) <= high_recall_limit
        ],
        key=sort_key("balanced_score", "high_recall_score", "hpwl_mm"),
    )
    add_many(
        hpwl_tiebreak,
        args.hpwl_tiebreak_budget,
        "hpwl_tiebreak_probe",
        "hpwl_tiebreak",
        "lower HPWL than primary with high-recall score inside the configured slack",
    )

    stress_probes = sorted(
        [row for row in rows if feasible(row)],
        key=sort_key("balanced_score", "high_recall_score", "hpwl_mm"),
    )
    add_many(
        stress_probes,
        args.stress_probe_budget,
        "stress_low_balanced_probe",
        "stress_low_balanced",
        "lowest balanced-score feasible candidates under the v3j HPWL cap",
    )

    conservative_probes = sorted(
        [row for row in rows if feasible(row)],
        key=sort_key("high_recall_score", "balanced_score", "hpwl_mm"),
    )
    add_many(
        conservative_probes,
        args.conservative_probe_budget,
        "stress_low_high_recall_probe",
        "stress_low_high_recall",
        "lowest high-recall-risk feasible candidates under the v3j HPWL cap",
    )

    tie_neighborhood = sorted(
        [row for row in rows if feasible(row) and original_is(row, args.stress_tie_layout_id)],
        key=sort_key("balanced_score", "high_recall_score", "hpwl_mm"),
    )
    add_many(
        tie_neighborhood,
        args.tie_neighborhood_budget,
        "tie_neighborhood_stress_probe",
        "tie_neighborhood",
        "perturbation from the v3i stress-tie anchor",
    )

    low_hpwl_controls = sorted(
        [
            row
            for row in rows
            if feasible(row)
            and (to_float(row.get("hpwl_mm"), math.inf) or math.inf) < hpwl_tiebreak_threshold
        ],
        key=sort_key("hpwl_mm", "balanced_score", "high_recall_score"),
    )
    add_many(
        low_hpwl_controls,
        args.low_hpwl_control_budget,
        "low_hpwl_control",
        "low_hpwl_control",
        "materially lower-HPWL feasible control for Pareto sanity",
    )

    fill_rows = sorted(
        [row for row in rows if feasible(row)],
        key=sort_key("balanced_score", "high_recall_score", "objective_cost", "hpwl_mm"),
    )
    add_many(
        fill_rows,
        feasible_budget,
        "fill_stress_feasible",
        "fill",
        "stress-prioritized feasible fill after configured v3j buckets",
    )

    high_risk_rows = sorted(
        [row for row in rows if to_bool(row.get("high_recall_filtered"))],
        key=lambda row: (-(to_float(row.get("high_recall_score"), -math.inf) or -math.inf), str(row.get("layout_id", ""))),
    )
    for row in high_risk_rows[:high_risk_budget]:
        add(
            row,
            "high_recall_filter_control",
            "high_risk_control",
            "filtered high-recall-risk control for tail sanity",
        )

    for row in sorted(rows, key=sort_key("balanced_score", "high_recall_score", "objective_cost", "hpwl_mm")):
        if len(selected_rows) >= int(args.num_candidates):
            break
        add(row, "fill_any_stress_ranked", "fill_any", "final fill by stress-prioritized surrogate order", force=True)

    candidate_layouts = []
    role_by_id = {row["layout_id"]: row["selection_role"] for row in selected_rows}
    reason_by_id = {row["layout_id"]: row["v3j_selection_reason"] for row in selected_rows}
    bucket_by_id = {row["layout_id"]: row["v3j_selection_bucket"] for row in selected_rows}
    for row in selected_rows:
        layout = dict(layouts_by_id[row["layout_id"]])
        layout["selection_role"] = role_by_id[row["layout_id"]]
        layout["v3j_selection_bucket"] = bucket_by_id[row["layout_id"]]
        layout["v3j_selection_reason"] = reason_by_id[row["layout_id"]]
        candidate_layouts.append(layout)

    selection_csv = analysis_dir / "abaqus_sanity_selection.csv"
    candidates_jsonl = analysis_dir / "abaqus_sanity_candidates.jsonl"
    preserve_generic(selection_csv)
    preserve_generic(candidates_jsonl)
    write_csv(selection_csv, SELECTION_FIELDS, selected_rows)
    write_jsonl(candidates_jsonl, candidate_layouts)

    role_counts = dict(sorted(Counter(row["selection_role"] for row in selected_rows).items()))
    bucket_counts = dict(sorted(Counter(row["v3j_selection_bucket"] for row in selected_rows).items()))
    summary = {
        "schema_version": "v3j_constrained_candidate_selection_v1",
        "created_at": utc_now(),
        "analysis_tag": args.analysis_tag,
        "candidate_scores": str(scores_path),
        "candidate_layouts": str(layouts_path),
        "outputs": {
            "abaqus_selection_csv": str(selection_csv),
            "abaqus_candidates_jsonl": str(candidates_jsonl),
            "summary_json": str(analysis_dir / "v3j_constrained_selection_summary.json"),
            "summary_md": str(analysis_dir / "v3j_constrained_selection_summary.md"),
        },
        "baseline": {
            "layout_id": args.baseline_layout_id,
            "hpwl_mm": baseline_hpwl,
            "balanced_score": to_float(baseline.get("balanced_score")),
            "high_recall_score": baseline_high_recall,
        },
        "selection_policy": {
            "num_candidates": int(args.num_candidates),
            "num_high_risk_controls": high_risk_budget,
            "max_hpwl_factor": float(args.max_hpwl_factor),
            "max_hpwl_mm": max_hpwl,
            "hpwl_tiebreak_factor": float(args.hpwl_tiebreak_factor),
            "hpwl_tiebreak_threshold_mm": hpwl_tiebreak_threshold,
            "high_recall_slack": float(args.high_recall_slack),
            "high_recall_limit": high_recall_limit,
        },
        "selected_count": len(selected_rows),
        "role_counts": role_counts,
        "bucket_counts": bucket_counts,
        "selected_layouts": selected_rows,
    }
    write_json(analysis_dir / "v3j_constrained_selection_summary.json", summary)

    lines = [
        "# V3J Constrained Candidate Selection",
        "",
        f"Generated at: `{summary['created_at']}`",
        f"Analysis tag: `{args.analysis_tag}`",
        f"Selected layouts: `{len(selected_rows)}` = {len(selected_rows) * 6} mesh20 jobs / 6 loads.",
        "",
        "## Baseline And Gates",
        "",
        f"- Baseline: `{args.baseline_layout_id}` hpwl={baseline_hpwl:.3f}, "
        f"balanced={to_float(baseline.get('balanced_score')):.6f}, "
        f"high_recall={baseline_high_recall:.6f}.",
        f"- Non-anchor feasible HPWL cap: `{max_hpwl:.3f}` (`{args.max_hpwl_factor}` x baseline).",
        f"- HPWL tie-break probe threshold: `< {baseline_hpwl:.3f}`; material tie-break reporting threshold: `< {hpwl_tiebreak_threshold:.3f}`.",
        f"- High-recall slack limit for HPWL tie-break bucket: `<= {high_recall_limit:.6f}`.",
        "",
        "## Role Counts",
        "",
        "| role | count |",
        "|---|---:|",
    ]
    for role, count in role_counts.items():
        lines.append(f"| {role} | {count} |")
    lines.extend(
        [
            "",
            "## Selected Preview",
            "",
            "| order | role | layout_id | original | hpwl | balanced | high_recall | bucket |",
            "|---:|---|---|---|---:|---:|---:|---|",
        ]
    )
    for row in selected_rows[:24]:
        lines.append(
            f"| {row['v3j_selection_order']} | {row['selection_role']} | `{row['layout_id']}` | "
            f"`{row.get('original_layout_id', '')}` | {to_float(row.get('hpwl_mm'), 0.0):.3f} | "
            f"{to_float(row.get('balanced_score'), 0.0):.6f} | {to_float(row.get('high_recall_score'), 0.0):.6f} | "
            f"{row['v3j_selection_bucket']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation Rules",
            "",
            "- Surrogate buckets only generate and filter candidates; replacement requires Abaqus mesh20 truth.",
            "- Trigger mesh15 only for a strict mesh20 stress beat, or stress tie plus materially lower HPWL.",
            "- Treat region_score_v3 as same-pool rank evidence; use raw stress metrics for cross-batch claims.",
        ]
    )
    (analysis_dir / "v3j_constrained_selection_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote v3j Abaqus selection: {selection_csv} ({len(selected_rows)} layouts)")
    print(f"Wrote v3j Abaqus candidates: {candidates_jsonl}")
    print(f"Wrote v3j selection summary: {analysis_dir / 'v3j_constrained_selection_summary.md'}")


if __name__ == "__main__":
    main()
