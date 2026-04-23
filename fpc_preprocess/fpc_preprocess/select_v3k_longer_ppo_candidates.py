"""Select v3k longer-PPO candidates for mesh20 sanity."""

from __future__ import annotations

import argparse
import math
import shutil
from collections import Counter
from pathlib import Path

from stress_pipeline_common import read_csv_rows, read_jsonl, utc_now, write_csv, write_json, write_jsonl


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"
DEFAULT_ANALYSIS_TAG = "rl_offpolicy_v3k_longer_ppo100k_search"
DEFAULT_PRIMARY = "layout_perturb_000291"
DEFAULT_PREVIOUS_PRIMARY = "layout_rlckpt_ppo30k_s44_000031"
DEFAULT_COMPOSITE_CONTROL = "layout_perturb_000075"
DEFAULT_LOW_HPWL_CONTROL = "layout_perturb_000014"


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
    "v3k_selection_order",
    "v3k_selection_bucket",
    "v3k_selection_reason",
    "v3k_distance_to_nearest_anchor_cells",
    "v3k_primary_hpwl_mm",
    "v3k_primary_balanced_score",
    "v3k_primary_high_recall_score",
]


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pipeline-root", default=str(PIPELINE_ROOT))
    p.add_argument("--analysis-tag", default=DEFAULT_ANALYSIS_TAG)
    p.add_argument("--primary-layout-id", default=DEFAULT_PRIMARY)
    p.add_argument("--previous-primary-layout-id", default=DEFAULT_PREVIOUS_PRIMARY)
    p.add_argument("--composite-control-layout-id", default=DEFAULT_COMPOSITE_CONTROL)
    p.add_argument("--low-hpwl-control-layout-id", default=DEFAULT_LOW_HPWL_CONTROL)
    p.add_argument("--num-candidates", type=int, default=48)
    p.add_argument("--num-high-risk-controls", type=int, default=8)
    p.add_argument("--new-ppo-balanced-budget", type=int, default=12)
    p.add_argument("--new-ppo-high-recall-budget", type=int, default=8)
    p.add_argument("--new-basin-novelty-budget", type=int, default=8)
    p.add_argument("--pareto-budget", type=int, default=6)
    p.add_argument("--hpwl-control-budget", type=int, default=6)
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
        values = [to_float(row.get(field), math.inf) for field in fields]
        values.append(str(row.get("layout_id", "")))
        return tuple(values)

    return key


def is_new_ppo(row: dict) -> bool:
    source = str(row.get("source_type", "")).lower()
    return source.startswith("rl_checkpoint_v3k")


def component_positions(layout: dict) -> dict[str, tuple[int, int]]:
    positions = {}
    for comp in layout.get("components", []) or []:
        refdes = str(comp.get("refdes", ""))
        if not refdes:
            continue
        try:
            positions[refdes] = (int(comp.get("row", 0)), int(comp.get("col", 0)))
        except (TypeError, ValueError):
            continue
    return positions


def mean_manhattan_distance(a: dict[str, tuple[int, int]], b: dict[str, tuple[int, int]]) -> float | None:
    keys = sorted(set(a) & set(b))
    if not keys:
        return None
    total = 0.0
    for key in keys:
        ar, ac = a[key]
        br, bc = b[key]
        total += abs(ar - br) + abs(ac - bc)
    return float(total / len(keys))


def attach_novelty(rows: list[dict], layouts_by_id: dict[str, dict], anchor_ids: list[str]) -> None:
    anchor_positions = [
        component_positions(layouts_by_id[layout_id])
        for layout_id in anchor_ids
        if layout_id in layouts_by_id
    ]
    for row in rows:
        positions = component_positions(layouts_by_id.get(str(row.get("layout_id", "")), {}))
        distances = [
            mean_manhattan_distance(positions, anchor)
            for anchor in anchor_positions
            if positions and anchor
        ]
        distances = [distance for distance in distances if distance is not None]
        row["v3k_distance_to_nearest_anchor_cells"] = min(distances) if distances else ""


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
    if not rows:
        raise FileNotFoundError(f"No candidate scores found: {scores_path}")
    if not layouts:
        raise FileNotFoundError(f"No candidate layouts found: {layouts_path}")

    rows_by_id = {str(row.get("layout_id", "")): row for row in rows}
    layouts_by_id = {str(layout.get("layout_id", "")): layout for layout in layouts}
    anchor_ids = [
        args.primary_layout_id,
        args.previous_primary_layout_id,
        args.composite_control_layout_id,
        args.low_hpwl_control_layout_id,
    ]
    missing = [layout_id for layout_id in anchor_ids if layout_id not in rows_by_id or layout_id not in layouts_by_id]
    if missing:
        raise KeyError(f"Missing v3k required anchors in scored pool: {missing}")

    attach_novelty(rows, layouts_by_id, anchor_ids)
    primary = rows_by_id[args.primary_layout_id]
    primary_hpwl = to_float(primary.get("hpwl_mm"))
    primary_balanced = to_float(primary.get("balanced_score"))
    primary_high = to_float(primary.get("high_recall_score"))

    selected_ids: set[str] = set()
    selected_rows: list[dict] = []
    high_risk_budget = max(0, min(int(args.num_high_risk_controls), int(args.num_candidates)))
    feasible_budget = max(0, int(args.num_candidates) - high_risk_budget)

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
        out["v3k_selection_order"] = len(selected_rows) + 1
        out["v3k_selection_bucket"] = bucket
        out["v3k_selection_reason"] = reason
        out["v3k_distance_to_nearest_anchor_cells"] = row.get("v3k_distance_to_nearest_anchor_cells", "")
        out["v3k_primary_hpwl_mm"] = primary_hpwl
        out["v3k_primary_balanced_score"] = primary_balanced
        out["v3k_primary_high_recall_score"] = primary_high
        selected_ids.add(layout_id)
        selected_rows.append(out)

    def feasible(row: dict) -> bool:
        return not to_bool(row.get("high_recall_filtered"))

    anchor_specs = [
        (
            args.primary_layout_id,
            "anchor_current_primary",
            "baseline_anchor",
            "current v3j tie-break primary; candidate to beat",
        ),
        (
            args.previous_primary_layout_id,
            "anchor_previous_strict_stress",
            "baseline_anchor",
            "previous strict-stress Abaqus-backed anchor",
        ),
        (
            args.composite_control_layout_id,
            "anchor_composite_control",
            "control_anchor",
            "v3j composite-beat control not promoted under raw/interface checks",
        ),
        (
            args.low_hpwl_control_layout_id,
            "anchor_low_hpwl_control",
            "control_anchor",
            "lower-HPWL worse-stress control from v3i",
        ),
    ]
    for layout_id, role, bucket, reason in anchor_specs:
        add(rows_by_id.get(layout_id), role, bucket, reason, force=True)

    def add_many(candidates: list[dict], limit: int, role: str, bucket: str, reason: str) -> None:
        before = selected_feasible_count()
        target = before + max(0, int(limit))
        for row in candidates:
            if selected_feasible_count() >= feasible_budget or selected_feasible_count() >= target:
                break
            add(row, role, bucket, reason)

    new_ppo_rows = [row for row in rows if is_new_ppo(row) and feasible(row)]
    add_many(
        sorted(new_ppo_rows, key=sort_key("balanced_score", "high_recall_score", "hpwl_mm")),
        args.new_ppo_balanced_budget,
        "new_ppo_stress_low_balanced",
        "stress_low_balanced",
        "v3k longer-PPO checkpoint rollout with low balanced surrogate stress",
    )
    add_many(
        sorted(new_ppo_rows, key=sort_key("high_recall_score", "balanced_score", "hpwl_mm")),
        args.new_ppo_high_recall_budget,
        "new_ppo_stress_low_high_recall",
        "stress_low_high_recall",
        "v3k longer-PPO checkpoint rollout with low conservative high-recall score",
    )
    add_many(
        sorted(
            new_ppo_rows,
            key=lambda row: (
                -(to_float(row.get("v3k_distance_to_nearest_anchor_cells"), -math.inf) or -math.inf),
                to_float(row.get("balanced_score"), math.inf),
                to_float(row.get("high_recall_score"), math.inf),
                str(row.get("layout_id", "")),
            ),
        ),
        args.new_basin_novelty_budget,
        "new_ppo_novelty_probe",
        "novelty_new_basin",
        "v3k longer-PPO rollout far from v3j anchors; kept to test new basin behavior",
    )
    add_many(
        sorted([row for row in rows if feasible(row) and to_bool(row.get("pareto_feasible"))], key=sort_key("objective_cost", "balanced_score", "hpwl_mm")),
        args.pareto_budget,
        "pareto_feasible_probe",
        "pareto",
        "same-pool Pareto feasible HPWL/stress candidate",
    )
    add_many(
        sorted([row for row in rows if feasible(row)], key=sort_key("hpwl_mm", "balanced_score", "high_recall_score")),
        args.hpwl_control_budget,
        "hpwl_control",
        "hpwl_control",
        "low-HPWL feasible control; not promotion evidence without Abaqus stress beat",
    )
    add_many(
        sorted([row for row in rows if feasible(row)], key=sort_key("balanced_score", "high_recall_score", "objective_cost", "hpwl_mm")),
        feasible_budget,
        "fill_stress_ranked",
        "fill",
        "stress-prioritized feasible fill after v3k buckets",
    )

    high_risk_rows = sorted(
        [row for row in rows if to_bool(row.get("high_recall_filtered"))],
        key=lambda row: (-(to_float(row.get("high_recall_score"), -math.inf) or -math.inf), str(row.get("layout_id", ""))),
    )
    for row in high_risk_rows[:high_risk_budget]:
        add(row, "high_recall_filter_control", "high_risk_control", "filtered high-recall-risk control for tail sanity")

    for row in sorted(rows, key=sort_key("balanced_score", "high_recall_score", "objective_cost", "hpwl_mm")):
        if len(selected_rows) >= int(args.num_candidates):
            break
        add(row, "fill_any_stress_ranked", "fill_any", "final fill by stress-prioritized surrogate order", force=True)

    selection_csv = analysis_dir / "abaqus_sanity_selection.csv"
    candidates_jsonl = analysis_dir / "abaqus_sanity_candidates.jsonl"
    preserve_generic(selection_csv)
    preserve_generic(candidates_jsonl)

    candidate_layouts = []
    selected_by_id = {row["layout_id"]: row for row in selected_rows}
    for row in selected_rows:
        layout = dict(layouts_by_id[row["layout_id"]])
        selected = selected_by_id[row["layout_id"]]
        layout["selection_role"] = selected["selection_role"]
        layout["v3k_selection_bucket"] = selected["v3k_selection_bucket"]
        layout["v3k_selection_reason"] = selected["v3k_selection_reason"]
        layout["v3k_distance_to_nearest_anchor_cells"] = selected["v3k_distance_to_nearest_anchor_cells"]
        candidate_layouts.append(layout)

    write_csv(selection_csv, SELECTION_FIELDS, selected_rows)
    write_jsonl(candidates_jsonl, candidate_layouts)

    role_counts = dict(sorted(Counter(row["selection_role"] for row in selected_rows).items()))
    bucket_counts = dict(sorted(Counter(row["v3k_selection_bucket"] for row in selected_rows).items()))
    summary = {
        "schema_version": "v3k_longer_ppo_candidate_selection_v1",
        "created_at": utc_now(),
        "analysis_tag": args.analysis_tag,
        "candidate_scores": str(scores_path.resolve()),
        "candidate_layouts": str(layouts_path.resolve()),
        "selected_count": len(selected_rows),
        "target_mesh20_jobs": len(selected_rows) * 6,
        "primary": {
            "layout_id": args.primary_layout_id,
            "hpwl_mm": primary_hpwl,
            "balanced_score": primary_balanced,
            "high_recall_score": primary_high,
        },
        "selection_policy": {
            "num_candidates": int(args.num_candidates),
            "num_high_risk_controls": high_risk_budget,
            "new_ppo_balanced_budget": int(args.new_ppo_balanced_budget),
            "new_ppo_high_recall_budget": int(args.new_ppo_high_recall_budget),
            "new_basin_novelty_budget": int(args.new_basin_novelty_budget),
            "pareto_budget": int(args.pareto_budget),
            "hpwl_control_budget": int(args.hpwl_control_budget),
        },
        "role_counts": role_counts,
        "bucket_counts": bucket_counts,
        "selected_layouts": selected_rows,
        "outputs": {
            "abaqus_selection_csv": str(selection_csv.resolve()),
            "abaqus_candidates_jsonl": str(candidates_jsonl.resolve()),
            "summary_json": str((analysis_dir / "v3k_candidate_selection_summary.json").resolve()),
            "summary_md": str((analysis_dir / "v3k_candidate_selection_summary.md").resolve()),
        },
    }
    write_json(analysis_dir / "v3k_candidate_selection_summary.json", summary)

    lines = [
        "# V3K Longer PPO Candidate Selection",
        "",
        f"Generated at: `{summary['created_at']}`",
        f"Analysis tag: `{args.analysis_tag}`",
        f"Selected layouts: `{len(selected_rows)}` = {len(selected_rows) * 6} mesh20 jobs / 6 loads.",
        "",
        "## Required Anchors",
        "",
        f"- Current primary to beat: `{args.primary_layout_id}`.",
        f"- Previous strict-stress anchor: `{args.previous_primary_layout_id}`.",
        f"- Controls: `{args.composite_control_layout_id}`, `{args.low_hpwl_control_layout_id}`.",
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
            "| order | role | layout_id | source | hpwl | balanced | high_recall | nearest_anchor_dist | bucket |",
            "|---:|---|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in selected_rows[:30]:
        lines.append(
            f"| {row['v3k_selection_order']} | {row['selection_role']} | `{row['layout_id']}` | "
            f"{row.get('source_type', '')} | {to_float(row.get('hpwl_mm'), 0.0):.3f} | "
            f"{to_float(row.get('balanced_score'), 0.0):.6f} | "
            f"{to_float(row.get('high_recall_score'), 0.0):.6f} | "
            f"{to_float(row.get('v3k_distance_to_nearest_anchor_cells'), 0.0):.3f} | "
            f"{row['v3k_selection_bucket']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation Rules",
            "",
            "- V3K candidates are hypotheses until same-batch Abaqus mesh20 finishes.",
            "- Promotion requires strict stress beat or compelling raw stress improvement vs `layout_perturb_000291`.",
            "- Mesh15 is triggered only after the mesh20 stress-basin gate fires.",
            "- Do not compare absolute region_score_v3 values across batches without same-pool context.",
        ]
    )
    (analysis_dir / "v3k_candidate_selection_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Wrote v3k Abaqus selection: {selection_csv} ({len(selected_rows)} layouts)")
    print(f"Wrote v3k Abaqus candidates: {candidates_jsonl}")
    print(f"Wrote v3k selection summary: {analysis_dir / 'v3k_candidate_selection_summary.md'}")


if __name__ == "__main__":
    main()
