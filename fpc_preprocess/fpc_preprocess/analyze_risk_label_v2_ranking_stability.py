"""
Analyze ranking stability for Phase 4 risk-label-v2 outputs.

This script does not train a surrogate. It stress-tests the label itself by
re-aggregating per-load v2 risks under load subsets and bootstrap samples.
"""

from __future__ import annotations

import argparse
import itertools
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from stress_pipeline_common import read_csv_rows, read_json, utc_now, write_csv, write_json
from stress_risk_labels import aggregate_layout_scores_v2, default_risk_config_v2


TRIAL_OUTPUT_FIELDS = [
    "trial_id",
    "mode",
    "sampled_load_ids",
    "num_sampled_loads",
    "num_layouts",
    "score_span",
    "spearman_vs_full",
    "top3_overlap",
    "top5_overlap",
    "top10_overlap",
    "bottom3_overlap",
    "bottom5_overlap",
    "bottom10_overlap",
]


LAYOUT_STABILITY_FIELDS = [
    "layout_id",
    "source_type",
    "full_rank",
    "full_score_total_v2",
    "mean_rank",
    "std_rank",
    "min_rank",
    "max_rank",
    "rank_span",
    "mean_score_total_v2",
    "std_score_total_v2",
    "top3_frequency",
    "top5_frequency",
    "top10_frequency",
    "bottom3_frequency",
    "bottom5_frequency",
    "bottom10_frequency",
]


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Analyze risk-label-v2 layout ranking stability.")
    p.add_argument("--risk-labels", required=True, help="risk_labels_v2.csv path.")
    p.add_argument("--layout-scores", required=True, help="layout_scores_v2.csv path for the full-load baseline.")
    p.add_argument("--out-dir", required=True, help="Output directory for stability reports.")
    p.add_argument("--risk-config", default="", help="Optional risk_config_v2 JSON path.")
    p.add_argument("--selection-summary", default="", help="Optional selection summary JSON for source_type metadata.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for bootstrap trials.")
    p.add_argument("--top-k", type=int, default=5, help="Primary top/bottom K for summary highlights.")
    p.add_argument("--subset-size", type=int, default=0, help="Shared load subset size. Defaults to max(1, n_loads - 1).")
    p.add_argument("--subset-trials", type=int, default=200, help="Random shared load subset trials if not exhaustive.")
    p.add_argument("--bootstrap-trials", type=int, default=500, help="Shared load bootstrap trials.")
    p.add_argument("--independent-bootstrap-trials", type=int, default=500, help="Per-layout independent load bootstrap trials.")
    p.add_argument("--bootstrap-size", type=int, default=0, help="Bootstrap sample size. Defaults to n_loads.")
    p.add_argument("--max-exhaustive-subsets", type=int, default=200, help="Use exhaustive subsets up to this combination count.")
    return p


def safe_float(value, default: float | None = None) -> float | None:
    """Parse a float-like value with a fallback."""
    try:
        if value in ("", None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def summarize_numeric(values: list[float]) -> dict:
    """Return count/min/max/mean/std/span for numeric values."""
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None, "std": None, "span": None}
    return {
        "count": len(values),
        "min": float(min(values)),
        "max": float(max(values)),
        "mean": float(statistics.fmean(values)),
        "std": float(statistics.pstdev(values)) if len(values) > 1 else 0.0,
        "span": float(max(values) - min(values)),
    }


def rankdata_average(values: list[float]) -> list[float]:
    """Return average ranks for a list of values."""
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
    """Compute Spearman correlation without scipy."""
    if len(a) != len(b) or len(a) < 2:
        return None
    ra = rankdata_average(a)
    rb = rankdata_average(b)
    mean_a = statistics.fmean(ra)
    mean_b = statistics.fmean(rb)
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(ra, rb))
    std_a = math.sqrt(sum((x - mean_a) ** 2 for x in ra))
    std_b = math.sqrt(sum((y - mean_b) ** 2 for y in rb))
    if std_a <= 0.0 or std_b <= 0.0:
        return None
    return float(cov / (std_a * std_b))


def read_full_scores(path: Path) -> dict[str, float]:
    """Read the full-load baseline score table."""
    rows = read_csv_rows(path)
    return {
        row.get("layout_id", ""): safe_float(row.get("score_total_v2"), 0.0) or 0.0
        for row in rows
        if row.get("layout_id")
    }


def source_map_from_selection(path: str) -> dict[str, str]:
    """Read layout source_type metadata from the selection summary if available."""
    if not path:
        return {}
    payload = read_json(path, default={}) or {}
    source_map: dict[str, str] = {}
    for row in payload.get("layouts", []) or []:
        layout_id = row.get("layout_id", "")
        if layout_id:
            source_map[layout_id] = row.get("source_type", "")
    return source_map


def score_rows_to_dict(rows: list[dict], config: dict) -> dict[str, float]:
    """Aggregate sampled per-load rows into layout-level scores."""
    return {
        row["layout_id"]: safe_float(row.get("score_total_v2"), 0.0) or 0.0
        for row in aggregate_layout_scores_v2(rows, config)
    }


def rank_map(scores: dict[str, float]) -> dict[str, int]:
    """Return 1-based ranks where lower scores are better."""
    return {
        layout_id: rank
        for rank, (layout_id, _score) in enumerate(sorted(scores.items(), key=lambda item: (item[1], item[0])), start=1)
    }


def top_set(scores: dict[str, float], k: int) -> set[str]:
    """Return the k lowest-risk layout IDs."""
    return {layout_id for layout_id, _ in sorted(scores.items(), key=lambda item: (item[1], item[0]))[: max(0, k)]}


def bottom_set(scores: dict[str, float], k: int) -> set[str]:
    """Return the k highest-risk layout IDs."""
    return {layout_id for layout_id, _ in sorted(scores.items(), key=lambda item: (item[1], item[0]), reverse=True)[: max(0, k)]}


def overlap_count(left: set[str], right: set[str]) -> int:
    """Count set overlap."""
    return len(left & right)


def compare_to_full(sample_scores: dict[str, float], full_scores: dict[str, float]) -> dict:
    """Compare sampled scores against the full-load baseline."""
    common = sorted(set(sample_scores) & set(full_scores))
    sample_vals = [sample_scores[k] for k in common]
    full_vals = [full_scores[k] for k in common]
    score_summary = summarize_numeric(sample_vals)
    result = {
        "num_layouts": len(common),
        "score_span": score_summary["span"],
        "spearman_vs_full": spearman_corr(sample_vals, full_vals),
    }
    for k in (3, 5, 10):
        kk = min(k, len(common))
        result[f"top{k}_overlap"] = overlap_count(top_set(sample_scores, kk), top_set(full_scores, kk))
        result[f"bottom{k}_overlap"] = overlap_count(bottom_set(sample_scores, kk), bottom_set(full_scores, kk))
    return result


def rows_by_load_and_layout(rows: list[dict]) -> tuple[dict[str, list[dict]], dict[str, list[dict]], list[str], list[str]]:
    """Index risk-label rows by load and layout."""
    by_load: dict[str, list[dict]] = defaultdict(list)
    by_layout: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("solver_status") != "succeeded":
            continue
        by_load[row.get("load_id", "")].append(row)
        by_layout[row.get("layout_id", "")].append(row)
    return by_load, by_layout, sorted(by_load), sorted(by_layout)


def make_trial_row(trial_id: str, mode: str, sampled_load_ids: list[str], scores: dict[str, float], full_scores: dict[str, float]) -> dict:
    """Build a trial-level comparison row."""
    comparison = compare_to_full(scores, full_scores)
    return {
        "trial_id": trial_id,
        "mode": mode,
        "sampled_load_ids": ";".join(sampled_load_ids),
        "num_sampled_loads": len(sampled_load_ids),
        **comparison,
    }


def record_layout_stats(rank_records: dict[str, list[int]], score_records: dict[str, list[float]], scores: dict[str, float]) -> None:
    """Append one trial's ranks and scores to per-layout records."""
    ranks = rank_map(scores)
    for layout_id, score in scores.items():
        rank_records[layout_id].append(ranks[layout_id])
        score_records[layout_id].append(score)


def build_layout_stability_rows(
    full_scores: dict[str, float],
    rank_records: dict[str, list[int]],
    score_records: dict[str, list[float]],
    source_map: dict[str, str],
) -> list[dict]:
    """Build one row per layout summarizing rank stability."""
    full_ranks = rank_map(full_scores)
    n_layouts = len(full_scores)
    rows: list[dict] = []
    for layout_id, full_score in sorted(full_scores.items(), key=lambda item: (full_ranks[item[0]], item[0])):
        ranks = rank_records.get(layout_id, [])
        scores = score_records.get(layout_id, [])
        rank_summary = summarize_numeric([float(value) for value in ranks])
        score_summary = summarize_numeric(scores)
        total = max(1, len(ranks))
        rows.append(
            {
                "layout_id": layout_id,
                "source_type": source_map.get(layout_id, ""),
                "full_rank": full_ranks[layout_id],
                "full_score_total_v2": full_score,
                "mean_rank": rank_summary["mean"],
                "std_rank": rank_summary["std"],
                "min_rank": rank_summary["min"],
                "max_rank": rank_summary["max"],
                "rank_span": rank_summary["span"],
                "mean_score_total_v2": score_summary["mean"],
                "std_score_total_v2": score_summary["std"],
                "top3_frequency": sum(1 for rank in ranks if rank <= min(3, n_layouts)) / total,
                "top5_frequency": sum(1 for rank in ranks if rank <= min(5, n_layouts)) / total,
                "top10_frequency": sum(1 for rank in ranks if rank <= min(10, n_layouts)) / total,
                "bottom3_frequency": sum(1 for rank in ranks if rank > n_layouts - min(3, n_layouts)) / total,
                "bottom5_frequency": sum(1 for rank in ranks if rank > n_layouts - min(5, n_layouts)) / total,
                "bottom10_frequency": sum(1 for rank in ranks if rank > n_layouts - min(10, n_layouts)) / total,
            }
        )
    return rows


def summarize_trials(trial_rows: list[dict]) -> dict:
    """Summarize trial-level stability metrics."""
    result = {"count": len(trial_rows)}
    numeric_fields = [
        "score_span",
        "spearman_vs_full",
        "top3_overlap",
        "top5_overlap",
        "top10_overlap",
        "bottom3_overlap",
        "bottom5_overlap",
        "bottom10_overlap",
    ]
    for field in numeric_fields:
        values = [safe_float(row.get(field)) for row in trial_rows]
        result[field] = summarize_numeric([value for value in values if value is not None])
    return result


def stable_membership(layout_rows: list[dict], field: str, threshold: float) -> list[dict]:
    """Return layouts whose membership frequency meets a threshold."""
    selected = [row for row in layout_rows if (safe_float(row.get(field), 0.0) or 0.0) >= threshold]
    return sorted(
        selected,
        key=lambda row: (-(safe_float(row.get(field), 0.0) or 0.0), safe_float(row.get("full_rank"), 0.0) or 0.0, row["layout_id"]),
    )


def build_markdown(summary: dict) -> str:
    """Render a compact Markdown report."""
    lines = [
        "# Risk Label V2 Ranking Stability",
        "",
        f"Generated at: {summary['created_at']}",
        f"Risk labels: `{summary['risk_labels_path']}`",
        f"Layout scores: `{summary['layout_scores_path']}`",
        "",
        "## Snapshot",
        "",
        f"- Layouts: `{summary['num_layouts']}`",
        f"- Loads: `{summary['load_ids']}`",
        f"- Trial count: `{summary['trial_count']}`",
        f"- Stable enough for first surrogate pass: `{summary['decision']['stable_enough_for_first_surrogate']}`",
        f"- Shared-load stable: `{summary['decision']['shared_load_stable']}`",
        f"- Conservative all-mode stable: `{summary['decision']['conservative_all_modes_stable']}`",
        f"- Decision note: {summary['decision']['note']}",
        "",
        "## Overall Stability",
        "",
        f"- Spearman vs full mean/std: `{summary['overall']['spearman_vs_full']['mean']}` / `{summary['overall']['spearman_vs_full']['std']}`",
        f"- Top-5 overlap mean/std: `{summary['overall']['top5_overlap']['mean']}` / `{summary['overall']['top5_overlap']['std']}`",
        f"- Bottom-5 overlap mean/std: `{summary['overall']['bottom5_overlap']['mean']}` / `{summary['overall']['bottom5_overlap']['std']}`",
        "",
    ]
    for mode, mode_summary in summary["by_mode"].items():
        lines.extend(
            [
                f"## {mode}",
                "",
                f"- Trials: `{mode_summary['count']}`",
                f"- Spearman mean/std/min: `{mode_summary['spearman_vs_full']['mean']}` / `{mode_summary['spearman_vs_full']['std']}` / `{mode_summary['spearman_vs_full']['min']}`",
                f"- Top-5 overlap mean/min: `{mode_summary['top5_overlap']['mean']}` / `{mode_summary['top5_overlap']['min']}`",
                f"- Bottom-5 overlap mean/min: `{mode_summary['bottom5_overlap']['mean']}` / `{mode_summary['bottom5_overlap']['min']}`",
                "",
            ]
        )

    lines.extend(["## Shared-Load Stable Low-Risk Membership", ""])
    for row in summary["stable_top_layouts_by_mode"].get("shared_load_bootstrap", []):
        lines.append(
            f"- `{row['layout_id']}` source `{row['source_type']}` full rank `{row['full_rank']}` "
            f"top5 freq `{row['top5_frequency']}` mean rank `{row['mean_rank']}`"
        )
    lines.extend(["", "## Shared-Load Stable High-Risk Membership", ""])
    for row in summary["stable_bottom_layouts_by_mode"].get("shared_load_bootstrap", []):
        lines.append(
            f"- `{row['layout_id']}` source `{row['source_type']}` full rank `{row['full_rank']}` "
            f"bottom5 freq `{row['bottom5_frequency']}` mean rank `{row['mean_rank']}`"
        )

    lines.extend(["## Stable Low-Risk Membership", ""])
    for row in summary["stable_top_layouts"]:
        lines.append(
            f"- `{row['layout_id']}` source `{row['source_type']}` full rank `{row['full_rank']}` "
            f"top5 freq `{row['top5_frequency']}` mean rank `{row['mean_rank']}`"
        )
    lines.extend(["", "## Stable High-Risk Membership", ""])
    for row in summary["stable_bottom_layouts"]:
        lines.append(
            f"- `{row['layout_id']}` source `{row['source_type']}` full rank `{row['full_rank']}` "
            f"bottom5 freq `{row['bottom5_frequency']}` mean rank `{row['mean_rank']}`"
        )
    lines.extend(["", "## Outputs", ""])
    for key, path in summary["outputs"].items():
        if key == "layout_mode_csvs":
            continue
        lines.append(f"- `{path}`")
    for mode, path in summary["outputs"].get("layout_mode_csvs", {}).items():
        lines.append(f"- `{mode}`: `{path}`")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = make_parser().parse_args()
    rng = random.Random(args.seed)
    config = read_json(args.risk_config, default=default_risk_config_v2()) if args.risk_config else default_risk_config_v2()
    risk_rows = [row for row in read_csv_rows(args.risk_labels) if row.get("solver_status") == "succeeded"]
    full_scores = read_full_scores(Path(args.layout_scores))
    source_map = source_map_from_selection(args.selection_summary)
    by_load, by_layout, load_ids, layout_ids = rows_by_load_and_layout(risk_rows)

    if not risk_rows:
        raise ValueError(f"No successful risk-label rows found in: {args.risk_labels}")
    if not full_scores:
        raise ValueError(f"No full layout scores found in: {args.layout_scores}")
    if len(load_ids) < 2:
        raise ValueError("At least two load cases are required for ranking stability analysis.")

    subset_size = args.subset_size or max(1, len(load_ids) - 1)
    subset_size = max(1, min(subset_size, len(load_ids)))
    bootstrap_size = args.bootstrap_size or len(load_ids)
    bootstrap_size = max(1, bootstrap_size)

    trial_rows: list[dict] = []
    rank_records: dict[str, list[int]] = defaultdict(list)
    score_records: dict[str, list[float]] = defaultdict(list)
    mode_rank_records: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    mode_score_records: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    combinations = list(itertools.combinations(load_ids, subset_size))
    if len(combinations) <= args.max_exhaustive_subsets:
        subset_samples = [list(combo) for combo in combinations]
    else:
        subset_samples = [rng.sample(load_ids, subset_size) for _ in range(args.subset_trials)]

    for trial_index, sampled_loads in enumerate(subset_samples, start=1):
        sampled_rows = [row for load_id in sampled_loads for row in by_load[load_id]]
        scores = score_rows_to_dict(sampled_rows, config)
        trial_row = make_trial_row(f"subset_{trial_index:04d}", "shared_load_subset", sampled_loads, scores, full_scores)
        trial_rows.append(trial_row)
        record_layout_stats(rank_records, score_records, scores)
        record_layout_stats(mode_rank_records["shared_load_subset"], mode_score_records["shared_load_subset"], scores)

    for trial_index in range(1, args.bootstrap_trials + 1):
        sampled_loads = [rng.choice(load_ids) for _ in range(bootstrap_size)]
        sampled_rows = [row for load_id in sampled_loads for row in by_load[load_id]]
        scores = score_rows_to_dict(sampled_rows, config)
        trial_row = make_trial_row(f"shared_bootstrap_{trial_index:04d}", "shared_load_bootstrap", sampled_loads, scores, full_scores)
        trial_rows.append(trial_row)
        record_layout_stats(rank_records, score_records, scores)
        record_layout_stats(mode_rank_records["shared_load_bootstrap"], mode_score_records["shared_load_bootstrap"], scores)

    for trial_index in range(1, args.independent_bootstrap_trials + 1):
        sampled_rows = []
        sampled_loads_by_layout: dict[str, list[str]] = {}
        for layout_id in layout_ids:
            layout_rows = by_layout[layout_id]
            sampled = [rng.choice(layout_rows) for _ in range(bootstrap_size)]
            sampled_rows.extend(sampled)
            sampled_loads_by_layout[layout_id] = [row.get("load_id", "") for row in sampled]
        scores = score_rows_to_dict(sampled_rows, config)
        sampled_load_label = "independent_per_layout"
        trial_row = make_trial_row(
            f"independent_bootstrap_{trial_index:04d}",
            "independent_layout_bootstrap",
            [sampled_load_label],
            scores,
            full_scores,
        )
        trial_rows.append(trial_row)
        record_layout_stats(rank_records, score_records, scores)
        record_layout_stats(
            mode_rank_records["independent_layout_bootstrap"],
            mode_score_records["independent_layout_bootstrap"],
            scores,
        )

    layout_rows = build_layout_stability_rows(full_scores, rank_records, score_records, source_map)
    layout_rows_by_mode = {
        mode: build_layout_stability_rows(full_scores, mode_rank_records[mode], mode_score_records[mode], source_map)
        for mode in sorted(mode_rank_records)
    }
    mode_groups: dict[str, list[dict]] = defaultdict(list)
    for row in trial_rows:
        mode_groups[row["mode"]].append(row)

    by_mode = {mode: summarize_trials(rows) for mode, rows in sorted(mode_groups.items())}
    overall = summarize_trials(trial_rows)
    stable_threshold = 0.80
    stable_top = stable_membership(layout_rows, "top5_frequency", stable_threshold)
    stable_bottom = stable_membership(layout_rows, "bottom5_frequency", stable_threshold)
    stable_top_by_mode = {
        mode: stable_membership(rows, "top5_frequency", stable_threshold)[: args.top_k]
        for mode, rows in layout_rows_by_mode.items()
    }
    stable_bottom_by_mode = {
        mode: stable_membership(rows, "bottom5_frequency", stable_threshold)[: args.top_k]
        for mode, rows in layout_rows_by_mode.items()
    }

    min_mode_spearman = min(
        safe_float(mode_summary["spearman_vs_full"]["mean"], 0.0) or 0.0
        for mode_summary in by_mode.values()
    )
    min_top5_mean = min(
        safe_float(mode_summary["top5_overlap"]["mean"], 0.0) or 0.0
        for mode_summary in by_mode.values()
    )
    min_bottom5_mean = min(
        safe_float(mode_summary["bottom5_overlap"]["mean"], 0.0) or 0.0
        for mode_summary in by_mode.values()
    )
    shared_modes = [mode for mode in ("shared_load_subset", "shared_load_bootstrap") if mode in by_mode]
    min_shared_spearman = min(
        safe_float(by_mode[mode]["spearman_vs_full"]["mean"], 0.0) or 0.0
        for mode in shared_modes
    )
    min_shared_top5_mean = min(
        safe_float(by_mode[mode]["top5_overlap"]["mean"], 0.0) or 0.0
        for mode in shared_modes
    )
    min_shared_bottom5_mean = min(
        safe_float(by_mode[mode]["bottom5_overlap"]["mean"], 0.0) or 0.0
        for mode in shared_modes
    )
    conservative_stable = bool(min_mode_spearman >= 0.85 and min_top5_mean >= 3.5 and min_bottom5_mean >= 3.5)
    shared_stable = bool(min_shared_spearman >= 0.95 and min_shared_top5_mean >= 4.0 and min_shared_bottom5_mean >= 4.0)
    stable_enough = shared_stable
    if shared_stable and not conservative_stable:
        decision_note = (
            "Shared-load ranking is stable enough for a first exploratory surrogate pass, "
            f"but independent per-layout bootstrap remains noisy with this small load set (n={len(load_ids)})."
        )
    elif stable_enough:
        decision_note = "The v2 label ranking is stable enough to justify a first exploratory surrogate pass."
    else:
        decision_note = "The v2 label ranking is informative, but load diversity is still too small for a confident surrogate handoff."

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trial_csv = out_dir / "ranking_stability_trials.csv"
    layout_csv = out_dir / "layout_rank_stability.csv"
    summary_json = out_dir / "ranking_stability_summary.json"
    summary_md = out_dir / "ranking_stability_summary.md"

    write_csv(trial_csv, TRIAL_OUTPUT_FIELDS, trial_rows)
    write_csv(layout_csv, LAYOUT_STABILITY_FIELDS, layout_rows)
    layout_mode_csvs = {}
    for mode, rows in layout_rows_by_mode.items():
        mode_csv = out_dir / f"layout_rank_stability_{mode}.csv"
        write_csv(mode_csv, LAYOUT_STABILITY_FIELDS, rows)
        layout_mode_csvs[mode] = str(mode_csv)

    summary = {
        "schema_version": "risk_label_v2_ranking_stability_v1",
        "created_at": utc_now(),
        "risk_labels_path": str(Path(args.risk_labels).resolve()),
        "layout_scores_path": str(Path(args.layout_scores).resolve()),
        "selection_summary_path": str(Path(args.selection_summary).resolve()) if args.selection_summary else "",
        "seed": args.seed,
        "num_layouts": len(full_scores),
        "load_ids": load_ids,
        "trial_count": len(trial_rows),
        "trial_modes": {mode: len(rows) for mode, rows in sorted(mode_groups.items())},
        "subset_size": subset_size,
        "bootstrap_size": bootstrap_size,
        "overall": overall,
        "by_mode": by_mode,
        "stable_top_layouts": stable_top[: args.top_k],
        "stable_bottom_layouts": stable_bottom[: args.top_k],
        "stable_top_layouts_by_mode": stable_top_by_mode,
        "stable_bottom_layouts_by_mode": stable_bottom_by_mode,
        "decision": {
            "stable_enough_for_first_surrogate": stable_enough,
            "shared_load_stable": shared_stable,
            "conservative_all_modes_stable": conservative_stable,
            "criteria": {
                "shared_min_spearman_mean_at_least": 0.95,
                "shared_min_top5_overlap_mean_at_least": 4.0,
                "shared_min_bottom5_overlap_mean_at_least": 4.0,
                "conservative_min_mode_spearman_mean_at_least": 0.85,
                "conservative_min_top5_overlap_mean_at_least": 3.5,
                "conservative_min_bottom5_overlap_mean_at_least": 3.5,
                "membership_frequency_threshold": stable_threshold,
            },
            "observed": {
                "min_mode_spearman_mean": min_mode_spearman,
                "min_top5_overlap_mean": min_top5_mean,
                "min_bottom5_overlap_mean": min_bottom5_mean,
                "min_shared_spearman_mean": min_shared_spearman,
                "min_shared_top5_overlap_mean": min_shared_top5_mean,
                "min_shared_bottom5_overlap_mean": min_shared_bottom5_mean,
            },
            "note": decision_note,
        },
        "outputs": {
            "trial_csv": str(trial_csv),
            "layout_csv": str(layout_csv),
            "summary_json": str(summary_json),
            "summary_md": str(summary_md),
            "layout_mode_csvs": layout_mode_csvs,
        },
    }
    write_json(summary_json, summary)
    summary_md.write_text(build_markdown(summary), encoding="utf-8")
    print(f"Wrote ranking stability summary JSON to: {summary_json}")
    print(f"Wrote ranking stability summary Markdown to: {summary_md}")


if __name__ == "__main__":
    main()
