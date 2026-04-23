"""Summarize mesh20 Abaqus sanity results against off-policy surrogate scores."""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path

from stress_pipeline_common import read_csv_rows, read_json, utc_now, write_csv, write_json


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"

OUTPUT_FIELDS = [
    "layout_id",
    "selection_role",
    "source_type",
    "hpwl_mm",
    "balanced_score",
    "high_recall_score",
    "objective_cost",
    "high_recall_filtered",
    "true_score",
    "true_rank_low_to_high",
    "true_percentile",
    "baseline_true_score",
    "delta_true_vs_baseline",
    "beats_baseline_true",
    "sigma_interface_max_mpa_p95",
    "sigma_interface_max_mpa_max",
    "n_loads",
    "n_scored_loads",
    "balanced_score_rank_low_to_high",
    "balanced_score_rank_high_to_low",
    "high_recall_score_rank_low_to_high",
    "high_recall_score_rank_high_to_low",
    "objective_cost_rank_low_to_high",
    "objective_cost_rank_high_to_low",
    "hpwl_mm_rank_low_to_high",
    "hpwl_mm_rank_high_to_low",
]


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pipeline-root", default=str(PIPELINE_ROOT))
    p.add_argument("--analysis-tag", default="rl_offpolicy_v3i_local_perturb_000031")
    p.add_argument("--aggregate-name", default="v3i_local_perturb_mesh20")
    p.add_argument("--experiment-label", default="V3I Local Perturb")
    p.add_argument("--baseline-layout-id", default="layout_rlckpt_ppo30k_s44_000031")
    p.add_argument(
        "--focus-layouts",
        default="layout_rlckpt_ppo30k_s44_000031,layout_perturb_000014,layout_perturb_000215",
        help="Comma-separated layouts to call out in the markdown summary.",
    )
    p.add_argument("--out-prefix", default="abaqus_sanity_vs_surrogate")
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


def parse_csv_list(value: str) -> list[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def rank_rows(rows: list[dict], field: str, low_field: str, high_field: str) -> None:
    ranked_low = sorted(rows, key=lambda row: (to_float(row.get(field), math.inf), row.get("layout_id", "")))
    for rank, row in enumerate(ranked_low, start=1):
        row[low_field] = rank
    ranked_high = sorted(rows, key=lambda row: (-(to_float(row.get(field), -math.inf) or -math.inf), row.get("layout_id", "")))
    for rank, row in enumerate(ranked_high, start=1):
        row[high_field] = rank


def average_ranks(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg
        i = j
    return ranks


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    x_dev = [x - x_mean for x in xs]
    y_dev = [y - y_mean for y in ys]
    denom = math.sqrt(sum(x * x for x in x_dev) * sum(y * y for y in y_dev))
    if denom <= 0.0:
        return None
    return sum(x * y for x, y in zip(x_dev, y_dev)) / denom


def spearman(rows: list[dict], pred_field: str, true_field: str = "true_score") -> float | None:
    pairs = [
        (pred, true)
        for row in rows
        if (pred := to_float(row.get(pred_field))) is not None and (true := to_float(row.get(true_field))) is not None
    ]
    if len(pairs) < 2:
        return None
    pred_ranks = average_ranks([item[0] for item in pairs])
    true_ranks = average_ranks([item[1] for item in pairs])
    return pearson(pred_ranks, true_ranks)


def pairwise_agreement(rows: list[dict], pred_field: str, true_field: str = "true_score") -> float | None:
    comparable = [
        row
        for row in rows
        if to_float(row.get(pred_field)) is not None and to_float(row.get(true_field)) is not None
    ]
    total = 0
    agree = 0
    for i, left in enumerate(comparable):
        for right in comparable[i + 1 :]:
            pred_delta = (to_float(left.get(pred_field)) or 0.0) - (to_float(right.get(pred_field)) or 0.0)
            true_delta = (to_float(left.get(true_field)) or 0.0) - (to_float(right.get(true_field)) or 0.0)
            if pred_delta == 0.0 or true_delta == 0.0:
                continue
            total += 1
            if (pred_delta > 0.0) == (true_delta > 0.0):
                agree += 1
    return (agree / total) if total else None


def top_overlap(rows: list[dict], pred_field: str, k: int, high: bool) -> int:
    true_rows = sorted(rows, key=lambda row: (to_float(row.get("true_score"), -math.inf), row.get("layout_id", "")), reverse=high)
    pred_rows = sorted(rows, key=lambda row: (to_float(row.get(pred_field), -math.inf), row.get("layout_id", "")), reverse=high)
    true_ids = {row["layout_id"] for row in true_rows[:k]}
    pred_ids = {row["layout_id"] for row in pred_rows[:k]}
    return len(true_ids & pred_ids)


def filtered_true_high_count(rows: list[dict], k: int) -> int:
    true_high = sorted(rows, key=lambda row: (to_float(row.get("true_score"), -math.inf), row.get("layout_id", "")), reverse=True)[:k]
    return sum(1 for row in true_high if to_bool(row.get("high_recall_filtered")))


def summarize_group(rows: list[dict], key: str) -> list[dict]:
    buckets: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = to_float(row.get("true_score"))
        if value is not None:
            buckets[str(row.get(key, ""))].append(value)
    output = []
    for name, values in sorted(buckets.items()):
        output.append(
            {
                "name": name,
                "count": len(values),
                "min": min(values),
                "mean": sum(values) / len(values),
                "max": max(values),
            }
        )
    return output


def fmt(value, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def markdown_table(rows: list[dict], columns: list[tuple[str, str]]) -> list[str]:
    lines = []
    lines.append("| " + " | ".join(label for label, _field in columns) + " |")
    lines.append("|" + "|".join("---" for _ in columns) + "|")
    for row in rows:
        cells = []
        for _label, field in columns:
            value = row.get(field, "")
            if field == "layout_id" and value:
                value = f"`{value}`"
            elif isinstance(value, float):
                value = fmt(value)
            cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def render_summary(summary: dict, rows: list[dict]) -> str:
    baseline = summary["baseline"]
    rank1 = summary["rank1_candidate"]
    true_best = summary["true_best_candidate"]
    experiment_label = summary.get("experiment_label", "V3I Local Perturb")
    lines = [
        f"# {experiment_label} Mesh20 Abaqus Sanity",
        "",
        f"Generated at: `{summary['created_at']}`",
        "",
        f"Layouts: `{summary['layout_count']}` = {summary['responses_count']} jobs / {summary['loads_per_layout']} loads.",
        f"Failures: `{summary['failures_count']}`.",
        "",
        "## Metrics",
        "",
        "| metric | value |",
        "|---|---:|",
    ]
    for name, value in summary["metrics"].items():
        lines.append(f"| {name} | {value} |")

    lines.extend(
        [
            "",
            "## Baseline Check",
            "",
            f"- Current primary: `{baseline['layout_id']}` true rank/score = `{baseline['true_rank_low_to_high']}/{summary['layout_count']}` / `{fmt(baseline['true_score'])}`.",
            f"- Candidates beating primary in mesh20 truth: `{summary['num_beating_baseline']}`.",
            f"- Other candidates tying primary in mesh20 truth: `{summary['num_tying_baseline']}`.",
        ]
    )
    if summary["beating_baseline"]:
        lines.append(
            "- Best beating candidate: "
            f"`{summary['beating_baseline'][0]['layout_id']}` true={fmt(summary['beating_baseline'][0]['true_score'])}, "
            f"delta={fmt(summary['beating_baseline'][0]['delta_true_vs_baseline'])}."
        )
    else:
        lines.append(f"- No exported {experiment_label} candidate beat the current primary under mesh20 truth.")
    if summary["tying_baseline"]:
        tie_names = ", ".join(f"`{row['layout_id']}`" for row in summary["tying_baseline"][:5])
        lines.append(f"- Primary-score ties: {tie_names}.")

    lines.extend(
        [
            "",
            "## Rank1 Candidate",
            "",
            f"- `{rank1['layout_id']}` role=`{rank1['selection_role']}` source=`{rank1['source_type']}`",
            f"- surrogate objective rank: `{rank1['objective_cost_rank_low_to_high']}/{summary['layout_count']}`; mesh20 true low-risk rank: `{rank1['true_rank_low_to_high']}/{summary['layout_count']}`",
            f"- true_score={fmt(rank1['true_score'])}; balanced={fmt(rank1['balanced_score'])}; high_recall={fmt(rank1['high_recall_score'])}; objective={fmt(rank1['objective_cost'])}; hpwl={fmt(rank1['hpwl_mm'], 3)}",
            "",
            "## Best Mesh20 Score Candidate",
            "",
            f"- `{true_best['layout_id']}` role=`{true_best['selection_role']}` source=`{true_best['source_type']}`",
            f"- true_score={fmt(true_best['true_score'])}; balanced={fmt(true_best['balanced_score'])}; high_recall={fmt(true_best['high_recall_score'])}; objective={fmt(true_best['objective_cost'])}; hpwl={fmt(true_best['hpwl_mm'], 3)}",
        ]
    )

    focus_rows = summary["focus_rows"]
    if focus_rows:
        lines.extend(["", "## Focus Layouts", ""])
        lines.extend(
            markdown_table(
                focus_rows,
                [
                    ("layout_id", "layout_id"),
                    ("role", "selection_role"),
                    ("true rank", "true_rank_low_to_high"),
                    ("true", "true_score"),
                    ("delta vs primary", "delta_true_vs_baseline"),
                    ("hpwl", "hpwl_mm"),
                    ("balanced", "balanced_score"),
                    ("objective", "objective_cost"),
                ],
            )
        )

    lines.extend(["", "## Selection Counts", "", "| group | count |", "|---|---:|"])
    for role, count in summary["role_counts"].items():
        lines.append(f"| role={role} | {count} |")
    for source, count in summary["source_counts"].items():
        lines.append(f"| source={source} | {count} |")

    for label, group_rows in (("True Score By Role", summary["true_score_by_role"]), ("True Score By Source", summary["true_score_by_source"])):
        lines.extend(["", f"## {label}", "", "| group | count | min | mean | max |", "|---|---:|---:|---:|---:|"])
        for row in group_rows:
            lines.append(f"| {row['name']} | {row['count']} | {fmt(row['min'])} | {fmt(row['mean'])} | {fmt(row['max'])} |")

    lines.extend(["", "## True Low-Risk Ranking", ""])
    for row in rows[:12]:
        lines.append(
            f"- `{row['layout_id']}` role=`{row['selection_role']}` source=`{row['source_type']}` "
            f"true={fmt(row['true_score'])} balanced={fmt(row['balanced_score'])} "
            f"high_recall={fmt(row['high_recall_score'])} objective={fmt(row['objective_cost'])} "
            f"hpwl={fmt(row['hpwl_mm'], 3)}"
        )

    lines.extend(["", "## True High-Risk Ranking", ""])
    for row in sorted(rows, key=lambda item: (to_float(item.get("true_score"), -math.inf), item.get("layout_id", "")), reverse=True)[:12]:
        lines.append(
            f"- `{row['layout_id']}` role=`{row['selection_role']}` source=`{row['source_type']}` "
            f"true={fmt(row['true_score'])} balanced={fmt(row['balanced_score'])} "
            f"high_recall={fmt(row['high_recall_score'])} filtered={row['high_recall_filtered']}"
        )

    lines.extend(["", "## Interpretation", ""])
    if summary["num_beating_baseline"] > 0:
        lines.append(f"- At least one {experiment_label} candidate beat the current mesh15-confirmed primary under mesh20 truth.")
        lines.append("- A small mesh15 reference sanity check is recommended before changing the final primary candidate.")
    else:
        lines.append(f"- The {experiment_label} sanity set did not beat the current mesh15-confirmed primary under mesh20 truth.")
        lines.append("- This round does not justify a new mesh15 reference run unless a non-stress Pareto tradeoff is needed.")
    lines.append("- Surrogate/off-policy remains useful for candidate generation and risk filtering, but low-risk top ordering still needs Abaqus-backed truth.")

    return "\n".join(lines) + "\n"


def main() -> None:
    args = make_parser().parse_args()
    pipeline_root = Path(args.pipeline_root).resolve()
    analysis_dir = pipeline_root / "analysis" / args.analysis_tag
    aggregate_dir = pipeline_root / "aggregated" / args.aggregate_name
    selection_path = analysis_dir / "abaqus_sanity_selection.csv"
    scores_path = aggregate_dir / "scores" / "layout_region_score_v3.csv"
    manifest_path = aggregate_dir / "dataset_build_manifest.json"
    failures_path = aggregate_dir / "failures.csv"
    responses_path = aggregate_dir / "responses.csv"

    selection_rows = read_csv_rows(selection_path)
    score_rows = read_csv_rows(scores_path)
    if not selection_rows:
        raise FileNotFoundError(selection_path)
    if not score_rows:
        raise FileNotFoundError(scores_path)

    selected_by_id = {row.get("layout_id", ""): row for row in selection_rows}
    scores_by_id = {row.get("layout_id", ""): row for row in score_rows}
    rows = []
    for layout_id, score in scores_by_id.items():
        selected = selected_by_id.get(layout_id, {})
        row = {
            "layout_id": layout_id,
            "selection_role": selected.get("selection_role", ""),
            "source_type": selected.get("source_type", ""),
            "hpwl_mm": to_float(selected.get("hpwl_mm")),
            "balanced_score": to_float(selected.get("balanced_score")),
            "high_recall_score": to_float(selected.get("high_recall_score")),
            "objective_cost": to_float(selected.get("objective_cost")),
            "high_recall_filtered": str(to_bool(selected.get("high_recall_filtered"))),
            "true_score": to_float(score.get("region_stress_rank_combo_mean")),
            "true_rank_low_to_high": int(to_float(score.get("region_stress_rank_combo_rank_low_to_high"), 0) or 0),
            "true_percentile": to_float(score.get("region_stress_rank_combo_layout_percentile")),
            "sigma_interface_max_mpa_p95": to_float(score.get("sigma_interface_max_mpa_p95")),
            "sigma_interface_max_mpa_max": to_float(score.get("sigma_interface_max_mpa_max")),
            "n_loads": int(to_float(score.get("n_loads"), 0) or 0),
            "n_scored_loads": int(to_float(score.get("n_scored_loads"), 0) or 0),
        }
        rows.append(row)

    rows.sort(key=lambda row: (to_float(row.get("true_score"), math.inf), row.get("layout_id", "")))
    for rank, row in enumerate(rows, start=1):
        row["true_rank_low_to_high"] = rank
        row["true_percentile"] = (rank - 1) / max(1, len(rows) - 1)

    for field, low, high in [
        ("balanced_score", "balanced_score_rank_low_to_high", "balanced_score_rank_high_to_low"),
        ("high_recall_score", "high_recall_score_rank_low_to_high", "high_recall_score_rank_high_to_low"),
        ("objective_cost", "objective_cost_rank_low_to_high", "objective_cost_rank_high_to_low"),
        ("hpwl_mm", "hpwl_mm_rank_low_to_high", "hpwl_mm_rank_high_to_low"),
    ]:
        rank_rows(rows, field, low, high)

    rows_by_id = {row["layout_id"]: row for row in rows}
    baseline = rows_by_id.get(args.baseline_layout_id)
    if baseline is None:
        raise KeyError(f"Baseline layout not present in scored rows: {args.baseline_layout_id}")
    baseline_score = to_float(baseline.get("true_score"))
    for row in rows:
        delta = None if baseline_score is None or to_float(row.get("true_score")) is None else to_float(row.get("true_score")) - baseline_score
        row["baseline_true_score"] = baseline_score
        row["delta_true_vs_baseline"] = delta
        row["beats_baseline_true"] = str(delta is not None and delta < -1e-12)

    rank1 = sorted(rows, key=lambda row: (to_float(row.get("objective_cost"), math.inf), row.get("layout_id", "")))[0]
    true_best = rows[0]
    beating = [row for row in rows if to_bool(row.get("beats_baseline_true"))]
    tying = [
        row
        for row in rows
        if row["layout_id"] != args.baseline_layout_id
        and to_float(row.get("delta_true_vs_baseline")) is not None
        and abs(to_float(row.get("delta_true_vs_baseline")) or 0.0) <= 1e-12
    ]
    metrics = {
        "balanced vs true Spearman": fmt(spearman(rows, "balanced_score")),
        "high-recall vs true Spearman": fmt(spearman(rows, "high_recall_score")),
        "objective vs true Spearman": fmt(spearman(rows, "objective_cost")),
        "HPWL vs true Spearman": fmt(spearman(rows, "hpwl_mm")),
        "balanced vs true pairwise": fmt(pairwise_agreement(rows, "balanced_score")),
        "high-recall vs true pairwise": fmt(pairwise_agreement(rows, "high_recall_score")),
        "objective vs true pairwise": fmt(pairwise_agreement(rows, "objective_cost")),
        "balanced high top5/top10 overlap": f"{top_overlap(rows, 'balanced_score', 5, high=True)}/5 / {top_overlap(rows, 'balanced_score', 10, high=True)}/10",
        "high-recall high top5/top10 overlap": f"{top_overlap(rows, 'high_recall_score', 5, high=True)}/5 / {top_overlap(rows, 'high_recall_score', 10, high=True)}/10",
        "balanced low top5/top10 overlap": f"{top_overlap(rows, 'balanced_score', 5, high=False)}/5 / {top_overlap(rows, 'balanced_score', 10, high=False)}/10",
        "objective low top5/top10 overlap": f"{top_overlap(rows, 'objective_cost', 5, high=False)}/5 / {top_overlap(rows, 'objective_cost', 10, high=False)}/10",
        "filtered true-high top5/top10 count": f"{filtered_true_high_count(rows, 5)}/5 / {filtered_true_high_count(rows, 10)}/10",
    }

    manifest = read_json(manifest_path, default={}) or {}
    failures_count = len(read_csv_rows(failures_path)) if failures_path.exists() else int(manifest.get("failures_count") or 0)
    responses_count = len(read_csv_rows(responses_path)) if responses_path.exists() else int(manifest.get("responses_count") or 0)
    loads_per_layout = int(round(responses_count / len(rows))) if rows else 0
    focus_rows = [rows_by_id[item] for item in parse_csv_list(args.focus_layouts) if item in rows_by_id]
    summary = {
        "schema_version": "v3hb_mesh20_sanity_summary_v1",
        "created_at": utc_now(),
        "experiment_label": args.experiment_label,
        "analysis_tag": args.analysis_tag,
        "aggregate_name": args.aggregate_name,
        "selection_csv": str(selection_path),
        "scores_csv": str(scores_path),
        "manifest": str(manifest_path),
        "layout_count": len(rows),
        "responses_count": responses_count,
        "failures_count": failures_count,
        "loads_per_layout": loads_per_layout,
        "baseline": baseline,
        "num_beating_baseline": len(beating),
        "beating_baseline": beating[:10],
        "num_tying_baseline": len(tying),
        "tying_baseline": tying[:10],
        "rank1_candidate": rank1,
        "true_best_candidate": true_best,
        "focus_rows": focus_rows,
        "metrics": metrics,
        "role_counts": dict(sorted(Counter(row.get("selection_role", "") for row in rows).items())),
        "source_counts": dict(sorted(Counter(row.get("source_type", "") for row in rows).items())),
        "true_score_by_role": summarize_group(rows, "selection_role"),
        "true_score_by_source": summarize_group(rows, "source_type"),
    }

    csv_path = analysis_dir / f"{args.out_prefix}.csv"
    json_path = analysis_dir / f"{args.out_prefix}_summary.json"
    md_path = analysis_dir / f"{args.out_prefix}_summary.md"
    write_csv(csv_path, OUTPUT_FIELDS, rows)
    write_json(json_path, summary)
    md_path.write_text(render_summary(summary, rows), encoding="utf-8")
    print(f"Wrote comparison CSV: {csv_path}")
    print(f"Wrote summary JSON: {json_path}")
    print(f"Wrote summary MD: {md_path}")


if __name__ == "__main__":
    main()
