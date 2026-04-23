"""Audit v3 mesh20 ranking metrics against mesh15 reference results.

This script is intentionally separate from the mesh-convergence smoke report.
The smoke report answers whether Abaqus and ODB extraction worked. This audit
answers which layout ranking metrics remain most stable when mesh20 is used as
the practical batch mesh and mesh15 is treated as the refined spot-check
reference.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


RAW_FIELDS = [
    "sigma_vm_p95_mpa",
    "strain_max_principal_p95",
    "sigma_interface_max_mpa",
    "sigma_ic_region_max_mpa",
    "sigma_connector_region_max_mpa",
    "strain_ic_region_max",
    "strain_connector_region_max",
    "high_stress_area_ratio",
    "high_strain_area_ratio",
    "sigma_vm_max_mpa",
    "strain_max_principal_abs",
]

RAW_AGGREGATIONS = [
    "mean",
    "median",
    "p75",
    "p95",
    "max",
    "mean_load_percentile",
]

COMPOSITES = {
    "global_p95_rank_combo": {
        "sigma_vm_p95_mpa": 0.50,
        "strain_max_principal_p95": 0.50,
    },
    "global_area_rank_combo": {
        "sigma_vm_p95_mpa": 0.35,
        "strain_max_principal_p95": 0.35,
        "high_stress_area_ratio": 0.15,
        "high_strain_area_ratio": 0.15,
    },
    "region_stress_rank_combo": {
        "sigma_interface_max_mpa": 0.40,
        "sigma_ic_region_max_mpa": 0.30,
        "sigma_connector_region_max_mpa": 0.30,
    },
    "region_strain_rank_combo": {
        "strain_ic_region_max": 0.50,
        "strain_connector_region_max": 0.50,
    },
    "balanced_v3_rank_combo": {
        "sigma_vm_p95_mpa": 0.25,
        "strain_max_principal_p95": 0.25,
        "sigma_interface_max_mpa": 0.20,
        "sigma_ic_region_max_mpa": 0.10,
        "sigma_connector_region_max_mpa": 0.10,
        "strain_ic_region_max": 0.05,
        "strain_connector_region_max": 0.05,
    },
    "interface_global_rank_combo": {
        "sigma_vm_p95_mpa": 0.30,
        "strain_max_principal_p95": 0.30,
        "sigma_interface_max_mpa": 0.40,
    },
}

COMPOSITE_AGGREGATIONS = ["mean", "median", "p75", "max"]

DEGENERATE_FALLBACK_FIELDS = {
    "high_stress_area_ratio",
    "high_strain_area_ratio",
    "sigma_vm_max_mpa",
    "strain_max_principal_abs",
}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8", errors="ignore") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def to_float(value) -> float | None:
    if value in (None, "", "None", "nan"):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def aggregate_values(values: list[float], mode: str) -> float | None:
    if not values:
        return None
    if mode == "mean":
        return mean(values)
    if mode == "median":
        return median(values)
    if mode == "p75":
        return quantile(values, 0.75)
    if mode == "p95":
        return quantile(values, 0.95)
    if mode == "max":
        return max(values)
    raise ValueError(f"Unknown aggregation: {mode}")


def average_ranks(values: dict[str, float]) -> dict[str, float]:
    """Return average ranks, low value = low rank."""
    ordered = sorted(values.items(), key=lambda item: item[1])
    ranks: dict[str, float] = {}
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][1] == ordered[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[ordered[k][0]] = avg_rank
        i = j
    return ranks


def average_percentiles(values: dict[str, float]) -> dict[str, float]:
    ranks = average_ranks(values)
    denom = max(1, len(values) - 1)
    return {key: (rank - 1.0) / denom for key, rank in ranks.items()}


def aggregate_raw_field(rows: list[dict[str, str]], field: str, aggregation: str) -> dict[str, float]:
    if aggregation == "mean_load_percentile":
        per_layout_scores: dict[str, list[float]] = defaultdict(list)
        by_load: dict[str, dict[str, float]] = defaultdict(dict)
        for row in rows:
            value = to_float(row.get(field))
            if value is None:
                continue
            by_load[row.get("load_id", "")][row.get("layout_id", "")] = value
        for load_values in by_load.values():
            percentiles = average_percentiles(load_values)
            for layout_id, percentile in percentiles.items():
                per_layout_scores[layout_id].append(percentile)
        return {
            layout_id: mean(scores)
            for layout_id, scores in per_layout_scores.items()
            if scores
        }

    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = to_float(row.get(field))
        if value is not None:
            grouped[row.get("layout_id", "")].append(value)
    return {
        layout_id: aggregate_values(values, aggregation)
        for layout_id, values in grouped.items()
        if aggregate_values(values, aggregation) is not None
    }


def composite_load_scores(rows: list[dict[str, str]], weights: dict[str, float]) -> dict[str, list[float]]:
    by_load_and_field: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        load_id = row.get("load_id", "")
        layout_id = row.get("layout_id", "")
        for field in weights:
            value = to_float(row.get(field))
            if value is not None:
                by_load_and_field[load_id][field][layout_id] = value

    scores: dict[str, list[float]] = defaultdict(list)
    for field_values in by_load_and_field.values():
        percentiles_by_field = {
            field: average_percentiles(values)
            for field, values in field_values.items()
            if values
        }
        layout_ids = sorted({layout_id for values in percentiles_by_field.values() for layout_id in values})
        for layout_id in layout_ids:
            weighted_sum = 0.0
            used_weight = 0.0
            for field, weight in weights.items():
                percentile = percentiles_by_field.get(field, {}).get(layout_id)
                if percentile is None:
                    continue
                weighted_sum += weight * percentile
                used_weight += weight
            if used_weight > 0.0:
                scores[layout_id].append(weighted_sum / used_weight)
    return scores


def aggregate_composite(rows: list[dict[str, str]], weights: dict[str, float], aggregation: str) -> dict[str, float]:
    per_layout = composite_load_scores(rows, weights)
    return {
        layout_id: aggregate_values(scores, aggregation)
        for layout_id, scores in per_layout.items()
        if aggregate_values(scores, aggregation) is not None
    }


def pearson(a_values: list[float], b_values: list[float]) -> float | None:
    if len(a_values) < 2 or len(a_values) != len(b_values):
        return None
    a_mean = mean(a_values)
    b_mean = mean(b_values)
    a_dev = [value - a_mean for value in a_values]
    b_dev = [value - b_mean for value in b_values]
    denom = math.sqrt(sum(value * value for value in a_dev) * sum(value * value for value in b_dev))
    if denom <= 1e-15:
        return None
    return sum(x * y for x, y in zip(a_dev, b_dev)) / denom


def spearman(a: dict[str, float], b: dict[str, float]) -> float | None:
    keys = sorted(set(a) & set(b))
    if len(keys) < 3:
        return None
    a_ranks = average_ranks({key: a[key] for key in keys})
    b_ranks = average_ranks({key: b[key] for key in keys})
    return pearson([a_ranks[key] for key in keys], [b_ranks[key] for key in keys])


def pairwise_stats(a: dict[str, float], b: dict[str, float]) -> dict[str, object]:
    keys = sorted(set(a) & set(b))
    concordant = 0
    discordant = 0
    ties = 0
    for i, left in enumerate(keys):
        for right in keys[i + 1 :]:
            a_delta = a[left] - a[right]
            b_delta = b[left] - b[right]
            product = a_delta * b_delta
            if abs(a_delta) <= 1e-15 or abs(b_delta) <= 1e-15:
                ties += 1
            elif product > 0:
                concordant += 1
            else:
                discordant += 1
    comparable = concordant + discordant
    agreement = concordant / comparable if comparable else None
    kendall_tau = (concordant - discordant) / comparable if comparable else None
    return {
        "pairs": comparable,
        "pairwise_agreement": agreement,
        "kendall_tau": kendall_tau,
        "discordant_pairs": discordant,
        "tied_pairs": ties,
    }


def ordered_layouts(values: dict[str, float]) -> list[str]:
    return [layout_id for layout_id, _value in sorted(values.items(), key=lambda item: (item[1], item[0]))]


def overlap_fraction(a_items: list[str], b_items: list[str], k: int) -> float | None:
    if len(a_items) < k or len(b_items) < k:
        return None
    return len(set(a_items[:k]) & set(b_items[:k])) / k


def metric_text(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "NA"
    return f"{value:.{digits}f}"


def percent_text(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{100.0 * value:.1f}%"


def stability_score(row: dict[str, object]) -> float:
    if row.get("valid_order_signal") is not True:
        return 0.0
    pieces: list[float] = []
    spearman_value = row.get("spearman_mesh20_vs_mesh15")
    if isinstance(spearman_value, float):
        pieces.append((spearman_value + 1.0) / 2.0)
    for key in ("pairwise_agreement", "low2_overlap", "high2_overlap"):
        value = row.get(key)
        if isinstance(value, float):
            pieces.append(value)
    return mean(pieces) if pieces else 0.0


def evaluate_scores(
    name: str,
    family: str,
    aggregation: str,
    mesh20_scores: dict[str, float],
    mesh15_scores: dict[str, float],
) -> dict[str, object]:
    keys = sorted(set(mesh20_scores) & set(mesh15_scores))
    pairwise = pairwise_stats(mesh20_scores, mesh15_scores)
    mesh20_order = ordered_layouts({key: mesh20_scores[key] for key in keys})
    mesh15_order = ordered_layouts({key: mesh15_scores[key] for key in keys})
    low2 = overlap_fraction(mesh20_order, mesh15_order, 2)
    high2 = overlap_fraction(list(reversed(mesh20_order)), list(reversed(mesh15_order)), 2)
    top1_match = bool(mesh20_order and mesh15_order and mesh20_order[0] == mesh15_order[0])
    high1_match = bool(mesh20_order and mesh15_order and mesh20_order[-1] == mesh15_order[-1])
    spearman_value = spearman(mesh20_scores, mesh15_scores)
    valid_order_signal = (
        spearman_value is not None
        and pairwise["pairwise_agreement"] is not None
        and pairwise["pairs"] >= 3
        and len(set(round(mesh20_scores[key], 12) for key in keys)) >= 3
        and len(set(round(mesh15_scores[key], 12) for key in keys)) >= 3
    )
    row: dict[str, object] = {
        "metric": name,
        "family": family,
        "aggregation": aggregation,
        "n_layouts": len(keys),
        "mesh20_unique_values": len(set(round(mesh20_scores[key], 12) for key in keys)),
        "mesh15_unique_values": len(set(round(mesh15_scores[key], 12) for key in keys)),
        "valid_order_signal": valid_order_signal,
        "spearman_mesh20_vs_mesh15": spearman_value,
        "kendall_tau": pairwise["kendall_tau"],
        "pairwise_agreement": pairwise["pairwise_agreement"],
        "discordant_pairs": pairwise["discordant_pairs"],
        "low2_overlap": low2,
        "high2_overlap": high2,
        "low1_match": top1_match,
        "high1_match": high1_match,
        "mesh20_low_to_high": " > ".join(mesh20_order),
        "mesh15_low_to_high": " > ".join(mesh15_order),
    }
    row["stability_score"] = stability_score(row)
    return row


def build_audit_rows(mesh20_rows: list[dict[str, str]], mesh15_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for field in RAW_FIELDS:
        for aggregation in RAW_AGGREGATIONS:
            rows.append(
                evaluate_scores(
                    field,
                    "raw_field",
                    aggregation,
                    aggregate_raw_field(mesh20_rows, field, aggregation),
                    aggregate_raw_field(mesh15_rows, field, aggregation),
                )
            )
    for name, weights in COMPOSITES.items():
        for aggregation in COMPOSITE_AGGREGATIONS:
            rows.append(
                evaluate_scores(
                    name,
                    "composite_load_percentile",
                    aggregation,
                    aggregate_composite(mesh20_rows, weights, aggregation),
                    aggregate_composite(mesh15_rows, weights, aggregation),
                )
            )
    rows.sort(
        key=lambda row: (
            -float(row["stability_score"]),
            row["family"],
            row["metric"],
            row["aggregation"],
        )
    )
    return rows


def markdown_table(rows: list[dict[str, object]], limit: int) -> list[str]:
    lines = [
        "| metric | family | aggregation | score | spearman | pairwise | low2 | high2 | discordant |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows[:limit]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["metric"]),
                    str(row["family"]),
                    str(row["aggregation"]),
                    metric_text(row.get("stability_score")),
                    metric_text(row.get("spearman_mesh20_vs_mesh15")),
                    percent_text(row.get("pairwise_agreement")),
                    percent_text(row.get("low2_overlap")),
                    percent_text(row.get("high2_overlap")),
                    str(row.get("discordant_pairs")),
                ]
            )
            + " |"
        )
    return lines


def build_report(rows: list[dict[str, object]], csv_path: Path) -> str:
    composite_rows = [row for row in rows if row["family"] == "composite_load_percentile"]
    raw_rows = [
        row
        for row in rows
        if row["family"] == "raw_field"
        and row.get("valid_order_signal") is True
        and row.get("metric") not in DEGENERATE_FALLBACK_FIELDS
    ]
    best_composite = composite_rows[0] if composite_rows else None
    best_raw = raw_rows[0] if raw_rows else None

    lines: list[str] = []
    lines.append("# Phase 4 v3 Ranking Metric Stability Audit")
    lines.append("")
    lines.append("Policy decision for the next batch:")
    lines.append("")
    lines.append("- Use `mesh20` as the practical Abaqus batch candidate.")
    lines.append("- Use `mesh15` as the refined spot-check/reference mesh.")
    lines.append("- Do not rank layouts by single max hotspot metrics; keep max fields for diagnostics and local follow-up.")
    lines.append("- For expanded batches, run mesh15 on a stratified subset selected from low/mid/high mesh20 ranking bins and any surrogate-disagreement cases.")
    lines.append("")
    lines.append("This audit compares layout ranking from `mesh20` against the `mesh15` reference across raw metrics, load aggregations, and load-wise percentile composites.")
    lines.append("Because the smoke has only 5 layouts, Spearman is useful but noisy; pairwise layout-order agreement and top/bottom overlap are reported as companion checks.")
    lines.append("")

    if best_composite:
        lines.append("## Recommended Primary Ranking")
        lines.append("")
        lines.append(
            f"Primary candidate: `{best_composite['metric']}` with `{best_composite['aggregation']}` aggregation."
        )
        lines.append("")
        lines.append(
            "- Stability: "
            f"score={metric_text(best_composite.get('stability_score'))}, "
            f"spearman={metric_text(best_composite.get('spearman_mesh20_vs_mesh15'))}, "
            f"pairwise={percent_text(best_composite.get('pairwise_agreement'))}, "
            f"low2_overlap={percent_text(best_composite.get('low2_overlap'))}, "
            f"high2_overlap={percent_text(best_composite.get('high2_overlap'))}."
        )
        lines.append(f"- mesh20 low-to-high: `{best_composite['mesh20_low_to_high']}`")
        lines.append(f"- mesh15 low-to-high: `{best_composite['mesh15_low_to_high']}`")
        lines.append("")

    if best_raw:
        lines.append("## Best Single-Metric Fallback")
        lines.append("")
        lines.append(
            f"Best raw fallback: `{best_raw['metric']}` with `{best_raw['aggregation']}` aggregation "
            f"(score={metric_text(best_raw.get('stability_score'))}, "
            f"spearman={metric_text(best_raw.get('spearman_mesh20_vs_mesh15'))}, "
            f"pairwise={percent_text(best_raw.get('pairwise_agreement'))})."
        )
        lines.append("")

    degenerate_count = sum(1 for row in rows if row.get("valid_order_signal") is not True)
    if degenerate_count:
        lines.append("## Degenerate Metrics")
        lines.append("")
        lines.append(
            f"{degenerate_count} metric/aggregation candidates had too few distinct layout values or no comparable pairwise ordering signal. "
            "They are retained in the CSV for auditability but are scored as 0 and excluded from fallback recommendations."
        )
        lines.append("")

    lines.append("## Top Stable Candidates")
    lines.append("")
    lines.extend(markdown_table(rows, limit=20))
    lines.append("")

    lines.append("## Composite Candidates Only")
    lines.append("")
    lines.extend(markdown_table(composite_rows, limit=12))
    lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append("- `mean_load_percentile` ranks layouts within each load case first, then averages those per-load percentiles. This reduces sensitivity to load-case magnitude differences.")
    lines.append("- Composite scores use per-load metric percentiles before cross-load aggregation, so stress, strain, and region fields can be combined without unit scaling.")
    lines.append("- Recommended `region_stress_rank_combo` weights: `sigma_interface_max_mpa=0.40`, `sigma_ic_region_max_mpa=0.30`, `sigma_connector_region_max_mpa=0.30`.")
    lines.append("- `max`, `p95`, and region-max fields remain valuable for hotspot triage, but they are less suitable as the sole RL/surrogate ranking target unless spot-check stability improves.")
    lines.append(f"- Full machine-readable audit table: `{csv_path}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    default_root = Path(__file__).resolve().parent / "stress_pipeline_v3_reliability"
    parser = argparse.ArgumentParser(description="Audit mesh20 ranking stability against mesh15.")
    parser.add_argument("--pipeline-root", default=str(default_root))
    parser.add_argument("--out-dir", default="")
    args = parser.parse_args()

    pipeline_root = Path(args.pipeline_root)
    out_dir = Path(args.out_dir) if args.out_dir else pipeline_root / "analysis" / "ranking_stability"
    mesh20_rows = read_csv_rows(pipeline_root / "aggregated" / "smoke_mesh_convergence" / "mesh20" / "responses.csv")
    mesh15_rows = read_csv_rows(pipeline_root / "aggregated" / "smoke_mesh_convergence" / "mesh15" / "responses.csv")
    audit_rows = build_audit_rows(mesh20_rows, mesh15_rows)

    csv_path = out_dir / "ranking_metric_stability_v3.csv"
    report_path = out_dir / "ranking_metric_stability_v3.md"
    write_csv_rows(csv_path, audit_rows)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(build_report(audit_rows, csv_path), encoding="utf-8")
    print(f"Wrote ranking stability CSV: {csv_path}")
    print(f"Wrote ranking stability report: {report_path}")


if __name__ == "__main__":
    main()
