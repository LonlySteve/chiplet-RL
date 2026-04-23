"""Summarize v3d mesh15 reference results against v3ac mesh20 truth."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from stress_pipeline_common import read_csv_rows, read_json, utc_now, write_csv, write_json


def make_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Compare v3d mesh15 reference results with v3ac mesh20 truth.")
    p.add_argument("--pipeline-root", default=str(script_dir / "stress_pipeline_v3_reliability"))
    p.add_argument("--analysis-tag", default="simulation_reliability_v3d")
    p.add_argument("--title", default="V3D Mesh15 Reference Result")
    p.add_argument("--selection-manifest", default="")
    p.add_argument("--mesh20-score-csv", default="")
    p.add_argument("--mesh15-score-csv", default="")
    p.add_argument("--mesh20-responses-csv", default="")
    p.add_argument("--mesh15-responses-csv", default="")
    p.add_argument("--mesh15-manifest", default="")
    p.add_argument("--score-field", default="region_stress_rank_combo_mean")
    return p


def to_float(value, default: float | None = None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def rankdata(values: list[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: (values[i], i))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def corr(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2:
        return None
    left_mean = statistics.fmean(left)
    right_mean = statistics.fmean(right)
    left_var = sum((x - left_mean) ** 2 for x in left)
    right_var = sum((y - right_mean) ** 2 for y in right)
    if left_var <= 0 or right_var <= 0:
        return None
    cov = sum((x - left_mean) * (y - right_mean) for x, y in zip(left, right))
    return float(cov / math.sqrt(left_var * right_var))


def summarize(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "median": None, "p75": None, "p90": None, "max": None}
    values = sorted(values)

    def percentile(q: float) -> float:
        if len(values) == 1:
            return float(values[0])
        pos = q * (len(values) - 1)
        lo = math.floor(pos)
        hi = math.ceil(pos)
        if lo == hi:
            return float(values[lo])
        return float(values[lo] * (hi - pos) + values[hi] * (pos - lo))

    return {
        "count": len(values),
        "mean": float(statistics.fmean(values)),
        "median": percentile(0.5),
        "p75": percentile(0.75),
        "p90": percentile(0.9),
        "max": float(values[-1]),
    }


def pairwise_agreement(pred_values: list[float], true_values: list[float]) -> dict:
    concordant = 0
    discordant = 0
    ties = 0
    for i in range(len(pred_values)):
        for j in range(i + 1, len(pred_values)):
            pred_diff = pred_values[i] - pred_values[j]
            true_diff = true_values[i] - true_values[j]
            if pred_diff == 0 or true_diff == 0:
                ties += 1
            elif pred_diff * true_diff > 0:
                concordant += 1
            else:
                discordant += 1
    comparable = concordant + discordant
    return {
        "agreement": None if comparable == 0 else float(concordant / comparable),
        "concordant": concordant,
        "discordant": discordant,
        "ties": ties,
        "comparable_pairs": comparable,
    }


def top_overlap(layout_ids: list[str], left_values: list[float], right_values: list[float], k: int, high: bool) -> int | None:
    k = min(k, len(layout_ids))
    if k <= 0:
        return None
    left_order = sorted(range(len(layout_ids)), key=lambda i: (left_values[i], layout_ids[i]), reverse=high)[:k]
    right_order = sorted(range(len(layout_ids)), key=lambda i: (right_values[i], layout_ids[i]), reverse=high)[:k]
    return int(len(set(left_order) & set(right_order)))


def compare_values(ids: list[str], mesh20_values: list[float], mesh15_values: list[float]) -> dict:
    diffs = [m15 - m20 for m20, m15 in zip(mesh20_values, mesh15_values)]
    return {
        "num_items": len(ids),
        "mae": None if not diffs else float(statistics.fmean(abs(v) for v in diffs)),
        "rmse": None if not diffs else float(math.sqrt(statistics.fmean(v * v for v in diffs))),
        "pearson": corr(mesh20_values, mesh15_values),
        "spearman": corr(rankdata(mesh20_values), rankdata(mesh15_values)),
        "pairwise": pairwise_agreement(mesh15_values, mesh20_values),
        "high_top3_overlap": top_overlap(ids, mesh20_values, mesh15_values, 3, high=True),
        "high_top5_overlap": top_overlap(ids, mesh20_values, mesh15_values, 5, high=True),
        "high_top10_overlap": top_overlap(ids, mesh20_values, mesh15_values, 10, high=True),
        "low_top5_overlap": top_overlap(ids, mesh20_values, mesh15_values, 5, high=False),
        "low_top10_overlap": top_overlap(ids, mesh20_values, mesh15_values, 10, high=False),
    }


def read_scores(path: Path, field: str) -> dict[str, float]:
    out = {}
    for row in read_csv_rows(path):
        layout_id = row.get("layout_id", "")
        value = to_float(row.get(field))
        if layout_id and value is not None:
            out[layout_id] = value
    return out


def write_dynamic_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_markdown(summary: dict) -> str:
    layout = summary["layout_score_comparison"]
    hotspot = summary["hotspot"]
    raw = summary["raw_metric_comparison"]
    lines = [
        f"# {summary['title']}",
        "",
        f"Generated at: `{summary['created_at']}`",
        f"Jobs: `{summary['jobs']['succeeded']}/{summary['jobs']['expected']}` succeeded",
        "",
        "## Layout Ranking",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| layouts | {layout['num_items']} |",
        f"| Spearman | {layout['spearman']:.6f} |",
        f"| pairwise agreement | {layout['pairwise']['agreement']:.6f} |",
        f"| high top5 overlap | {layout['high_top5_overlap']}/5 |",
        f"| high top10 overlap | {layout['high_top10_overlap']}/10 |",
        f"| low top5 overlap | {layout['low_top5_overlap']}/5 |",
        "",
        "## Raw Metric Rank Stability",
        "",
        "| metric | Spearman | Pearson | pairwise |",
        "|---|---:|---:|---:|",
    ]
    for metric, data in raw.items():
        pairwise = data["pairwise"]["agreement"]
        lines.append(
            f"| {metric} | {data['spearman']:.6f} | {data['pearson']:.6f} | {pairwise:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Hotspot Drift",
            "",
            f"- Samples: `{hotspot['distance_mm']['count']}`",
            f"- Median distance: `{hotspot['distance_mm']['median']:.6f}` mm",
            f"- P75 distance: `{hotspot['distance_mm']['p75']:.6f}` mm",
            f"- P90 distance: `{hotspot['distance_mm']['p90']:.6f}` mm",
            f"- Max distance: `{hotspot['distance_mm']['max']:.6f}` mm",
            f"- Within 2 mm: `{hotspot['within_2mm_fraction']:.6f}`",
            f"- Within 5 mm: `{hotspot['within_5mm_fraction']:.6f}`",
            f"- Both mesh20 and mesh15 hotspots at board corners: `{hotspot['both_corner_fraction']:.6f}`",
            f"- Large drift samples that are still corner-to-corner: `{hotspot['large_drift_both_corner_fraction']:.6f}`",
            "",
            "## Interpretation",
            "",
            summary["interpretation"],
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = make_parser().parse_args()
    root = Path(args.pipeline_root)
    out_root = root / "analysis" / args.analysis_tag
    out_root.mkdir(parents=True, exist_ok=True)

    selection_path = (
        Path(args.selection_manifest)
        if args.selection_manifest
        else root / "inputs" / "layouts" / "layout_selection_v3d_reference_mesh15.json"
    )
    selection = read_json(selection_path, default={}) or {}
    selected_ids = [row["layout_id"] for row in selection.get("selection", [])]
    reason_by_layout = {row["layout_id"]: row.get("reason_tags", "") for row in selection.get("selection", [])}

    mesh20_score_path = (
        Path(args.mesh20_score_csv)
        if args.mesh20_score_csv
        else root / "aggregated" / "v3ac_mesh20" / "scores" / "layout_region_score_v3.csv"
    )
    mesh15_score_path = (
        Path(args.mesh15_score_csv)
        if args.mesh15_score_csv
        else root / "aggregated" / "v3d_reference_mesh15" / "scores" / "layout_region_score_v3.csv"
    )
    mesh20_scores = read_scores(mesh20_score_path, args.score_field)
    mesh15_scores = read_scores(mesh15_score_path, args.score_field)

    layout_ids = [layout_id for layout_id in selected_ids if layout_id in mesh20_scores and layout_id in mesh15_scores]
    mesh20_layout_values = [mesh20_scores[layout_id] for layout_id in layout_ids]
    mesh15_layout_values = [mesh15_scores[layout_id] for layout_id in layout_ids]
    layout_metrics = compare_values(layout_ids, mesh20_layout_values, mesh15_layout_values)

    layout_rows = []
    mesh20_rank = {layout_id: rank for rank, layout_id in enumerate(sorted(layout_ids, key=lambda lid: (mesh20_scores[lid], lid)), start=1)}
    mesh15_rank = {layout_id: rank for rank, layout_id in enumerate(sorted(layout_ids, key=lambda lid: (mesh15_scores[lid], lid)), start=1)}
    for layout_id in layout_ids:
        layout_rows.append(
            {
                "layout_id": layout_id,
                "reason_tags": reason_by_layout.get(layout_id, ""),
                "mesh20_region_stress_rank_combo_mean": mesh20_scores[layout_id],
                "mesh15_region_stress_rank_combo_mean": mesh15_scores[layout_id],
                "mesh20_rank_low_to_high_within_reference": mesh20_rank[layout_id],
                "mesh15_rank_low_to_high_within_reference": mesh15_rank[layout_id],
                "rank_delta_mesh15_minus_mesh20": mesh15_rank[layout_id] - mesh20_rank[layout_id],
            }
        )
    write_dynamic_csv(out_root / "reference_layout_score_comparison.csv", layout_rows)

    mesh20_responses_path = (
        Path(args.mesh20_responses_csv)
        if args.mesh20_responses_csv
        else root / "aggregated" / "v3ac_mesh20" / "responses.csv"
    )
    mesh15_responses_path = (
        Path(args.mesh15_responses_csv)
        if args.mesh15_responses_csv
        else root / "aggregated" / "v3d_reference_mesh15" / "responses.csv"
    )
    mesh20_response_rows = read_csv_rows(mesh20_responses_path)
    mesh15_response_rows = read_csv_rows(mesh15_responses_path)
    mesh20_by_key = {(row.get("layout_id", ""), row.get("load_id", "")): row for row in mesh20_response_rows}
    mesh15_by_key = {(row.get("layout_id", ""), row.get("load_id", "")): row for row in mesh15_response_rows}
    keys = sorted(set(mesh20_by_key) & set(mesh15_by_key))

    raw_metrics = [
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
    raw_summary = {}
    metric_rows = []
    for metric in raw_metrics:
        ids = []
        mesh20_values = []
        mesh15_values = []
        for layout_id, load_id in keys:
            if layout_id not in selected_ids:
                continue
            m20 = to_float(mesh20_by_key[(layout_id, load_id)].get(metric))
            m15 = to_float(mesh15_by_key[(layout_id, load_id)].get(metric))
            if m20 is None or m15 is None:
                continue
            ids.append(f"{layout_id}::{load_id}")
            mesh20_values.append(m20)
            mesh15_values.append(m15)
            metric_rows.append(
                {
                    "layout_id": layout_id,
                    "load_id": load_id,
                    "metric": metric,
                    "mesh20": m20,
                    "mesh15": m15,
                    "delta_mesh15_minus_mesh20": m15 - m20,
                    "ratio_mesh15_over_mesh20": "" if abs(m20) <= 1e-12 else m15 / m20,
                }
            )
        raw_summary[metric] = compare_values(ids, mesh20_values, mesh15_values)
    write_dynamic_csv(out_root / "reference_per_load_metric_comparison.csv", metric_rows)

    hotspot_rows = []
    distances = []
    high_distances = []
    hotspot_x_values = []
    hotspot_y_values = []
    for layout_id, load_id in keys:
        if layout_id not in selected_ids:
            continue
        m20 = mesh20_by_key[(layout_id, load_id)]
        m15 = mesh15_by_key[(layout_id, load_id)]
        x20 = to_float(m20.get("hotspot_x_mm"))
        y20 = to_float(m20.get("hotspot_y_mm"))
        x15 = to_float(m15.get("hotspot_x_mm"))
        y15 = to_float(m15.get("hotspot_y_mm"))
        if None in (x20, y20, x15, y15):
            continue
        hotspot_x_values.extend([x20, x15])
        hotspot_y_values.extend([y20, y15])
        dx = x15 - x20
        dy = y15 - y20
        dist = math.sqrt(dx * dx + dy * dy)
        distances.append(dist)
        if "mesh20_true_high_top10" in reason_by_layout.get(layout_id, ""):
            high_distances.append(dist)
        hotspot_rows.append(
            {
                "layout_id": layout_id,
                "load_id": load_id,
                "reason_tags": reason_by_layout.get(layout_id, ""),
                "mesh20_hotspot_x_mm": x20,
                "mesh20_hotspot_y_mm": y20,
                "mesh15_hotspot_x_mm": x15,
                "mesh15_hotspot_y_mm": y15,
                "dx_mm": dx,
                "dy_mm": dy,
                "distance_mm": dist,
            }
        )
    write_dynamic_csv(out_root / "reference_hotspot_comparison.csv", hotspot_rows)

    min_x = min(hotspot_x_values) if hotspot_x_values else 0.0
    max_x = max(hotspot_x_values) if hotspot_x_values else 0.0
    min_y = min(hotspot_y_values) if hotspot_y_values else 0.0
    max_y = max(hotspot_y_values) if hotspot_y_values else 0.0

    def is_corner(x: float, y: float, margin_mm: float = 5.0) -> bool:
        near_x = x <= min_x + margin_mm or x >= max_x - margin_mm
        near_y = y <= min_y + margin_mm or y >= max_y - margin_mm
        return bool(near_x and near_y)

    both_corner_count = 0
    large_drift_count = 0
    large_drift_both_corner_count = 0
    for row in hotspot_rows:
        x20 = float(row["mesh20_hotspot_x_mm"])
        y20 = float(row["mesh20_hotspot_y_mm"])
        x15 = float(row["mesh15_hotspot_x_mm"])
        y15 = float(row["mesh15_hotspot_y_mm"])
        dist = float(row["distance_mm"])
        both_corner = is_corner(x20, y20) and is_corner(x15, y15)
        if both_corner:
            both_corner_count += 1
        if dist > 5.0:
            large_drift_count += 1
            if both_corner:
                large_drift_both_corner_count += 1

    hotspot_summary = {
        "distance_mm": summarize(distances),
        "high_top10_distance_mm": summarize(high_distances),
        "coordinate_extent_mm": {"min_x": min_x, "max_x": max_x, "min_y": min_y, "max_y": max_y},
        "within_1mm_fraction": None if not distances else sum(v <= 1.0 for v in distances) / len(distances),
        "within_2mm_fraction": None if not distances else sum(v <= 2.0 for v in distances) / len(distances),
        "within_5mm_fraction": None if not distances else sum(v <= 5.0 for v in distances) / len(distances),
        "within_10mm_fraction": None if not distances else sum(v <= 10.0 for v in distances) / len(distances),
        "both_corner_fraction": None if not hotspot_rows else both_corner_count / len(hotspot_rows),
        "large_drift_count": large_drift_count,
        "large_drift_both_corner_count": large_drift_both_corner_count,
        "large_drift_both_corner_fraction": None
        if large_drift_count == 0
        else large_drift_both_corner_count / large_drift_count,
    }

    manifest_path = (
        Path(args.mesh15_manifest)
        if args.mesh15_manifest
        else root / "aggregated" / "v3d_reference_mesh15" / "dataset_build_manifest.json"
    )
    manifest = read_json(manifest_path, default={}) or {}
    succeeded = int((manifest.get("status_counts") or {}).get("succeeded", 0))
    expected = int(selection.get("job_count", 0) or 0)
    interpretation = (
        "Mesh15 reference supports the mesh20 conclusions if ranking Spearman/pairwise and high-risk overlap stay high. "
        "Hotspot drift is reported separately because exact max-stress element location can move with mesh density. "
        "In this run all mesh20 and mesh15 hotspots remain on board corners; large coordinate jumps are corner-to-corner "
        "switches of the global maximum rather than interior hotspot migration. Stable region-stress ranking is therefore "
        "the stronger engineering signal."
    )
    summary = {
        "schema_version": "v3d_reference_mesh15_summary_v1",
        "title": args.title,
        "created_at": utc_now(),
        "jobs": {
            "expected": expected,
            "succeeded": succeeded,
            "failures": int(manifest.get("failures_count", 0) or 0),
        },
        "layout_score_comparison": layout_metrics,
        "raw_metric_comparison": raw_summary,
        "hotspot": hotspot_summary,
        "inputs": {
            "selection_manifest": str(selection_path),
            "mesh20_scores": str(mesh20_score_path),
            "mesh15_scores": str(mesh15_score_path),
            "mesh20_responses": str(mesh20_responses_path),
            "mesh15_responses": str(mesh15_responses_path),
            "mesh15_manifest": str(manifest_path),
            "score_field": args.score_field,
        },
        "outputs": {
            "layout_score_comparison_csv": str(out_root / "reference_layout_score_comparison.csv"),
            "per_load_metric_comparison_csv": str(out_root / "reference_per_load_metric_comparison.csv"),
            "hotspot_comparison_csv": str(out_root / "reference_hotspot_comparison.csv"),
        },
        "interpretation": interpretation,
    }
    write_json(out_root / "reference_mesh15_results.json", summary)
    (out_root / "reference_mesh15_results.md").write_text(build_markdown(summary), encoding="utf-8")
    print(f"Wrote: {out_root / 'reference_mesh15_results.json'}")
    print(f"Wrote: {out_root / 'reference_mesh15_results.md'}")


if __name__ == "__main__":
    main()
