"""Prepare the v3g mesh15 reference sanity set.

This reference set checks whether the current high-risk conclusions are mesh20
artifacts by resimulating the most important v3ace layouts at mesh15.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from prepare_v3a_expansion import JOB_FIELDS, build_jobs
from stress_pipeline_common import read_csv_rows, read_jsonl, utc_now, write_csv, write_json, write_jsonl


def make_parser() -> argparse.ArgumentParser:
    script_dir = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Prepare v3g mesh15 reference sanity layouts and jobs.")
    p.add_argument("--pipeline-root", default=str(script_dir / "stress_pipeline_v3_reliability"))
    p.add_argument("--layout-count", type=int, default=36)
    p.add_argument("--material-version", default="02_layered")
    p.add_argument("--reference-mesh-version", default="v3_mesh15")
    return p


def to_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def to_int(value, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def read_score_map(path: Path, field: str) -> dict[str, float]:
    scores = {}
    for row in read_csv_rows(path):
        layout_id = row.get("layout_id", "")
        if layout_id:
            scores[layout_id] = to_float(row.get(field))
    return scores


def read_ranking(path: Path) -> dict[str, dict]:
    rows = {}
    if not path.exists():
        return rows
    for row in read_csv_rows(path):
        layout_id = row.get("layout_id", "")
        if layout_id:
            rows[layout_id] = {
                **row,
                "score_total_mean": to_float(row.get("score_total_mean")),
                "score_total_std": to_float(row.get("score_total_std")),
                "rank_low_to_high": to_int(row.get("rank_low_to_high")),
            }
    return rows


def high_rank(scores: dict[str, float]) -> dict[str, int]:
    ordered = sorted(scores, key=lambda lid: (-scores[lid], lid))
    return {layout_id: rank for rank, layout_id in enumerate(ordered, start=1)}


def main() -> None:
    args = make_parser().parse_args()
    pipeline_root = Path(args.pipeline_root).resolve()
    analysis_dir = pipeline_root / "analysis" / "simulation_reliability_v3g"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    layouts_path = pipeline_root / "inputs" / "layouts" / "layouts_v3ace_mix390.jsonl"
    loads_path = pipeline_root / "inputs" / "load_cases" / "load_cases_v3_smoke6.csv"
    truth_path = pipeline_root / "aggregated" / "v3ace_mesh20" / "scores" / "layout_region_score_v3.csv"
    v3f_path = pipeline_root / "analysis" / "surrogate_v3f_v3ace_high_tail_stability" / "ensemble_mean_ranking.csv"
    v3d_path = pipeline_root / "analysis" / "surrogate_v3d_high_tail_on_v3ace_reference" / "ensemble_mean_ranking.csv"
    blend_path = pipeline_root / "analysis" / "surrogate_v3df_blend50_v3ace_reference" / "ensemble_blend50_ranking.csv"

    layout_by_id = {row.get("layout_id", ""): row for row in read_jsonl(layouts_path)}
    truth = read_score_map(truth_path, "region_stress_rank_combo_mean")
    v3f = read_ranking(v3f_path)
    v3d = read_ranking(v3d_path)
    blend = read_ranking(blend_path)

    true_high_rank = high_rank(truth)
    v3f_scores = {lid: row["score_total_mean"] for lid, row in v3f.items()}
    v3d_scores = {lid: row["score_total_mean"] for lid, row in v3d.items()}
    blend_scores = {lid: row["score_total_mean"] for lid, row in blend.items()}
    v3f_high_rank = high_rank(v3f_scores)
    v3d_high_rank = high_rank(v3d_scores)
    blend_high_rank = high_rank(blend_scores)

    selected: list[str] = []
    reasons: dict[str, list[str]] = {}

    def add(layout_id: str, reason: str) -> None:
        if layout_id not in layout_by_id:
            return
        reasons.setdefault(layout_id, [])
        if reason not in reasons[layout_id]:
            reasons[layout_id].append(reason)
        if layout_id not in selected and len(selected) < args.layout_count:
            selected.append(layout_id)

    true_top10 = sorted(truth, key=lambda lid: (-truth[lid], lid))[:10]
    v3f_top10 = sorted(v3f_scores, key=lambda lid: (-v3f_scores[lid], lid))[:10]
    blend_top10 = sorted(blend_scores, key=lambda lid: (-blend_scores[lid], lid))[:10]
    v3f_misses = [layout_id for layout_id in true_top10 if v3f_high_rank.get(layout_id, 10**9) > 10]

    for layout_id in true_top10:
        add(layout_id, "mesh20_true_high_top10")
    for layout_id in v3f_top10:
        add(layout_id, "v3f_predicted_high_top10")
    for layout_id in blend_top10:
        add(layout_id, "blend_predicted_high_top10")
    for layout_id in v3f_misses:
        add(layout_id, "v3f_true_top10_miss")

    for layout_id in sorted(v3f, key=lambda lid: (-v3f[lid]["score_total_std"], -v3f[lid]["score_total_mean"], lid))[:8]:
        add(layout_id, "v3f_uncertainty_top8")

    disagreement = []
    for layout_id in set(v3f_scores) & set(v3d_scores):
        blend_score = blend_scores.get(layout_id, 0.5 * (v3f_scores[layout_id] + v3d_scores[layout_id]))
        disagreement.append((abs(v3f_scores[layout_id] - v3d_scores[layout_id]), blend_score, layout_id))
    for _delta, _score, layout_id in sorted(disagreement, reverse=True)[:8]:
        add(layout_id, "v3d_v3f_disagreement_top8")

    fill_pool = sorted(truth, key=lambda lid: (-truth[lid], lid))[10:]
    for layout_id in fill_pool:
        if len(selected) >= args.layout_count:
            break
        add(layout_id, "true_high_tail_fill")

    selected = selected[: args.layout_count]
    selected_layouts = [layout_by_id[layout_id] for layout_id in selected]
    jobs = build_jobs(selected_layouts, read_csv_rows(loads_path), args.material_version, args.reference_mesh_version)

    layouts_out = pipeline_root / "inputs" / "layouts" / "layouts_v3g_reference_mesh15.jsonl"
    jobs_out = pipeline_root / "inputs" / "job_manifest" / "jobs_v3g_reference_mesh15.csv"
    selection_out = pipeline_root / "inputs" / "layouts" / "layout_selection_v3g_reference_mesh15.json"
    selection_csv = analysis_dir / "reference_selection_mesh15.csv"

    rows = []
    for index, layout_id in enumerate(selected, start=1):
        rows.append(
            {
                "selection_index": index,
                "layout_id": layout_id,
                "reason_tags": ";".join(reasons.get(layout_id, [])),
                "mesh20_truth_score": truth.get(layout_id, ""),
                "true_high_rank": true_high_rank.get(layout_id, ""),
                "v3f_score_mean": v3f_scores.get(layout_id, ""),
                "v3f_high_rank": v3f_high_rank.get(layout_id, ""),
                "v3d_score_mean": v3d_scores.get(layout_id, ""),
                "v3d_high_rank": v3d_high_rank.get(layout_id, ""),
                "blend_score_mean": blend_scores.get(layout_id, ""),
                "blend_high_rank": blend_high_rank.get(layout_id, ""),
                "source_layout_id": layout_by_id[layout_id].get("source_layout_id", ""),
                "source_type": layout_by_id[layout_id].get("source_type", ""),
                "source_file": layout_by_id[layout_id].get("source_file", ""),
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
            "mesh20_truth_score",
            "true_high_rank",
            "v3f_score_mean",
            "v3f_high_rank",
            "v3d_score_mean",
            "v3d_high_rank",
            "blend_score_mean",
            "blend_high_rank",
            "source_layout_id",
            "source_type",
            "source_file",
        ],
        rows,
    )

    reason_counts = Counter(tag for row in rows for tag in row["reason_tags"].split(";") if tag)
    manifest = {
        "schema_version": "layout_selection_v3g_reference_mesh15_v1",
        "created_at": utc_now(),
        "layout_count": len(selected_layouts),
        "job_count": len(jobs),
        "mesh_version": args.reference_mesh_version,
        "material_version": args.material_version,
        "output_layouts": str(layouts_out),
        "job_manifest": str(jobs_out),
        "selection_csv": str(selection_csv),
        "selection_reason_counts": dict(reason_counts),
        "true_top10": true_top10,
        "v3f_pred_top10": v3f_top10,
        "blend_pred_top10": blend_top10,
        "v3f_true_top10_misses": v3f_misses,
        "selection": rows,
    }
    write_json(selection_out, manifest)

    md_lines = [
        "# V3G Mesh15 Reference Selection",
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
        md_lines.append(f"| {reason} | {count} |")
    md_lines.extend(
        [
            "",
            "## Purpose",
            "",
            "Use this set to verify that the current highest-risk conclusions and v3f misses are not mesh20 artifacts.",
        ]
    )
    (analysis_dir / "reference_selection_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"Wrote v3g mesh15 reference layouts: {layouts_out} ({len(selected_layouts)} rows)")
    print(f"Wrote v3g mesh15 reference jobs: {jobs_out} ({len(jobs)} rows)")
    print(f"Wrote v3g mesh15 reference selection: {selection_out}")


if __name__ == "__main__":
    main()
