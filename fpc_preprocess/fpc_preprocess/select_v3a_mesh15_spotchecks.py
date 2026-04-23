"""Select mesh15 spot-check layouts from v3a mesh20 ranking scores."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from stress_pipeline_common import build_job_id, read_csv_rows, read_jsonl, utc_now, write_csv, write_json, write_jsonl


JOB_FIELDS = ["job_id", "layout_id", "load_id", "material_version", "mesh_version", "status"]


def to_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def write_csv_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_jobs(layouts: list[dict], loads: list[dict], material_version: str, mesh_version: str) -> list[dict]:
    jobs = []
    for layout in layouts:
        for load in loads:
            jobs.append(
                {
                    "job_id": build_job_id(layout.get("layout_id", "layout"), load.get("load_id", "load"), material_version, mesh_version),
                    "layout_id": layout.get("layout_id", ""),
                    "load_id": load.get("load_id", ""),
                    "material_version": material_version,
                    "mesh_version": mesh_version,
                    "status": "queued",
                }
            )
    return jobs


def select_layout_ids(score_rows: list[dict[str, str]], count: int, extra_layout_ids: list[str]) -> tuple[list[str], dict[str, str]]:
    ranked = [
        (row.get("layout_id", ""), to_float(row.get("region_stress_rank_combo_mean")))
        for row in score_rows
        if row.get("layout_id") and to_float(row.get("region_stress_rank_combo_mean")) is not None
    ]
    ranked.sort(key=lambda item: (item[1], item[0]))
    if not ranked:
        raise RuntimeError("No usable region_stress_rank_combo_mean rows found.")

    target = min(count, len(ranked))
    low_count = max(1, target // 3)
    high_count = max(1, target // 3)
    middle_count = max(0, target - low_count - high_count)

    selected: list[str] = []
    reasons: dict[str, str] = {}

    def add(layout_id: str, reason: str) -> None:
        if layout_id and layout_id not in reasons and len(selected) < target:
            selected.append(layout_id)
            reasons[layout_id] = reason

    for layout_id, _score in ranked[:low_count]:
        add(layout_id, "low_risk_bin")
    for layout_id, _score in reversed(ranked[-high_count:]):
        add(layout_id, "high_risk_bin")

    if middle_count:
        candidates = ranked[low_count : max(low_count, len(ranked) - high_count)]
        if candidates:
            for idx in range(middle_count):
                pos = round((idx + 1) * (len(candidates) - 1) / (middle_count + 1)) if middle_count > 1 else len(candidates) // 2
                add(candidates[pos][0], "middle_risk_stratified")

    for layout_id in extra_layout_ids:
        if len(selected) >= target:
            break
        add(layout_id, "extra_requested_or_surrogate_disagreement")

    cursor = 0
    while len(selected) < target and cursor < len(ranked):
        add(ranked[cursor][0], "fill_ranked")
        cursor += 1

    return selected, reasons


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    default_pipeline_root = script_dir / "stress_pipeline_v3_reliability"
    parser = argparse.ArgumentParser(description="Select v3a mesh15 spot-check layouts.")
    parser.add_argument("--pipeline-root", default=str(default_pipeline_root))
    parser.add_argument("--layout-count", type=int, default=18)
    parser.add_argument("--material-version", default="02_layered")
    parser.add_argument("--mesh-version", default="v3_mesh15")
    parser.add_argument("--score-csv", default="")
    parser.add_argument("--layouts", default="")
    parser.add_argument("--loads", default="")
    parser.add_argument("--extra-layout-id", action="append", default=[])
    args = parser.parse_args()

    pipeline_root = Path(args.pipeline_root)
    score_csv = Path(args.score_csv) if args.score_csv else pipeline_root / "aggregated" / "v3a_mesh20" / "scores" / "layout_region_score_v3.csv"
    layouts_path = Path(args.layouts) if args.layouts else pipeline_root / "inputs" / "layouts" / "layouts_v3a_mix150.jsonl"
    loads_path = Path(args.loads) if args.loads else pipeline_root / "inputs" / "load_cases" / "load_cases_v3_smoke6.csv"
    out_layouts_path = pipeline_root / "inputs" / "layouts" / "layouts_v3a_mesh15_spotcheck.jsonl"
    out_jobs_path = pipeline_root / "inputs" / "job_manifest" / "jobs_v3a_mesh15_spotcheck.csv"
    out_selection_path = pipeline_root / "inputs" / "layouts" / "layout_selection_v3a_mesh15_spotcheck.json"

    score_rows = read_csv_rows(score_csv)
    selected_ids, reasons = select_layout_ids(score_rows, args.layout_count, args.extra_layout_id)
    layout_by_id = {row.get("layout_id", ""): row for row in read_jsonl(layouts_path)}
    selected_layouts = [layout_by_id[layout_id] for layout_id in selected_ids if layout_id in layout_by_id]
    loads = read_csv_rows(loads_path)
    jobs = build_jobs(selected_layouts, loads, args.material_version, args.mesh_version)

    score_by_id = {row.get("layout_id", ""): row for row in score_rows}
    selection_rows = []
    for index, layout_id in enumerate(selected_ids, start=1):
        score_row = score_by_id.get(layout_id, {})
        selection_rows.append(
            {
                "selection_index": index,
                "layout_id": layout_id,
                "reason": reasons.get(layout_id, ""),
                "region_stress_rank_combo_mean": score_row.get("region_stress_rank_combo_mean"),
                "region_stress_rank_combo_rank_low_to_high": score_row.get("region_stress_rank_combo_rank_low_to_high"),
                "source_layout_id": layout_by_id.get(layout_id, {}).get("source_layout_id"),
                "source_type": layout_by_id.get(layout_id, {}).get("source_type"),
                "source_file": layout_by_id.get(layout_id, {}).get("source_file"),
            }
        )

    write_jsonl(out_layouts_path, selected_layouts)
    write_csv(out_jobs_path, JOB_FIELDS, jobs)
    write_csv_rows(pipeline_root / "analysis" / "ranking_stability" / "v3a_mesh15_spotcheck_selection.csv", selection_rows)
    write_json(
        out_selection_path,
        {
            "schema_version": "layout_selection_v3a_mesh15_spotcheck_v1",
            "created_at": utc_now(),
            "score_csv": str(score_csv),
            "input_layouts": str(layouts_path),
            "output_layouts": str(out_layouts_path),
            "job_manifest": str(out_jobs_path),
            "layout_count": len(selected_layouts),
            "job_count": len(jobs),
            "mesh_version": args.mesh_version,
            "material_version": args.material_version,
            "selection": selection_rows,
        },
    )
    print(f"Wrote mesh15 spot-check layouts: {out_layouts_path} ({len(selected_layouts)} rows)")
    print(f"Wrote mesh15 spot-check jobs: {out_jobs_path} ({len(jobs)} rows)")


if __name__ == "__main__":
    main()
