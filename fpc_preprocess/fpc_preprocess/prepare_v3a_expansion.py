"""Prepare v3a expanded Abaqus inputs.

The v3a policy is:

- use mesh20 as the practical batch mesh;
- use mesh15 only for selected spot-check/reference layouts;
- keep layout provenance while assigning unique v3a layout IDs.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from stress_pipeline_common import build_job_id, read_csv_rows, read_jsonl, utc_now, write_csv, write_json, write_jsonl


JOB_FIELDS = ["job_id", "layout_id", "load_id", "material_version", "mesh_version", "status"]

SOURCE_FILES = [
    (
        "base_v2plus100",
        Path("stress_pipeline_layered_v2plus_pilot_100layouts_6loads/inputs/layouts/layouts_v2plus100_mix100.jsonl"),
    ),
    (
        "stress_reward_candidate",
        Path("stress_pipeline_v3_reliability/inputs/layouts/layouts_v3_stressaware_w200_s123_raw.jsonl"),
    ),
    (
        "spare_v2plus10",
        Path("stress_pipeline_layered_v2plus_pilot_100layouts_6loads/inputs/layouts/layouts_v2plus100_spare10.jsonl"),
    ),
    (
        "offline_probe_random50",
        Path(
            "stress_pipeline_layered_v2plus_pilot_100layouts_6loads/"
            "analysis/offline_probe_all6_train123split31_vs_train42split11_50x2/"
            "layout_records/random_layouts.jsonl"
        ),
    ),
    (
        "offline_probe_rl2m50",
        Path(
            "stress_pipeline_layered_v2plus_pilot_100layouts_6loads/"
            "analysis/offline_probe_all6_train123split31_vs_train42split11_50x2/"
            "layout_records/rl_2m_layouts.jsonl"
        ),
    ),
    (
        "paired_probe_random50",
        Path("stress_pipeline_layered_v2plus_pilot_30layouts_4loads/analysis/offline_probe_v2plus_paired/layout_records/random_layouts.jsonl"),
    ),
    (
        "paired_probe_rl2m50",
        Path("stress_pipeline_layered_v2plus_pilot_30layouts_4loads/analysis/offline_probe_v2plus_paired/layout_records/rl_2m_layouts.jsonl"),
    ),
]


def placement_key(row: dict) -> str:
    return str(row.get("placement_signature") or row.get("layout_id") or "")


def build_jobs(layouts: list[dict], loads: list[dict], material_version: str, mesh_version: str) -> list[dict]:
    rows = []
    for layout in layouts:
        for load in loads:
            rows.append(
                {
                    "job_id": build_job_id(layout.get("layout_id", "layout"), load.get("load_id", "load"), material_version, mesh_version),
                    "layout_id": layout.get("layout_id", ""),
                    "load_id": load.get("load_id", ""),
                    "material_version": material_version,
                    "mesh_version": mesh_version,
                    "status": "queued",
                }
            )
    return rows


def collect_unique_layouts(script_dir: Path, target_layouts: int) -> tuple[list[dict], list[dict], Counter, list[dict]]:
    selected: list[dict] = []
    selection_manifest: list[dict] = []
    source_counts: Counter = Counter()
    candidate_stats: list[dict] = []
    seen_signatures: set[str] = set()

    for source_label, rel_path in SOURCE_FILES:
        path = script_dir / rel_path
        rows = read_jsonl(path)
        added = 0
        duplicate = 0
        for row in rows:
            key = placement_key(row)
            if not key or key in seen_signatures:
                duplicate += 1
                continue
            if len(selected) >= target_layouts:
                break
            seen_signatures.add(key)
            index = len(selected) + 1
            original_layout_id = row.get("layout_id", "")
            v3a_row = dict(row)
            v3a_row["layout_id"] = f"layout_v3a_{index:06d}"
            v3a_row["source_layout_id"] = original_layout_id
            v3a_row["source_file"] = str(rel_path).replace("\\", "/")
            v3a_row["v3a_selection_index"] = index
            v3a_row["v3a_selection_source"] = source_label
            v3a_row["v3a_selection_reason"] = (
                "base 100-layout pool"
                if source_label == "base_v2plus100"
                else "stress-aware reward candidate"
                if source_label == "stress_reward_candidate"
                else "unique fill layout for v3a expansion"
            )
            selected.append(v3a_row)
            added += 1
            source_counts[str(row.get("source_type") or "unknown")] += 1
            selection_manifest.append(
                {
                    "layout_id": v3a_row["layout_id"],
                    "source_layout_id": original_layout_id,
                    "source_type": row.get("source_type"),
                    "source_file": str(rel_path).replace("\\", "/"),
                    "selection_source": source_label,
                    "selection_index": index,
                    "hpwl_mm": row.get("hpwl_mm"),
                    "placement_signature": row.get("placement_signature"),
                }
            )
        candidate_stats.append(
            {
                "source_label": source_label,
                "path": str(rel_path).replace("\\", "/"),
                "rows_seen": len(rows),
                "rows_added": added,
                "duplicate_signatures_skipped": duplicate,
            }
        )
        if len(selected) >= target_layouts:
            break

    if len(selected) < target_layouts:
        raise RuntimeError(f"Only found {len(selected)} unique layouts, target was {target_layouts}.")
    return selected, selection_manifest, source_counts, candidate_stats


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    default_pipeline_root = script_dir / "stress_pipeline_v3_reliability"

    parser = argparse.ArgumentParser(description="Prepare v3a layout and job manifests.")
    parser.add_argument("--pipeline-root", default=str(default_pipeline_root))
    parser.add_argument("--target-layouts", type=int, default=150)
    parser.add_argument("--material-version", default="02_layered")
    parser.add_argument("--batch-mesh-version", default="v3_mesh20")
    parser.add_argument("--reference-mesh-version", default="v3_mesh15")
    args = parser.parse_args()

    pipeline_root = Path(args.pipeline_root)
    layouts_out = pipeline_root / "inputs" / "layouts" / "layouts_v3a_mix150.jsonl"
    selection_out = pipeline_root / "inputs" / "layouts" / "layout_selection_v3a.json"
    loads_path = pipeline_root / "inputs" / "load_cases" / "load_cases_v3_smoke6.csv"
    mesh20_jobs_path = pipeline_root / "inputs" / "job_manifest" / "jobs_v3a_mesh20.csv"

    layouts, selection_manifest, source_counts, candidate_stats = collect_unique_layouts(script_dir, args.target_layouts)
    loads = read_csv_rows(loads_path)
    mesh20_jobs = build_jobs(layouts, loads, args.material_version, args.batch_mesh_version)

    write_jsonl(layouts_out, layouts)
    write_csv(mesh20_jobs_path, JOB_FIELDS, mesh20_jobs)
    write_json(
        selection_out,
        {
            "schema_version": "layout_selection_v3a_v1",
            "created_at": utc_now(),
            "layout_count": len(layouts),
            "target_layouts": args.target_layouts,
            "source_type_counts": dict(sorted(source_counts.items())),
            "candidate_stats": candidate_stats,
            "selection": selection_manifest,
            "output_layouts": str(layouts_out),
            "load_cases": str(loads_path),
            "mesh20_job_manifest": str(mesh20_jobs_path),
            "mesh20_job_count": len(mesh20_jobs),
            "batch_mesh_version": args.batch_mesh_version,
            "reference_mesh_version": args.reference_mesh_version,
            "material_version": args.material_version,
            "notes": [
                "layout_id values are reassigned to unique v3a IDs.",
                "source_layout_id/source_file preserve provenance.",
                "mesh15 spot-check jobs are selected after mesh20 scores are materialized.",
            ],
        },
    )

    print(f"Wrote v3a layouts: {layouts_out} ({len(layouts)} rows)")
    print(f"Wrote v3a mesh20 jobs: {mesh20_jobs_path} ({len(mesh20_jobs)} rows)")
    print(f"Wrote v3a selection manifest: {selection_out}")


if __name__ == "__main__":
    main()
