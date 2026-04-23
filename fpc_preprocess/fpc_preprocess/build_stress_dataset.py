"""
Scaffold CLI for aggregating per-run stress summaries into dataset tables.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from stress_pipeline_common import DEFAULT_PIPELINE_ROOT, read_json, utc_now, write_csv, write_json


RESPONSE_FIELDS = [
    "job_id",
    "layout_id",
    "load_id",
    "solver_status",
    "runtime_s",
    "mesh_quality_ok",
    "sigma_vm_max_mpa",
    "sigma_vm_p95_mpa",
    "high_stress_area_ratio",
    "sigma_interface_max_mpa",
    "sigma_ic_region_max_mpa",
    "sigma_connector_region_max_mpa",
    "strain_field_name",
    "strain_max_principal_abs",
    "strain_max_principal_p95",
    "high_strain_area_ratio",
    "strain_top_surface_max",
    "strain_bottom_surface_max",
    "strain_ic_region_max",
    "strain_connector_region_max",
    "hotspot_x_mm",
    "hotspot_y_mm",
    "script_version",
]

FAILURE_FIELDS = [
    "job_id",
    "layout_id",
    "load_id",
    "stage",
    "error_code",
    "error_message",
    "retry_count",
    "last_update_time",
]


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Aggregate scaffold stress run outputs.")
    p.add_argument(
        "--runs-root",
        default=str(DEFAULT_PIPELINE_ROOT / "runs"),
        help="Root directory containing per-job run folders.",
    )
    p.add_argument(
        "--out-dir",
        default=str(DEFAULT_PIPELINE_ROOT / "aggregated"),
        help="Directory for aggregated CSV outputs.",
    )
    return p


def main() -> None:
    args = make_parser().parse_args()

    runs_root = Path(args.runs_root)
    out_dir = Path(args.out_dir)

    responses = []
    failures = []
    status_counts: dict[str, int] = {}
    is_scaffold_only = True

    if runs_root.exists():
        for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
            status = read_json(run_dir / "status.json", default={}) or {}
            summary = read_json(run_dir / "response_summary.json", default=None)
            snapshot = read_json(run_dir / "input_snapshot.json", default={}) or {}
            job = snapshot.get("job", {})
            if status.get("is_scaffold_only") is False:
                is_scaffold_only = False

            run_status = status.get("status", "unknown")
            status_counts[run_status] = status_counts.get(run_status, 0) + 1

            if summary is not None:
                if summary.get("is_scaffold_only") is False:
                    is_scaffold_only = False
                responses.append({field: summary.get(field) for field in RESPONSE_FIELDS})

            if run_status.startswith("failed"):
                failures.append(
                    {
                        "job_id": job.get("job_id", run_dir.name),
                        "layout_id": job.get("layout_id"),
                        "load_id": job.get("load_id"),
                        "stage": run_status,
                        "error_code": status.get("error_code", ""),
                        "error_message": status.get("message", ""),
                        "retry_count": status.get("retry_count", 0),
                        "last_update_time": status.get("updated_at", ""),
                    }
                )

    write_csv(out_dir / "responses.csv", RESPONSE_FIELDS, responses)
    write_csv(out_dir / "failures.csv", FAILURE_FIELDS, failures)
    write_json(
        out_dir / "dataset_build_manifest.json",
        {
            "schema_version": "stress_dataset_build_manifest_v1",
            "created_at": utc_now(),
            "runs_root": str(runs_root),
            "responses_count": len(responses),
            "failures_count": len(failures),
            "status_counts": status_counts,
            "is_scaffold_only": is_scaffold_only,
        },
    )

    print(f"Aggregated {len(responses)} response rows into: {out_dir / 'responses.csv'}")


if __name__ == "__main__":
    main()
