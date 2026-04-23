"""
Overnight runner for the layered-shell mini pilot.

This script is intentionally sequential and resume-friendly:
- run layered-shell mini pilot Abaqus jobs
- aggregate responses
- build a surrogate-ready dataset scaffold
- write a morning-friendly summary
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from stress_pipeline_common import utc_now


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_LAYERED_ROOT = SCRIPT_DIR / "stress_pipeline_layered_minipilot_v1"
DEFAULT_BASELINE_AGG = SCRIPT_DIR / "stress_pipeline_ab_pilot_v2_30layouts" / "aggregated_A"


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Run the layered-shell mini pilot overnight.")
    p.add_argument(
        "--layered-root",
        default=str(DEFAULT_LAYERED_ROOT),
        help="Root directory for the layered-shell mini pilot.",
    )
    p.add_argument(
        "--baseline-agg-dir",
        default=str(DEFAULT_BASELINE_AGG),
        help="Baseline equivalent-shell aggregated_A directory for comparison summary.",
    )
    p.add_argument("--cpus", type=int, default=1, help="CPU count for Abaqus jobs.")
    p.add_argument("--solver-timeout-s", type=float, default=1800, help="Solver timeout in seconds.")
    p.add_argument("--post-timeout-s", type=float, default=300, help="Postprocess timeout in seconds.")
    return p


def run_step(name: str, command: list[str]) -> None:
    """Run one subprocess step with progress logging."""
    print(f"[{utc_now()}] START {name}")
    print("  " + " ".join(command))
    subprocess.run(command, check=True, cwd=str(SCRIPT_DIR))
    print(f"[{utc_now()}] DONE  {name}")


def output_exists(path: Path) -> bool:
    """Return whether a target output already exists."""
    return path.exists()


def run_if_missing(name: str, output_path: Path, command: list[str]) -> None:
    """Skip a step when its primary output already exists."""
    if output_exists(output_path):
        print(f"[{utc_now()}] SKIP  {name} -> {output_path}")
        return
    run_step(name, command)


def main() -> None:
    args = make_parser().parse_args()
    py = sys.executable
    layered_root = Path(args.layered_root)
    layered_root.mkdir(parents=True, exist_ok=True)
    (layered_root / "analysis").mkdir(parents=True, exist_ok=True)

    layouts = layered_root / "inputs" / "layouts" / "layouts_layered_minipilot.jsonl"
    loads = layered_root / "inputs" / "load_cases" / "load_cases_layered_minipilot.csv"
    jobs = layered_root / "inputs" / "job_manifest" / "jobs_layered_minipilot.csv"
    runs_root = layered_root / "runs_layered_minipilot"
    aggregated_root = layered_root / "aggregated_layered_minipilot"
    dataset_root = layered_root / "surrogate_dataset_layered_minipilot"
    summary_json = layered_root / "analysis" / "layered_minipilot_summary.json"

    run_step(
        "run_layered_minipilot_batch",
        [
            py,
            str(SCRIPT_DIR / "run_abaqus_batch.py"),
            "--job-manifest",
            str(jobs),
            "--layouts",
            str(layouts),
            "--loads",
            str(loads),
            "--out-root",
            str(runs_root),
            "--material-version",
            "02",
            "--mesh-version",
            "01_layered_minipilot",
            "--mesh-size-mm",
            "5.0",
            "--base-substrate-thickness-mm",
            "0.10",
            "--bend-scale",
            "0.02",
            "--builder-mode",
            "built_in_layered_shell",
            "--cpus",
            str(max(1, args.cpus)),
            "--solver-timeout-s",
            str(args.solver_timeout_s),
            "--post-timeout-s",
            str(args.post_timeout_s),
            "--step-initial-inc",
            "0.02",
            "--step-min-inc",
            "1e-07",
            "--step-max-inc",
            "0.05",
            "--step-stabilize-dissipation",
            "5e-4",
            "--solver-work-root",
            "C:/flexchip_abaqus_work/layered_minipilot_v1",
            "--resume",
        ],
    )

    run_if_missing(
        "aggregate_layered_minipilot",
        aggregated_root / "dataset_build_manifest.json",
        [
            py,
            str(SCRIPT_DIR / "build_stress_dataset.py"),
            "--runs-root",
            str(runs_root),
            "--out-dir",
            str(aggregated_root),
        ],
    )

    run_if_missing(
        "build_layered_surrogate_dataset",
        dataset_root / "manifest.json",
        [
            py,
            str(SCRIPT_DIR / "build_stress_surrogate_dataset.py"),
            "--layouts",
            str(layouts),
            "--loads",
            str(loads),
            "--responses",
            str(aggregated_root / "responses.csv"),
            "--raster-size",
            "64",
            "--split-seed",
            "42",
            "--out-dir",
            str(dataset_root),
        ],
    )

    run_if_missing(
        "summarize_layered_minipilot",
        summary_json,
        [
            py,
            str(SCRIPT_DIR / "summarize_layered_minipilot.py"),
            "--layered-root",
            str(layered_root),
            "--baseline-agg-dir",
            str(Path(args.baseline_agg_dir)),
        ],
    )

    print(f"[{utc_now()}] Layered mini pilot overnight pipeline finished.")


if __name__ == "__main__":
    main()
