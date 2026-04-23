"""
Overnight runner for the FlexChip Phase 4 A/B small pilot.

This script is intentionally sequential and resume-friendly:
- aggregate A
- run B
- aggregate B
- build surrogate datasets A/B
- train joint surrogate A/B for seed 42
- export bundles
- generate rankings
- write a morning summary

Use --with-second-seed to also run seed 123 after the main pass.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from stress_pipeline_common import utc_now


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PILOT_ROOT = SCRIPT_DIR / "stress_pipeline_ab_pilot_v1"


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Run the A/B small pilot overnight pipeline.")
    p.add_argument(
        "--pilot-root",
        default=str(DEFAULT_PILOT_ROOT),
        help="Root directory for the A/B pilot outputs.",
    )
    p.add_argument("--seed", type=int, default=42, help="Primary seed to train and summarize.")
    p.add_argument(
        "--with-second-seed",
        action="store_true",
        help="Also run the same training/ranking pass with seed 123.",
    )
    p.add_argument("--epochs", type=int, default=120, help="Training epoch count.")
    p.add_argument("--batch-size", type=int, default=16, help="Training batch size.")
    p.add_argument("--device", default="cpu", help="Training device label.")
    p.add_argument(
        "--val-layouts",
        type=int,
        default=2,
        help="Requested validation layout count for the small-pilot surrogate retrain.",
    )
    p.add_argument(
        "--test-layouts",
        type=int,
        default=2,
        help="Requested test layout count for the small-pilot surrogate retrain.",
    )
    p.add_argument(
        "--min-train-layouts",
        type=int,
        default=6,
        help="Minimum train layout target passed to grouped split rebuilding.",
    )
    return p


def run_step(name: str, command: list[str], env: dict[str, str] | None = None) -> None:
    """Run one subprocess step with simple progress output."""
    print(f"[{utc_now()}] START {name}")
    print("  " + " ".join(command))
    subprocess.run(command, check=True, cwd=str(SCRIPT_DIR), env=env)
    print(f"[{utc_now()}] DONE  {name}")


def output_exists(path: Path) -> bool:
    """Return whether a target output already exists."""
    return path.exists()


def run_if_missing(name: str, output_path: Path, command: list[str], env: dict[str, str] | None = None) -> None:
    """Skip a step when its primary output already exists."""
    if output_exists(output_path):
        print(f"[{utc_now()}] SKIP  {name} -> {output_path}")
        return
    run_step(name, command, env=env)


def build_paths(pilot_root: Path, seed: int) -> dict[str, Path]:
    """Build the path table for one seed."""
    return {
        "layouts_mix": pilot_root / "inputs" / "layouts" / "layouts_ab_mix.jsonl",
        "loads": pilot_root / "inputs" / "load_cases" / "load_cases_ab.csv",
        "jobs_b": pilot_root / "inputs" / "job_manifest" / "jobs_B.csv",
        "runs_a": pilot_root / "runs_A_baseline",
        "runs_b": pilot_root / "runs_B_refined",
        "agg_a": pilot_root / "aggregated_A",
        "agg_b": pilot_root / "aggregated_B",
        "dataset_a": pilot_root / "surrogate_dataset_A",
        "dataset_b": pilot_root / "surrogate_dataset_B",
        "model_a": pilot_root / "models" / f"stress_surrogate_ab_A_seed{seed}",
        "model_b": pilot_root / "models" / f"stress_surrogate_ab_B_seed{seed}",
        "bundle_a": pilot_root / "bundles" / f"stress_surrogate_ab_A_seed{seed}_bundle",
        "bundle_b": pilot_root / "bundles" / f"stress_surrogate_ab_B_seed{seed}_bundle",
        "ranking_a": pilot_root / "analysis" / f"ranking_ab_A_seed{seed}.csv",
        "ranking_b": pilot_root / "analysis" / f"ranking_ab_B_seed{seed}.csv",
        "summary_json": pilot_root / "analysis" / f"ab_pilot_summary_seed{seed}.json",
    }


def run_seed_pipeline(args, pilot_root: Path, seed: int) -> None:
    """Run the training/bundle/ranking/summary portion for one seed."""
    py = sys.executable
    paths = build_paths(pilot_root, seed)
    train_env = os.environ.copy()
    train_env["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    run_if_missing(
        f"train_A_seed{seed}",
        paths["model_a"] / "metrics_val.json",
        [
            py,
            str(SCRIPT_DIR / "train_stress_surrogate.py"),
            "--dataset-dir",
            str(paths["dataset_a"]),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--device",
            args.device,
            "--split-mode",
            "auto",
            "--val-layouts",
            str(args.val_layouts),
            "--test-layouts",
            str(args.test_layouts),
            "--min-train-layouts",
            str(args.min_train_layouts),
            "--ranking-loss-weight",
            "1.0",
            "--regression-loss-weight",
            "1.0",
            "--hotspot-loss-weight",
            "0.15",
            "--ranking-gap-floor",
            "5e-4",
            "--seed",
            str(seed),
            "--out-dir",
            str(paths["model_a"]),
        ],
        env=train_env,
    )
    run_if_missing(
        f"train_B_seed{seed}",
        paths["model_b"] / "metrics_val.json",
        [
            py,
            str(SCRIPT_DIR / "train_stress_surrogate.py"),
            "--dataset-dir",
            str(paths["dataset_b"]),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--device",
            args.device,
            "--split-mode",
            "auto",
            "--val-layouts",
            str(args.val_layouts),
            "--test-layouts",
            str(args.test_layouts),
            "--min-train-layouts",
            str(args.min_train_layouts),
            "--ranking-loss-weight",
            "1.0",
            "--regression-loss-weight",
            "1.0",
            "--hotspot-loss-weight",
            "0.15",
            "--ranking-gap-floor",
            "5e-4",
            "--seed",
            str(seed),
            "--out-dir",
            str(paths["model_b"]),
        ],
        env=train_env,
    )

    run_if_missing(
        f"bundle_A_seed{seed}",
        paths["bundle_a"] / "bundle_manifest.json",
        [
            py,
            str(SCRIPT_DIR / "export_stress_surrogate_bundle.py"),
            "--model-dir",
            str(paths["model_a"]),
            "--dataset-dir",
            str(paths["dataset_a"]),
            "--out-dir",
            str(paths["bundle_a"]),
        ],
    )
    run_if_missing(
        f"bundle_B_seed{seed}",
        paths["bundle_b"] / "bundle_manifest.json",
        [
            py,
            str(SCRIPT_DIR / "export_stress_surrogate_bundle.py"),
            "--model-dir",
            str(paths["model_b"]),
            "--dataset-dir",
            str(paths["dataset_b"]),
            "--out-dir",
            str(paths["bundle_b"]),
        ],
    )

    run_if_missing(
        f"ranking_A_seed{seed}",
        paths["ranking_a"],
        [
            py,
            str(SCRIPT_DIR / "rank_layouts_by_stress.py"),
            "--bundle-dir",
            str(paths["bundle_a"]),
            "--layouts",
            str(paths["layouts_mix"]),
            "--loads",
            str(paths["loads"]),
            "--out",
            str(paths["ranking_a"]),
        ],
        env=train_env,
    )
    run_if_missing(
        f"ranking_B_seed{seed}",
        paths["ranking_b"],
        [
            py,
            str(SCRIPT_DIR / "rank_layouts_by_stress.py"),
            "--bundle-dir",
            str(paths["bundle_b"]),
            "--layouts",
            str(paths["layouts_mix"]),
            "--loads",
            str(paths["loads"]),
            "--out",
            str(paths["ranking_b"]),
        ],
        env=train_env,
    )

    run_step(
        f"summary_seed{seed}",
        [
            py,
            str(SCRIPT_DIR / "summarize_ab_pilot.py"),
            "--pilot-root",
            str(pilot_root),
            "--seed",
            str(seed),
        ],
    )


def main() -> None:
    args = make_parser().parse_args()
    pilot_root = Path(args.pilot_root)
    pilot_root.mkdir(parents=True, exist_ok=True)
    (pilot_root / "analysis").mkdir(parents=True, exist_ok=True)

    py = sys.executable
    paths = build_paths(pilot_root, args.seed)

    run_if_missing(
        "aggregate_A",
        paths["agg_a"] / "dataset_build_manifest.json",
        [
            py,
            str(SCRIPT_DIR / "build_stress_dataset.py"),
            "--runs-root",
            str(paths["runs_a"]),
            "--out-dir",
            str(paths["agg_a"]),
        ],
    )
    run_if_missing(
        "run_B_batch",
        paths["runs_b"] / "job_layout_random_000001__load_typ_001__m01__g02_refined" / "status.json",
        [
            py,
            str(SCRIPT_DIR / "run_abaqus_batch.py"),
            "--job-manifest",
            str(paths["jobs_b"]),
            "--layouts",
            str(paths["layouts_mix"]),
            "--loads",
            str(paths["loads"]),
            "--out-root",
            str(paths["runs_b"]),
            "--material-version",
            "01",
            "--mesh-version",
            "02_refined",
            "--mesh-size-mm",
            "2.0",
            "--base-substrate-thickness-mm",
            "0.10",
            "--bend-scale",
            "0.02",
            "--builder-mode",
            "built_in_shell",
            "--cpus",
            "1",
            "--solver-timeout-s",
            "1800",
            "--post-timeout-s",
            "300",
            "--solver-work-root",
            "C:/flexchip_abaqus_work/ab_pilot_B",
            "--resume",
        ],
    )
    run_if_missing(
        "aggregate_B",
        paths["agg_b"] / "dataset_build_manifest.json",
        [
            py,
            str(SCRIPT_DIR / "build_stress_dataset.py"),
            "--runs-root",
            str(paths["runs_b"]),
            "--out-dir",
            str(paths["agg_b"]),
        ],
    )
    run_if_missing(
        "dataset_A",
        paths["dataset_a"] / "manifest.json",
        [
            py,
            str(SCRIPT_DIR / "build_stress_surrogate_dataset.py"),
            "--layouts",
            str(paths["layouts_mix"]),
            "--loads",
            str(paths["loads"]),
            "--responses",
            str(paths["agg_a"] / "responses.csv"),
            "--raster-size",
            "64",
            "--split-seed",
            "42",
            "--out-dir",
            str(paths["dataset_a"]),
        ],
    )
    run_if_missing(
        "dataset_B",
        paths["dataset_b"] / "manifest.json",
        [
            py,
            str(SCRIPT_DIR / "build_stress_surrogate_dataset.py"),
            "--layouts",
            str(paths["layouts_mix"]),
            "--loads",
            str(paths["loads"]),
            "--responses",
            str(paths["agg_b"] / "responses.csv"),
            "--raster-size",
            "64",
            "--split-seed",
            "42",
            "--out-dir",
            str(paths["dataset_b"]),
        ],
    )

    run_seed_pipeline(args, pilot_root, args.seed)

    if args.with_second_seed:
        run_seed_pipeline(args, pilot_root, 123)

    print(f"[{utc_now()}] Overnight A/B pilot pipeline finished.")


if __name__ == "__main__":
    main()
