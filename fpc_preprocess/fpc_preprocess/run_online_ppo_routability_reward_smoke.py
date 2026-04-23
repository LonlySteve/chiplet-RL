"""Run a small online PPO smoke with direct HPWL + routability reward.

The smoke starts from the existing rl_2m checkpoint and trains two short arms:

- control: direct route_score is logged, reward remains HPWL-only;
- treatment: direct route_score adds a terminal routability penalty.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from stress_pipeline_common import read_json, utc_now, write_json


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"
DEFAULT_ANALYSIS_ROOT = PIPELINE_ROOT / "analysis" / "rl_online_ppo_routability_reward_smoke"
DEFAULT_RESUME = SCRIPT_DIR / "fpc_rl_models" / "fpc_v2_20260401_215309_resume" / "fpc_v2_final.zip"
DEFAULT_ROUTE_REFERENCE = PIPELINE_ROOT / "routability_dataset_v1" / "sample_index.csv"


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run HPWL + direct routability PPO smoke.")
    p.add_argument("--analysis-root", default=str(DEFAULT_ANALYSIS_ROOT))
    p.add_argument("--resume", default=str(DEFAULT_RESUME), help="Base RL checkpoint for both arms.")
    p.add_argument("--route-reference-csv", default=str(DEFAULT_ROUTE_REFERENCE))
    p.add_argument("--timesteps", type=int, default=4096, help="Training timesteps per arm.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-envs", type=int, default=1)
    p.add_argument("--n-steps", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-5, help="PPO learning rate for short resume smoke.")
    p.add_argument("--device", default="", help="PPO device. Empty means auto-detect.")
    p.add_argument("--route-reward-weight", type=float, default=0.05)
    p.add_argument("--route-reward-reference", type=float, default=0.5)
    p.add_argument("--route-reward-clip", type=float, default=2.0)
    p.add_argument("--eval-episodes", type=int, default=12)
    p.add_argument("--force-train", action="store_true")
    p.add_argument("--force-eval", action="store_true")
    p.add_argument("--stream-output", action="store_true")
    return p


def make_env() -> dict[str, str]:
    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    return env


def run_step(name: str, command: list[str], log_path: Path, env: dict[str, str], stream_output: bool) -> None:
    print(f"[{utc_now()}] START {name}", flush=True)
    print("  " + " ".join(command), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if stream_output:
        subprocess.run(command, check=True, cwd=str(SCRIPT_DIR), env=env)
    else:
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            log.write(f"[{utc_now()}] START {name}\n")
            log.write(" ".join(command) + "\n\n")
            log.flush()
            subprocess.run(command, check=True, cwd=str(SCRIPT_DIR), env=env, stdout=log, stderr=subprocess.STDOUT)
            log.write(f"\n[{utc_now()}] DONE {name}\n")
    print(f"[{utc_now()}] DONE  {name}", flush=True)


def newest_completed_model(save_root: Path, timesteps: int) -> Path | None:
    final_matches = sorted(
        save_root.glob("fpc_v2_*_resume/fpc_v2_final.zip"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if final_matches:
        return final_matches[0]
    checkpoint_matches = sorted(
        save_root.glob(f"fpc_v2_*_resume/fpc_v2_{timesteps}_steps.zip"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return checkpoint_matches[0] if checkpoint_matches else None


def train_arm(args: argparse.Namespace, arm: str, route_weight: float, env: dict[str, str]) -> Path:
    analysis_root = Path(args.analysis_root)
    save_root = analysis_root / "models" / arm
    existing = newest_completed_model(save_root, args.timesteps)
    if existing and not args.force_train:
        print(f"[{utc_now()}] SKIP train {arm} -> {existing}", flush=True)
        return existing

    command = [
        sys.executable,
        str(SCRIPT_DIR / "train_fpc_rl.py"),
        "train",
        "--resume",
        str(Path(args.resume)),
        "--total-timesteps",
        str(args.timesteps),
        "--grid-size",
        "40",
        "--n-envs",
        str(args.n_envs),
        "--n-steps",
        str(args.n_steps),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--seed",
        str(args.seed),
        "--log-dir",
        str(analysis_root / "logs" / arm),
        "--save-dir",
        str(save_root),
        "--disable-tensorboard",
        "--enable-route-probe",
        "--route-reference-csv",
        str(args.route_reference_csv),
        "--route-reward-weight",
        str(route_weight),
        "--route-reward-reference",
        str(args.route_reward_reference),
        "--route-reward-clip",
        str(args.route_reward_clip),
    ]
    if args.device:
        command.extend(["--device", args.device])
    run_step(f"train_{arm}", command, analysis_root / "logs" / f"train_{arm}.log", env, args.stream_output)
    model = newest_completed_model(save_root, args.timesteps)
    if not model:
        raise FileNotFoundError(f"No completed model found after training arm={arm}: {save_root}")
    return model


def eval_arm(args: argparse.Namespace, arm: str, model: Path, env: dict[str, str]) -> Path:
    analysis_root = Path(args.analysis_root)
    out_csv = analysis_root / "eval" / f"{arm}.csv"
    if out_csv.exists() and not args.force_eval:
        print(f"[{utc_now()}] SKIP eval {arm} -> {out_csv}", flush=True)
        return out_csv

    command = [
        sys.executable,
        str(SCRIPT_DIR / "train_fpc_rl.py"),
        "eval",
        "--model-path",
        str(model),
        "--n-eval",
        str(args.eval_episodes),
        "--enable-route-probe",
        "--route-reference-csv",
        str(args.route_reference_csv),
        "--route-reward-weight",
        "0.0",
        "--route-reward-reference",
        str(args.route_reward_reference),
        "--route-reward-clip",
        str(args.route_reward_clip),
        "--eval-out",
        str(out_csv),
    ]
    if args.device:
        command.extend(["--device", args.device])
    run_step(f"eval_{arm}", command, analysis_root / "logs" / f"eval_{arm}.log", env, args.stream_output)
    return out_csv


def read_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def numeric(rows: list[dict], field: str) -> list[float]:
    values = []
    for row in rows:
        raw = row.get(field)
        if raw in ("", None):
            continue
        try:
            values.append(float(raw))
        except ValueError:
            continue
    return values


def summarize_values(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def pct_delta(treatment: float | None, control: float | None) -> float | None:
    if treatment is None or control is None or abs(control) <= 1e-12:
        return None
    return float((treatment - control) / abs(control))


def summarize_arm(rows: list[dict]) -> dict:
    return {
        "episodes": len(rows),
        "hpwl": summarize_values(numeric(rows, "hpwl")),
        "route_score": summarize_values(numeric(rows, "route_score")),
        "route_overflow_sum": summarize_values(numeric(rows, "route_overflow_sum")),
        "route_overflow_p95": summarize_values(numeric(rows, "route_overflow_p95")),
        "route_overflow_max": summarize_values(numeric(rows, "route_overflow_max")),
        "route_escape_penalty": summarize_values(numeric(rows, "route_escape_penalty")),
    }


def main() -> None:
    args = make_parser().parse_args()
    analysis_root = Path(args.analysis_root)
    env = make_env()

    control_model = train_arm(args, "control_hpwl_only", 0.0, env)
    treatment_model = train_arm(args, "treatment_hpwl_plus_route", float(args.route_reward_weight), env)

    control_csv = eval_arm(args, "control_hpwl_only", control_model, env)
    treatment_csv = eval_arm(args, "treatment_hpwl_plus_route", treatment_model, env)

    control_rows = read_rows(control_csv)
    treatment_rows = read_rows(treatment_csv)
    control_summary = summarize_arm(control_rows)
    treatment_summary = summarize_arm(treatment_rows)

    comparison = {
        "schema_version": "ppo_routability_smoke_v1",
        "created_at": utc_now(),
        "analysis_root": str(analysis_root.resolve()),
        "resume": str(Path(args.resume).resolve()),
        "route_reference_csv": str(Path(args.route_reference_csv).resolve()),
        "timesteps": int(args.timesteps),
        "seed": int(args.seed),
        "n_envs": int(args.n_envs),
        "n_steps": int(args.n_steps),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "route_reward_weight": float(args.route_reward_weight),
        "route_reward_reference": float(args.route_reward_reference),
        "route_reward_clip": float(args.route_reward_clip),
        "control_model": str(control_model.resolve()),
        "treatment_model": str(treatment_model.resolve()),
        "control": control_summary,
        "treatment": treatment_summary,
        "deltas": {
            "hpwl_mean_pct": pct_delta(treatment_summary["hpwl"]["mean"], control_summary["hpwl"]["mean"]),
            "route_score_mean_pct": pct_delta(treatment_summary["route_score"]["mean"], control_summary["route_score"]["mean"]),
            "route_overflow_sum_mean_pct": pct_delta(treatment_summary["route_overflow_sum"]["mean"], control_summary["route_overflow_sum"]["mean"]),
            "route_escape_penalty_mean_pct": pct_delta(treatment_summary["route_escape_penalty"]["mean"], control_summary["route_escape_penalty"]["mean"]),
        },
    }
    write_json(analysis_root / "smoke_summary.json", comparison)
    print(f"Wrote smoke summary: {analysis_root / 'smoke_summary.json'}")
    print(
        "Route score mean control/treatment: "
        f"{control_summary['route_score']['mean']} -> {treatment_summary['route_score']['mean']}"
    )
    print(
        "HPWL mean control/treatment: "
        f"{control_summary['hpwl']['mean']} -> {treatment_summary['hpwl']['mean']}"
    )


if __name__ == "__main__":
    main()
