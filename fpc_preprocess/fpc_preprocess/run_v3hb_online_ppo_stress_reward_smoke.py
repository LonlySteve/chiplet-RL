"""Run a small online PPO smoke using the frozen v3h-b stress ensemble.

The smoke starts from the existing rl_2m checkpoint and trains two short arms:

- control: v3h-b probe is logged, reward is unchanged;
- treatment: balanced scorer is a terminal stress penalty, while the
  high-recall scorer adds an extra conservative terminal penalty above the
  off-policy filter threshold.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from stress_pipeline_common import read_json, utc_now, write_json


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"
DEFAULT_ANALYSIS_ROOT = PIPELINE_ROOT / "analysis" / "rl_online_ppo_v3hb_stress_reward_smoke"
DEFAULT_RESUME = SCRIPT_DIR / "fpc_rl_models" / "fpc_v2_20260401_215309_resume" / "fpc_v2_final.zip"
DEFAULT_BUNDLE_GLOB = PIPELINE_ROOT / "bundles" / "surrogate_v3hb_focus015_lite_cuda_train42_split*_bundle"
DEFAULT_LOADS = PIPELINE_ROOT / "inputs" / "load_cases" / "load_cases_v3_smoke6.csv"
DEFAULT_OFFPOLICY_SUMMARY = PIPELINE_ROOT / "analysis" / "rl_offpolicy_v3hb_expanded_search" / "offpolicy_summary.json"


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run v3h-b online PPO stress-reward smoke.")
    p.add_argument("--analysis-root", default=str(DEFAULT_ANALYSIS_ROOT))
    p.add_argument("--resume", default=str(DEFAULT_RESUME), help="Base RL checkpoint for both arms.")
    p.add_argument("--timesteps", type=int, default=4096, help="Training timesteps per arm.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-envs", type=int, default=1)
    p.add_argument("--n-steps", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-5, help="PPO learning rate for short resume smoke.")
    p.add_argument("--device", default="cpu", help="PPO device.")
    p.add_argument("--stress-probe-device", default="cuda", help="v3h-b ensemble inference device.")
    p.add_argument("--bundle-glob", default=str(DEFAULT_BUNDLE_GLOB))
    p.add_argument("--loads", default=str(DEFAULT_LOADS))
    p.add_argument("--balanced-std-lambda", type=float, default=-0.5)
    p.add_argument("--high-recall-std-lambda", type=float, default=2.05)
    p.add_argument("--high-recall-threshold", type=float, default=None)
    p.add_argument("--stress-reward-weight", type=float, default=0.04)
    p.add_argument("--stress-reward-reference", type=float, default=0.35)
    p.add_argument("--stress-reward-clip", type=float, default=2.0)
    p.add_argument("--high-recall-penalty-weight", type=float, default=0.05)
    p.add_argument("--mark-high-recall-reject", action="store_true")
    p.add_argument("--eval-layouts", type=int, default=12)
    p.add_argument("--eval-seed-base", type=int, default=52000)
    p.add_argument("--eval-max-attempts", type=int, default=200)
    p.add_argument("--force-train", action="store_true")
    p.add_argument("--force-probe", action="store_true")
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


def resolve_high_recall_threshold(args: argparse.Namespace) -> float:
    if args.high_recall_threshold is not None:
        return float(args.high_recall_threshold)
    summary = read_json(DEFAULT_OFFPOLICY_SUMMARY, default={}) or {}
    threshold = ((summary.get("score_stats") or {}).get("high_recall_filter_threshold"))
    return float(threshold if threshold is not None else 0.6549018479065194)


def train_arm(args: argparse.Namespace, arm: str, stress_weight: float, high_penalty: float, threshold: float, env: dict[str, str]) -> Path:
    analysis_root = Path(args.analysis_root)
    save_root = analysis_root / "models" / arm
    log_root = analysis_root / "logs" / arm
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
        str(log_root),
        "--save-dir",
        str(save_root),
        "--device",
        args.device,
        "--enable-stress-probe",
        "--stress-probe-bundle",
        str(args.bundle_glob),
        "--stress-probe-loads",
        str(args.loads),
        "--stress-probe-device",
        args.stress_probe_device,
        "--stress-reward-weight",
        str(stress_weight),
        "--stress-reward-reference",
        str(args.stress_reward_reference),
        "--stress-reward-clip",
        str(args.stress_reward_clip),
        "--stress-balanced-std-lambda",
        str(args.balanced_std_lambda),
        "--stress-high-recall-std-lambda",
        str(args.high_recall_std_lambda),
        "--stress-high-recall-threshold",
        str(threshold),
        "--stress-high-recall-penalty-weight",
        str(high_penalty),
    ]
    if args.mark_high_recall_reject:
        command.append("--stress-high-recall-reject")
    run_step(f"train_{arm}", command, analysis_root / "logs" / f"train_{arm}.log", env, args.stream_output)
    model = newest_completed_model(save_root, args.timesteps)
    if not model:
        raise FileNotFoundError(f"No completed model found after training arm={arm}: {save_root}")
    return model


def probe_arm(args: argparse.Namespace, arm: str, model: Path, seed_base: int, threshold: float, env: dict[str, str]) -> tuple[Path, Path]:
    analysis_root = Path(args.analysis_root)
    out_csv = analysis_root / "probes" / f"{arm}.csv"
    out_json = analysis_root / "probes" / f"{arm}.summary.json"
    if out_csv.exists() and out_json.exists() and not args.force_probe:
        print(f"[{utc_now()}] SKIP probe {arm} -> {out_csv}", flush=True)
        return out_csv, out_json

    command = [
        sys.executable,
        str(SCRIPT_DIR / "probe_rl_stress_scores.py"),
        "--source",
        "rl_checkpoint",
        "--model-path",
        str(model),
        "--num-layouts",
        str(args.eval_layouts),
        "--seed-base",
        str(seed_base),
        "--policy-mode",
        "stochastic",
        "--device",
        args.device,
        "--stress-probe-bundle",
        str(args.bundle_glob),
        "--stress-probe-loads",
        str(args.loads),
        "--stress-probe-device",
        args.stress_probe_device,
        "--stress-balanced-std-lambda",
        str(args.balanced_std_lambda),
        "--stress-high-recall-std-lambda",
        str(args.high_recall_std_lambda),
        "--stress-high-recall-threshold",
        str(threshold),
        "--max-attempts",
        str(args.eval_max_attempts),
        "--out-csv",
        str(out_csv),
        "--out-json",
        str(out_json),
    ]
    run_step(f"probe_{arm}", command, analysis_root / "logs" / f"probe_{arm}.log", env, args.stream_output)
    return out_csv, out_json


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
            pass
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


def summarize_probe_pair(args: argparse.Namespace, threshold: float, control_csv: Path, treatment_csv: Path, control_model: Path, treatment_model: Path) -> tuple[Path, Path]:
    control_rows = read_rows(control_csv)
    treatment_rows = read_rows(treatment_csv)

    def arm_summary(rows: list[dict]) -> dict:
        hpwl = summarize_values(numeric(rows, "hpwl_mm"))
        quality = summarize_values(numeric(rows, "placement_quality"))
        balanced = summarize_values(numeric(rows, "stress_balanced_score_v3hb") or numeric(rows, "stress_score_v2"))
        high_recall = summarize_values(numeric(rows, "stress_high_recall_score_v3hb"))
        filtered = sum(str(row.get("stress_high_recall_filtered_v3hb", "")).lower() == "true" for row in rows)
        return {
            "num_rows": len(rows),
            "hpwl_mm": hpwl,
            "placement_quality": quality,
            "stress_balanced_score_v3hb": balanced,
            "stress_high_recall_score_v3hb": high_recall,
            "high_recall_filtered_count": filtered,
        }

    control = arm_summary(control_rows)
    treatment = arm_summary(treatment_rows)
    deltas = {
        "hpwl_mean_delta_frac": pct_delta(treatment["hpwl_mm"]["mean"], control["hpwl_mm"]["mean"]),
        "quality_mean_delta_abs": None
        if treatment["placement_quality"]["mean"] is None or control["placement_quality"]["mean"] is None
        else float(treatment["placement_quality"]["mean"] - control["placement_quality"]["mean"]),
        "balanced_mean_delta_frac": pct_delta(
            treatment["stress_balanced_score_v3hb"]["mean"],
            control["stress_balanced_score_v3hb"]["mean"],
        ),
        "high_recall_mean_delta_frac": pct_delta(
            treatment["stress_high_recall_score_v3hb"]["mean"],
            control["stress_high_recall_score_v3hb"]["mean"],
        ),
        "filtered_count_delta": treatment["high_recall_filtered_count"] - control["high_recall_filtered_count"],
    }

    summary = {
        "schema_version": "rl_online_ppo_v3hb_stress_reward_smoke_v1",
        "created_at": utc_now(),
        "analysis_root": str(Path(args.analysis_root).resolve()),
        "resume": str(Path(args.resume).resolve()),
        "timesteps_per_arm": args.timesteps,
        "seed": args.seed,
        "n_envs": args.n_envs,
        "n_steps": args.n_steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "bundle_glob": str(args.bundle_glob),
        "loads": str(args.loads),
        "balanced_std_lambda": args.balanced_std_lambda,
        "high_recall_std_lambda": args.high_recall_std_lambda,
        "high_recall_threshold": threshold,
        "stress_reward_weight_treatment": args.stress_reward_weight,
        "stress_reward_reference": args.stress_reward_reference,
        "stress_reward_clip": args.stress_reward_clip,
        "high_recall_penalty_weight_treatment": args.high_recall_penalty_weight,
        "control_model": str(control_model),
        "treatment_model": str(treatment_model),
        "control_probe_csv": str(control_csv),
        "treatment_probe_csv": str(treatment_csv),
        "control": control,
        "treatment": treatment,
        "deltas": deltas,
    }
    out_json = Path(args.analysis_root) / "ppo_stress_reward_smoke_summary.json"
    out_md = Path(args.analysis_root) / "ppo_stress_reward_smoke_summary.md"
    write_json(out_json, summary)

    def fmt(value):
        if value is None:
            return "NA"
        if isinstance(value, int):
            return str(value)
        return f"{float(value):.6f}"

    lines = [
        "# V3H-B Online PPO Stress-Reward Smoke",
        "",
        f"Generated at: `{summary['created_at']}`",
        f"Timesteps per arm: `{args.timesteps}`",
        f"High-recall threshold: `{threshold}`",
        "",
        "| metric | control | treatment | delta |",
        "|---|---:|---:|---:|",
        f"| HPWL mean | {fmt(control['hpwl_mm']['mean'])} | {fmt(treatment['hpwl_mm']['mean'])} | {fmt(deltas['hpwl_mean_delta_frac'])} |",
        f"| placement_quality mean | {fmt(control['placement_quality']['mean'])} | {fmt(treatment['placement_quality']['mean'])} | {fmt(deltas['quality_mean_delta_abs'])} |",
        f"| balanced stress mean | {fmt(control['stress_balanced_score_v3hb']['mean'])} | {fmt(treatment['stress_balanced_score_v3hb']['mean'])} | {fmt(deltas['balanced_mean_delta_frac'])} |",
        f"| high-recall stress mean | {fmt(control['stress_high_recall_score_v3hb']['mean'])} | {fmt(treatment['stress_high_recall_score_v3hb']['mean'])} | {fmt(deltas['high_recall_mean_delta_frac'])} |",
        f"| high-recall filtered count | {control['high_recall_filtered_count']} | {treatment['high_recall_filtered_count']} | {deltas['filtered_count_delta']} |",
        "",
        "## Interpretation",
        "",
    ]
    hpwl_delta = deltas["hpwl_mean_delta_frac"]
    stress_delta = deltas["balanced_mean_delta_frac"]
    if stress_delta is not None and stress_delta < 0 and (hpwl_delta is None or hpwl_delta <= 0.03):
        lines.append("- Smoke passes the first reward-coupling gate: treatment lowers balanced stress without a large HPWL regression.")
    else:
        lines.append("- Smoke is a wiring/scale check rather than a positive optimization result; tune penalty weight or extend timesteps before judging policy quality.")
    lines.append("- Final layout claims still require off-policy ranking and Abaqus sanity, not PPO reward alone.")
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_json, out_md


def main() -> None:
    args = make_parser().parse_args()
    analysis_root = Path(args.analysis_root)
    analysis_root.mkdir(parents=True, exist_ok=True)
    threshold = resolve_high_recall_threshold(args)
    env = make_env()

    control_model = train_arm(args, "control_probe_only", 0.0, 0.0, threshold, env)
    treatment_model = train_arm(args, "treat_v3hb_wstress", args.stress_reward_weight, args.high_recall_penalty_weight, threshold, env)
    control_csv, _control_json = probe_arm(args, "control_probe_only", control_model, args.eval_seed_base, threshold, env)
    treatment_csv, _treatment_json = probe_arm(args, "treat_v3hb_wstress", treatment_model, args.eval_seed_base + 1000, threshold, env)
    out_json, out_md = summarize_probe_pair(args, threshold, control_csv, treatment_csv, control_model, treatment_model)
    print(f"Wrote PPO stress-reward smoke summary JSON: {out_json}")
    print(f"Wrote PPO stress-reward smoke summary MD: {out_md}")


if __name__ == "__main__":
    main()
