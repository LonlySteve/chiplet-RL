"""Reproducibility runner: compare 2M-step pure-HPWL vs HPWL+routability PPO."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"
DEFAULT_OUT_ROOT = PIPELINE_ROOT / "analysis" / "rl_repro_hpwl_vs_routability_2m_seed42"
DEFAULT_ROUTE_REFERENCE = PIPELINE_ROOT / "routability_dataset_v2_ruleaware" / "sample_index.csv"

STAGES = [
    {"name": "stage1_0_500k", "timesteps": 500_000, "lr": 3e-4},
    {"name": "stage2_500k_1m", "timesteps": 500_000, "lr": 1e-4},
    {"name": "stage3_1m_2m", "timesteps": 1_000_000, "lr": 5e-5},
]

ARMS = [
    {"name": "pure_hpwl", "route_reward_weight": 0.0},
    {"name": "hpwl_plus_routability", "route_reward_weight": 0.05},
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run a 2M-step pure-HPWL vs HPWL+routability reproducibility experiment.")
    p.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT), help="Experiment output root.")
    p.add_argument("--seed", type=int, default=42, help="Shared random seed for both arms.")
    p.add_argument("--device", default="cuda", help="Torch device.")
    p.add_argument("--n-envs", type=int, default=4, help="Parallel environment count.")
    p.add_argument("--n-steps", type=int, default=4096, help="PPO rollout steps per env.")
    p.add_argument("--batch-size", type=int, default=128, help="PPO minibatch size.")
    p.add_argument("--checkpoint-save-freq-steps", type=int, default=50000, help="Checkpoint save frequency in env steps for long runs.")
    p.add_argument("--gat-unfreeze-step", type=int, default=50000, help="Legacy GAT warm-up step.")
    p.add_argument("--route-reference-csv", default=str(DEFAULT_ROUTE_REFERENCE), help="Route percentile reference CSV.")
    p.add_argument("--route-reward-reference", type=float, default=0.5, help="Route reward normalization reference.")
    p.add_argument("--route-reward-clip", type=float, default=2.0, help="Route reward clip.")
    p.add_argument("--hpwl-reward-weight", type=float, default=1.0, help="HPWL reward weight.")
    p.add_argument("--n-eval", type=int, default=20, help="Deterministic eval episodes per arm.")
    p.add_argument("--probe-layouts", type=int, default=32, help="Stochastic probe layouts per arm.")
    p.add_argument("--probe-top-k", type=int, default=10, help="Top-k layouts summarized in stochastic probe.")
    p.add_argument("--only-arm", choices=["pure_hpwl", "hpwl_plus_routability"], default="", help="Optional single-arm run.")
    return p


def run(cmd: list[str], workdir: Path) -> None:
    print("RUN>", " ".join(str(part) for part in cmd))
    env = os.environ.copy()
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("OMP_NUM_THREADS", "1")
    subprocess.run(cmd, cwd=str(workdir), env=env, check=True)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def latest_final_model(models_root: Path) -> Path | None:
    candidates = sorted(models_root.glob("**/fpc_v2_final.zip"), key=lambda p: p.stat().st_mtime)
    return candidates[-1] if candidates else None


def update_status(out_root: Path, payload: dict) -> None:
    payload = dict(payload)
    payload["updated_at"] = utc_now()
    write_json(out_root / "status.json", payload)


def ensure_stage(arm_root: Path, arm: dict, stage: dict, resume_path: Path | None, args: argparse.Namespace) -> Path:
    stage_root = arm_root / stage["name"]
    models_root = stage_root / "models"
    logs_root = stage_root / "logs"
    existing = latest_final_model(models_root)
    if existing:
        print(f"[{arm_root.name}/{stage['name']}] Reusing existing model: {existing}")
        return existing

    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "train_fpc_rl.py"),
        "train",
        "--total-timesteps", str(stage["timesteps"]),
        "--grid-size", "40",
        "--n-envs", str(args.n_envs),
        "--n-steps", str(args.n_steps),
        "--batch-size", str(args.batch_size),
        "--checkpoint-save-freq-steps", str(args.checkpoint_save_freq_steps),
        "--lr", str(stage["lr"]),
        "--seed", str(args.seed),
        "--gat-unfreeze-step", str(args.gat_unfreeze_step),
        "--gat-variant", "legacy",
        "--device", args.device,
        "--disable-tensorboard",
        "--enable-route-probe",
        "--route-reference-csv", str(Path(args.route_reference_csv).resolve()),
        "--route-reward-weight", str(float(arm["route_reward_weight"])),
        "--route-reward-reference", str(args.route_reward_reference),
        "--route-reward-clip", str(args.route_reward_clip),
        "--hpwl-reward-weight", str(args.hpwl_reward_weight),
        "--stress-reward-weight", "0.0",
        "--log-dir", str(logs_root.resolve()),
        "--save-dir", str(models_root.resolve()),
    ]
    if resume_path is not None:
        cmd.extend(["--resume", str(resume_path.resolve())])
    run(cmd, SCRIPT_DIR.parent)
    trained = latest_final_model(models_root)
    if trained is None:
        raise FileNotFoundError(f"No final model found under {models_root}")
    return trained


def ensure_eval(arm_root: Path, model_path: Path, args: argparse.Namespace) -> Path:
    eval_csv = arm_root / "eval.csv"
    if eval_csv.exists():
        return eval_csv
    route_weight = 0.05 if arm_root.name == "hpwl_plus_routability" else 0.0
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "train_fpc_rl.py"),
        "eval",
        "--model-path", str(model_path.resolve()),
        "--grid-size", "40",
        "--n-eval", str(args.n_eval),
        "--device", args.device,
        "--enable-route-probe",
        "--route-reference-csv", str(Path(args.route_reference_csv).resolve()),
        "--route-reward-weight", str(route_weight),
        "--route-reward-reference", str(args.route_reward_reference),
        "--route-reward-clip", str(args.route_reward_clip),
        "--hpwl-reward-weight", str(args.hpwl_reward_weight),
        "--stress-reward-weight", "0.0",
        "--eval-out", str(eval_csv.resolve()),
    ]
    run(cmd, SCRIPT_DIR.parent)
    return eval_csv


def ensure_probe(arm_root: Path, model_path: Path, args: argparse.Namespace) -> Path:
    probe_json = arm_root / "probe_stochastic.summary.json"
    if probe_json.exists():
        return probe_json
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "probe_rl_routability_scores.py"),
        "--source", "rl_checkpoint",
        "--model-path", str(model_path.resolve()),
        "--num-layouts", str(args.probe_layouts),
        "--seed-base", "9000",
        "--policy-mode", "stochastic",
        "--device", args.device,
        "--route-reference-csv", str(Path(args.route_reference_csv).resolve()),
        "--out-csv", str((arm_root / "probe_stochastic.csv").resolve()),
        "--out-json", str(probe_json.resolve()),
        "--out-layouts-jsonl", str((arm_root / "probe_stochastic.layouts.jsonl").resolve()),
        "--top-k", str(args.probe_top_k),
    ]
    run(cmd, SCRIPT_DIR.parent)
    return probe_json


def summarize_eval(eval_csv: Path) -> dict:
    rows = list(csv.DictReader(eval_csv.open("r", encoding="utf-8", newline="")))
    hpwls = [float(row["hpwl"]) for row in rows if row.get("hpwl") not in ("", None)]
    route_scores = [float(row["route_score"]) for row in rows if row.get("route_score") not in ("", None)]
    return {
        "episodes": len(rows),
        "mean_hpwl": sum(hpwls) / max(len(hpwls), 1),
        "mean_route_score": sum(route_scores) / max(len(route_scores), 1),
        "best_hpwl": min(hpwls) if hpwls else None,
        "best_route_score": min(route_scores) if route_scores else None,
    }


def write_summary(out_root: Path, summary: dict) -> None:
    write_json(out_root / "summary.json", summary)
    lines = [
        "# 2M Repro Summary",
        "",
        f"- created_at: `{summary['created_at']}`",
        f"- seed: `{summary['seed']}`",
        f"- n_envs: `{summary['n_envs']}`",
        f"- n_steps: `{summary['n_steps']}`",
        f"- batch_size: `{summary['batch_size']}`",
        f"- old_hpwl_2m_reference: `{summary['old_hpwl_2m_reference']}`",
        "",
    ]
    for arm_name, arm in summary["arms"].items():
        lines.extend(
            [
                f"## {arm_name}",
                "",
                f"- final_model: `{arm['final_model']}`",
                f"- deterministic mean hpwl: `{arm['eval']['mean_hpwl']:.6f}`",
                f"- deterministic mean route_score: `{arm['eval']['mean_route_score']:.6f}`",
                f"- stochastic mean hpwl: `{arm['probe']['hpwl_mm']['mean']:.6f}`",
                f"- stochastic mean route_score: `{arm['probe']['route_score']['mean']:.6f}`",
                "",
            ]
        )
    (out_root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = make_parser().parse_args()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    selected_arms = [arm for arm in ARMS if not args.only_arm or arm["name"] == args.only_arm]
    summary_path = out_root / "summary.json"
    if summary_path.exists():
        summary = load_json(summary_path)
        summary["seed"] = int(args.seed)
        summary["device"] = args.device
        summary["n_envs"] = int(args.n_envs)
        summary["n_steps"] = int(args.n_steps)
        summary["batch_size"] = int(args.batch_size)
        summary["stage_schedule"] = STAGES
        summary.setdefault("arms", {})
    else:
        summary = {
            "schema_version": "repro_hpwl_vs_routability_2m_v1",
            "created_at": utc_now(),
            "seed": int(args.seed),
            "device": args.device,
            "n_envs": int(args.n_envs),
            "n_steps": int(args.n_steps),
            "batch_size": int(args.batch_size),
            "old_hpwl_2m_reference": 989.51953125,
            "stage_schedule": STAGES,
            "arms": {},
        }

    for arm in selected_arms:
        arm_root = out_root / arm["name"]
        arm_root.mkdir(parents=True, exist_ok=True)
        update_status(out_root, {"current_arm": arm["name"], "current_stage": "starting"})

        resume_path: Path | None = None
        for stage in STAGES:
            update_status(out_root, {"current_arm": arm["name"], "current_stage": stage["name"]})
            route_weight_path = arm_root / "arm_config.json"
            if not route_weight_path.exists():
                write_json(route_weight_path, arm)
            resume_path = ensure_stage(arm_root, arm, stage, resume_path, args)

        eval_csv = ensure_eval(arm_root, resume_path, args)
        probe_json = ensure_probe(arm_root, resume_path, args)
        summary["arms"][arm["name"]] = {
            "final_model": str(resume_path.resolve()),
            "eval_csv": str(eval_csv.resolve()),
            "probe_json": str(probe_json.resolve()),
            "eval": summarize_eval(eval_csv),
            "probe": load_json(probe_json),
        }
        write_summary(out_root, summary)

    update_status(out_root, {"state": "completed"})
    write_summary(out_root, summary)
    print(f"Wrote summary to: {out_root / 'summary.json'}")


if __name__ == "__main__":
    main()
