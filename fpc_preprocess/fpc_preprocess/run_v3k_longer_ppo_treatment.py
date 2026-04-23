"""Run v3k treatment-only PPO stress-basin training.

V3K starts from the established 2M RL checkpoint and trains longer
stress-reward treatment arms. It intentionally skips the control arm used in
the earlier 30k A/B smoke because the current phase is candidate generation,
not reward-coupling validation.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from stress_pipeline_common import utc_now, write_csv, write_json


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"
DEFAULT_ANALYSIS_ROOT = PIPELINE_ROOT / "analysis" / "ppo100k_v3k_stress_basin"
DEFAULT_RESUME = SCRIPT_DIR / "fpc_rl_models" / "fpc_v2_20260401_215309_resume" / "fpc_v2_final.zip"
DEFAULT_BUNDLE_GLOB = PIPELINE_ROOT / "bundles" / "surrogate_v3hb_focus015_lite_cuda_train42_split*_bundle"
DEFAULT_LOADS = PIPELINE_ROOT / "inputs" / "load_cases" / "load_cases_v3_smoke6.csv"
DEFAULT_OFFPOLICY_SUMMARY = PIPELINE_ROOT / "analysis" / "rl_offpolicy_v3hb_expanded_search" / "offpolicy_summary.json"


MANIFEST_FIELDS = [
    "seed",
    "timesteps",
    "label",
    "status",
    "trained_new",
    "model_path",
    "save_root",
    "log_root",
]


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis-root", default=str(DEFAULT_ANALYSIS_ROOT))
    p.add_argument("--resume", default=str(DEFAULT_RESUME), help="Base RL checkpoint for v3k treatment arms.")
    p.add_argument("--seeds", default="44,45,46", help="Comma-separated PPO seeds.")
    p.add_argument("--timesteps", type=int, default=100000, help="Training timesteps per seed.")
    p.add_argument("--grid-size", type=int, default=40)
    p.add_argument("--n-envs", type=int, default=1)
    p.add_argument("--n-steps", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--device", default="cpu", help="PPO device.")
    p.add_argument("--stress-probe-device", default="cuda", help="Stress surrogate inference device.")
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
    p.add_argument("--force-train", action="store_true")
    p.add_argument("--stream-output", action="store_true")
    return p


def parse_seeds(value: str) -> list[int]:
    return [int(item.strip()) for item in str(value or "").split(",") if item.strip()]


def make_env() -> dict[str, str]:
    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    return env


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    import json

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_high_recall_threshold(args: argparse.Namespace) -> float:
    if args.high_recall_threshold is not None:
        return float(args.high_recall_threshold)
    summary = read_json(DEFAULT_OFFPOLICY_SUMMARY, default={}) or {}
    threshold = ((summary.get("score_stats") or {}).get("high_recall_filter_threshold"))
    return float(threshold if threshold is not None else 0.6549018479065194)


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


def arm_roots(analysis_root: Path, seed: int) -> tuple[Path, Path]:
    arm = "treat_v3hb_wstress"
    return analysis_root / "models" / f"s{seed}" / arm, analysis_root / "logs" / f"s{seed}" / arm


def write_outputs(args: argparse.Namespace, rows: list[dict], threshold: float) -> None:
    analysis_root = Path(args.analysis_root)
    completed = [row for row in rows if row.get("status") == "completed" and row.get("model_path")]
    manifest = {
        "schema_version": "v3k_longer_ppo_treatment_v1",
        "created_at": utc_now(),
        "analysis_root": str(analysis_root.resolve()),
        "resume": str(Path(args.resume).resolve()),
        "seeds": parse_seeds(args.seeds),
        "timesteps": int(args.timesteps),
        "lr": float(args.lr),
        "n_envs": int(args.n_envs),
        "n_steps": int(args.n_steps),
        "batch_size": int(args.batch_size),
        "stress_reward_weight": float(args.stress_reward_weight),
        "stress_reward_reference": float(args.stress_reward_reference),
        "stress_reward_clip": float(args.stress_reward_clip),
        "high_recall_penalty_weight": float(args.high_recall_penalty_weight),
        "high_recall_threshold": threshold,
        "bundle_glob": str(args.bundle_glob),
        "loads": str(args.loads),
        "completed_model_count": len(completed),
        "models": rows,
        "checkpoint_paths_csv": ",".join(row["model_path"] for row in completed),
        "checkpoint_labels_csv": ",".join(row["label"] for row in completed),
        "outputs": {
            "manifest_json": str((analysis_root / "v3k_ppo_training_manifest.json").resolve()),
            "manifest_csv": str((analysis_root / "v3k_ppo_training_manifest.csv").resolve()),
            "summary_md": str((analysis_root / "v3k_ppo_training_summary.md").resolve()),
        },
    }
    write_json(analysis_root / "v3k_ppo_training_manifest.json", manifest)
    write_csv(analysis_root / "v3k_ppo_training_manifest.csv", MANIFEST_FIELDS, rows)

    lines = [
        "# V3K Longer PPO Treatment Training",
        "",
        f"Generated at: `{manifest['created_at']}`",
        f"Timesteps per seed: `{args.timesteps}`",
        f"Seeds: `{args.seeds}`",
        f"Completed models: `{len(completed)}`",
        "",
        "## Parameters",
        "",
        f"- Resume checkpoint: `{manifest['resume']}`",
        f"- Learning rate: `{args.lr}`",
        f"- Stress reward weight: `{args.stress_reward_weight}`",
        f"- High-recall penalty weight: `{args.high_recall_penalty_weight}`",
        f"- High-recall threshold: `{threshold}`",
        "",
        "## Models",
        "",
        "| seed | label | status | trained_new | model_path |",
        "|---:|---|---|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['seed']} | `{row['label']}` | {row['status']} | "
            f"{row['trained_new']} | `{row.get('model_path', '')}` |"
        )
    lines.extend(
        [
            "",
            "## Next",
            "",
            "- Feed the completed model paths into v3k off-policy ranking.",
            "- PPO reward curves are not final evidence; Abaqus mesh20 decides candidate claims.",
        ]
    )
    (analysis_root / "v3k_ppo_training_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_existing_rows(analysis_root: Path) -> dict[int, dict]:
    manifest = read_json(analysis_root / "v3k_ppo_training_manifest.json", default={}) or {}
    rows = {}
    for row in manifest.get("models", []) or []:
        try:
            seed = int(row.get("seed"))
        except (TypeError, ValueError):
            continue
        rows[seed] = dict(row)
    return rows


def train_seed(args: argparse.Namespace, seed: int, threshold: float, env: dict[str, str]) -> dict:
    analysis_root = Path(args.analysis_root)
    save_root, log_root = arm_roots(analysis_root, seed)
    label = f"v3k100k_s{seed}" if int(args.timesteps) == 100000 else f"v3k{int(args.timesteps / 1000)}k_s{seed}"
    existing = newest_completed_model(save_root, args.timesteps)
    if existing and not args.force_train:
        print(f"[{utc_now()}] SKIP train seed={seed} -> {existing}", flush=True)
        return {
            "seed": seed,
            "timesteps": args.timesteps,
            "label": label,
            "status": "completed",
            "trained_new": False,
            "model_path": str(existing.resolve()),
            "save_root": str(save_root.resolve()),
            "log_root": str(log_root.resolve()),
        }

    command = [
        sys.executable,
        str(SCRIPT_DIR / "train_fpc_rl.py"),
        "train",
        "--resume",
        str(Path(args.resume)),
        "--total-timesteps",
        str(args.timesteps),
        "--grid-size",
        str(args.grid_size),
        "--n-envs",
        str(args.n_envs),
        "--n-steps",
        str(args.n_steps),
        "--batch-size",
        str(args.batch_size),
        "--lr",
        str(args.lr),
        "--seed",
        str(seed),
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
        str(args.stress_reward_weight),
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
        str(args.high_recall_penalty_weight),
    ]
    if args.mark_high_recall_reject:
        command.append("--stress-high-recall-reject")

    log_path = analysis_root / "subprocess_logs" / f"train_s{seed}_treat_v3hb_wstress.log"
    run_step(f"train_v3k_treatment_s{seed}", command, log_path, env, args.stream_output)
    model = newest_completed_model(save_root, args.timesteps)
    if not model:
        raise FileNotFoundError(f"No completed model found after seed={seed}: {save_root}")
    return {
        "seed": seed,
        "timesteps": args.timesteps,
        "label": label,
        "status": "completed",
        "trained_new": True,
        "model_path": str(model.resolve()),
        "save_root": str(save_root.resolve()),
        "log_root": str(log_root.resolve()),
    }


def main() -> None:
    args = make_parser().parse_args()
    analysis_root = Path(args.analysis_root)
    analysis_root.mkdir(parents=True, exist_ok=True)
    threshold = resolve_high_recall_threshold(args)
    env = make_env()

    rows_by_seed = load_existing_rows(analysis_root)
    requested_seeds = parse_seeds(args.seeds)
    for seed in parse_seeds(args.seeds):
        row = train_seed(args, seed, threshold, env)
        rows_by_seed[int(seed)] = row
        ordered_seeds = sorted(set(rows_by_seed) | set(requested_seeds))
        rows = [rows_by_seed[item] for item in ordered_seeds if item in rows_by_seed]
        write_outputs(args, rows, threshold)

    print(f"Wrote v3k PPO training manifest: {analysis_root / 'v3k_ppo_training_manifest.json'}")
    print(f"Wrote v3k PPO training summary: {analysis_root / 'v3k_ppo_training_summary.md'}")


if __name__ == "__main__":
    main()
