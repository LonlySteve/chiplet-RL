"""
Run a 50k-vs-50k RL stress reward A/B smoke test.

Arm A is probe-only with stress_reward_weight=0.0.
Arm B uses the same stress probe with a small terminal stress penalty.
Both arms are evaluated offline with stochastic rollout probes after training.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from rl_stress_probe import DEFAULT_RISK_LABEL_V2_BUNDLE, DEFAULT_RISK_LABEL_V2_LOADS
from stress_pipeline_common import read_json, utc_now, write_json


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ANALYSIS_ROOT = (
    SCRIPT_DIR
    / "stress_pipeline_layered_labelv2_pilot_30layouts"
    / "analysis"
    / "rl_stress_reward_ab_smoke_50k"
)


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    p = argparse.ArgumentParser(description="Run control/treatment 50k stress reward A/B smoke.")
    p.add_argument("--analysis-root", default=str(DEFAULT_ANALYSIS_ROOT), help="Experiment output root.")
    p.add_argument("--timesteps", type=int, default=50000, help="Training timesteps per arm.")
    p.add_argument("--seed", type=int, default=42, help="Training seed for both arms.")
    p.add_argument("--n-envs", type=int, default=1, help="Number of PPO envs.")
    p.add_argument("--n-steps", type=int, default=2048, help="PPO rollout length.")
    p.add_argument("--batch-size", type=int, default=128, help="PPO batch size.")
    p.add_argument("--device", default="cpu", help="PPO device.")
    p.add_argument("--stress-probe-device", default="cpu", help="Stress probe device.")
    p.add_argument("--stress-reward-weight", type=float, default=0.02, help="Treatment stress reward weight.")
    p.add_argument("--stress-reward-reference", type=float, default=3.5, help="Stress reward reference score.")
    p.add_argument("--stress-reward-clip", type=float, default=1.0, help="Stress reward normalized clip.")
    p.add_argument("--eval-layouts", type=int, default=20, help="Offline stochastic probe layouts per trained arm.")
    p.add_argument("--eval-seed-base", type=int, default=12000, help="Base seed for offline probes.")
    p.add_argument("--eval-max-attempts", type=int, default=300, help="Max attempts for offline probes.")
    p.add_argument("--force-train", action="store_true", help="Re-run training even if final model exists.")
    p.add_argument("--force-probe", action="store_true", help="Re-run offline probes even if CSV exists.")
    return p


def run_step(name: str, command: list[str], env: dict[str, str]) -> None:
    """Run a subprocess with readable logging."""
    print(f"[{utc_now()}] START {name}")
    print("  " + " ".join(command))
    subprocess.run(command, check=True, cwd=str(Path.cwd()), env=env)
    print(f"[{utc_now()}] DONE  {name}")


def make_env(omp_threads: int = 4) -> dict[str, str]:
    """Create a stable Windows/PyTorch subprocess environment."""
    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["MKL_NUM_THREADS"] = str(omp_threads)
    return env


def newest_completed_model(save_root: Path, timesteps: int) -> Path | None:
    """Find a completed model for one arm, preferring final over exact-step checkpoint."""
    final_matches = sorted(
        save_root.glob("fpc_v2_*_new/fpc_v2_final.zip"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if final_matches:
        return final_matches[0]

    checkpoint_matches = sorted(
        save_root.glob(f"fpc_v2_*_new/fpc_v2_{timesteps}_steps.zip"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return checkpoint_matches[0] if checkpoint_matches else None


def train_arm(args: argparse.Namespace, arm: str, stress_weight: float, env: dict[str, str]) -> Path:
    """Train one A/B arm and return its final model path."""
    analysis_root = Path(args.analysis_root)
    log_dir = analysis_root / "logs" / arm
    save_dir = analysis_root / "models" / arm
    existing = newest_completed_model(save_dir, args.timesteps)
    if existing and not args.force_train:
        print(f"[{utc_now()}] SKIP train {arm} -> {existing}")
        return existing

    command = [
        sys.executable,
        str(SCRIPT_DIR / "train_fpc_rl.py"),
        "train",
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
        "--seed",
        str(args.seed),
        "--log-dir",
        str(log_dir),
        "--save-dir",
        str(save_dir),
        "--device",
        args.device,
        "--enable-stress-probe",
        "--stress-probe-bundle",
        str(DEFAULT_RISK_LABEL_V2_BUNDLE),
        "--stress-probe-loads",
        str(DEFAULT_RISK_LABEL_V2_LOADS),
        "--stress-probe-device",
        args.stress_probe_device,
        "--stress-reward-weight",
        str(stress_weight),
        "--stress-reward-reference",
        str(args.stress_reward_reference),
        "--stress-reward-clip",
        str(args.stress_reward_clip),
    ]
    run_step(f"train_{arm}", command, env)
    final_model = newest_completed_model(save_dir, args.timesteps)
    if not final_model:
        raise FileNotFoundError(f"Could not find final model after training arm={arm} under {save_dir}")
    return final_model


def probe_arm(args: argparse.Namespace, arm: str, model_path: Path, seed_base: int, env: dict[str, str]) -> tuple[Path, Path]:
    """Run offline stochastic probe for one trained arm."""
    analysis_root = Path(args.analysis_root)
    out_dir = analysis_root / "probes"
    out_csv = out_dir / f"{arm}_probe.csv"
    out_json = out_dir / f"{arm}_probe.summary.json"
    if out_csv.exists() and out_json.exists() and not args.force_probe:
        print(f"[{utc_now()}] SKIP probe {arm} -> {out_csv}")
        return out_csv, out_json

    command = [
        sys.executable,
        str(SCRIPT_DIR / "probe_rl_stress_scores.py"),
        "--source",
        "rl_checkpoint",
        "--model-path",
        str(model_path),
        "--num-layouts",
        str(args.eval_layouts),
        "--seed-base",
        str(seed_base),
        "--policy-mode",
        "stochastic",
        "--device",
        args.device,
        "--stress-probe-device",
        args.stress_probe_device,
        "--max-attempts",
        str(args.eval_max_attempts),
        "--out-csv",
        str(out_csv),
        "--out-json",
        str(out_json),
    ]
    run_step(f"probe_{arm}", command, env)
    return out_csv, out_json


def compare_arms(args: argparse.Namespace, control_csv: Path, treatment_csv: Path, control_json: Path, treatment_json: Path, env: dict[str, str]) -> tuple[Path, Path]:
    """Compare control and treatment probe outputs."""
    analysis_root = Path(args.analysis_root)
    out_json = analysis_root / "control_vs_treatment_comparison.json"
    out_md = analysis_root / "control_vs_treatment_comparison.md"
    command = [
        sys.executable,
        str(SCRIPT_DIR / "summarize_rl_stress_probe_compare.py"),
        "--left-csv",
        str(control_csv),
        "--right-csv",
        str(treatment_csv),
        "--left-summary",
        str(control_json),
        "--right-summary",
        str(treatment_json),
        "--left-label",
        "control_probe_only",
        "--right-label",
        "treatment_stress_w002",
        "--out-json",
        str(out_json),
        "--out-md",
        str(out_md),
    ]
    run_step("compare_control_vs_treatment", command, env)
    return out_json, out_md


def main() -> None:
    args = make_parser().parse_args()
    analysis_root = Path(args.analysis_root)
    analysis_root.mkdir(parents=True, exist_ok=True)
    env = make_env()

    manifest_path = analysis_root / "ab_smoke_manifest.json"
    previous_manifest = read_json(manifest_path, default={}) or {}

    control_model = train_arm(args, "control_probe_only", 0.0, env)
    # Keep the on-disk arm name short: TensorBoard event filenames can hit the
    # Windows MAX_PATH boundary under this deep project directory.
    treatment_model = train_arm(args, "treat_w002", args.stress_reward_weight, env)

    control_csv, control_json = probe_arm(args, "control_probe_only", control_model, args.eval_seed_base, env)
    treatment_csv, treatment_json = probe_arm(
        args,
        "treat_w002",
        treatment_model,
        args.eval_seed_base + 1000,
        env,
    )
    comparison_json, comparison_md = compare_arms(args, control_csv, treatment_csv, control_json, treatment_json, env)

    manifest = {
        "schema_version": "rl_stress_reward_ab_smoke_manifest_v1",
        "created_at": utc_now(),
        "analysis_root": str(analysis_root.resolve()),
        "timesteps": args.timesteps,
        "seed": args.seed,
        "n_envs": args.n_envs,
        "n_steps": args.n_steps,
        "batch_size": args.batch_size,
        "stress_reward_weight_treatment": args.stress_reward_weight,
        "stress_reward_reference": args.stress_reward_reference,
        "stress_reward_clip": args.stress_reward_clip,
        "eval_layouts": args.eval_layouts,
        "control_model": str(control_model),
        "treatment_model": str(treatment_model),
        "control_probe_csv": str(control_csv),
        "treatment_probe_csv": str(treatment_csv),
        "comparison_json": str(comparison_json),
        "comparison_md": str(comparison_md),
        "previous_manifest": previous_manifest,
    }
    write_json(manifest_path, manifest)
    print(f"Wrote A/B smoke manifest to: {manifest_path}")


if __name__ == "__main__":
    main()
