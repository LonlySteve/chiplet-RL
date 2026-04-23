"""
Run a resumable repeated A/B evaluation for RL stress reward coupling.

This script trains/probes:
- one control arm per seed with stress_reward_weight=0.0
- one treatment arm per requested stress reward weight

It then checks the gate:
- treatment stress_score_v2 mean must be lower than the matching control
- treatment HPWL mean must not degrade by more than the configured threshold
- treatment placement_quality mean must not drop by more than the configured threshold
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from rl_stress_probe import DEFAULT_RISK_LABEL_V2_BUNDLE, DEFAULT_RISK_LABEL_V2_LOADS
from stress_pipeline_common import read_json, utc_now, write_csv, write_json


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ANALYSIS_ROOT = (
    SCRIPT_DIR
    / "stress_pipeline_layered_labelv2_pilot_30layouts"
    / "analysis"
    / "rlsr_ab50k"
)
DEFAULT_REUSE_SMOKE_ROOT = (
    SCRIPT_DIR
    / "stress_pipeline_layered_labelv2_pilot_30layouts"
    / "analysis"
    / "rl_stress_reward_ab_smoke_50k"
)


@dataclass(frozen=True)
class Arm:
    """One train/probe arm."""

    seed: int
    weight: float
    arm_name: str
    label: str


def make_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    p = argparse.ArgumentParser(description="Run repeated RL stress reward A/B evaluation.")
    p.add_argument("--analysis-root", default=str(DEFAULT_ANALYSIS_ROOT), help="Experiment output root.")
    p.add_argument("--reuse-smoke-root", default=str(DEFAULT_REUSE_SMOKE_ROOT), help="Optional seed=42 smoke root to reuse.")
    p.add_argument("--no-reuse-smoke", action="store_true", help="Disable reuse of completed seed=42 smoke models.")
    p.add_argument("--seeds", default="42,123,777", help="Comma-separated training seeds.")
    p.add_argument("--weights", default="0.01,0.02,0.05", help="Comma-separated treatment weights.")
    p.add_argument("--timesteps", type=int, default=50000, help="Training timesteps per arm.")
    p.add_argument("--grid-size", type=int, default=40, help="Placement grid size.")
    p.add_argument("--n-envs", type=int, default=1, help="PPO env count.")
    p.add_argument("--n-steps", type=int, default=2048, help="PPO rollout length.")
    p.add_argument("--batch-size", type=int, default=128, help="PPO batch size.")
    p.add_argument("--device", default="cpu", help="PPO device.")
    p.add_argument("--hpwl-reward-weight", type=float, default=1.0, help="Weight for dense/final HPWL reward terms.")
    p.add_argument(
        "--stress-probe-bundle",
        default=str(DEFAULT_RISK_LABEL_V2_BUNDLE),
        help="Stress surrogate model/bundle directory used for reward logging/coupling.",
    )
    p.add_argument(
        "--stress-probe-loads",
        default=str(DEFAULT_RISK_LABEL_V2_LOADS),
        help="Stress probe load case CSV used for reward logging/coupling.",
    )
    p.add_argument("--stress-probe-device", default="cpu", help="Stress probe device.")
    p.add_argument("--stress-reward-reference", type=float, default=3.5, help="Stress reward reference score.")
    p.add_argument("--stress-reward-clip", type=float, default=1.0, help="Stress reward normalized clip.")
    p.add_argument("--eval-layouts", type=int, default=50, help="Offline probe layouts per trained model.")
    p.add_argument("--eval-seed-base", type=int, default=20000, help="Base rollout seed for probes.")
    p.add_argument("--eval-max-attempts", type=int, default=600, help="Max attempts for offline probes.")
    p.add_argument("--hpwl-degrade-threshold", type=float, default=0.01, help="Allowed HPWL mean degradation fraction.")
    p.add_argument(
        "--quality-drop-threshold",
        type=float,
        default=0.01,
        help="Allowed absolute placement_quality mean decrease.",
    )
    p.add_argument("--force-train", action="store_true", help="Re-run training even if a completed model exists.")
    p.add_argument("--force-probe", action="store_true", help="Re-run probes even if outputs exist.")
    p.add_argument("--force-summary", action="store_true", help="Rebuild summary even when probes are incomplete.")
    p.add_argument("--max-new-train-arms", type=int, default=0, help="Limit newly trained arms; 0 means no limit.")
    p.add_argument("--plan-only", action="store_true", help="Print/write planned arms without running training/probes.")
    p.add_argument("--stream-output", action="store_true", help="Stream subprocess output instead of logging to files.")
    return p


def parse_ints(text: str) -> list[int]:
    """Parse comma-separated ints."""
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def parse_floats(text: str) -> list[float]:
    """Parse comma-separated floats."""
    return [float(item.strip()) for item in text.split(",") if item.strip()]


def weight_arm_name(weight: float) -> str:
    """Build a short path-safe weight name."""
    return f"w{int(round(weight * 1000)):03d}"


def make_env(omp_threads: int = 4) -> dict[str, str]:
    """Create a stable Windows/PyTorch subprocess environment."""
    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["MKL_NUM_THREADS"] = str(omp_threads)
    return env


def newest_completed_model(save_root: Path, timesteps: int) -> Path | None:
    """Find a completed model, preferring final over exact-step checkpoint."""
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


def maybe_reuse_smoke_model(args: argparse.Namespace, arm: Arm) -> Path | None:
    """Reuse already completed seed=42 smoke models when they match this repeated A/B."""
    if args.no_reuse_smoke or arm.seed != 42 or args.timesteps != 50000:
        return None
    smoke_root = Path(args.reuse_smoke_root)
    if abs(arm.weight) <= 1e-12:
        return newest_completed_model(smoke_root / "models" / "control_probe_only", args.timesteps)
    if abs(arm.weight - 0.02) <= 1e-12:
        return newest_completed_model(smoke_root / "models" / "treat_w002", args.timesteps)
    return None


def arm_model_root(args: argparse.Namespace, arm: Arm) -> Path:
    """Return model root for an arm."""
    return Path(args.analysis_root) / "models" / f"s{arm.seed}" / arm.arm_name


def arm_log_root(args: argparse.Namespace, arm: Arm) -> Path:
    """Return log root for an arm."""
    return Path(args.analysis_root) / "logs" / f"s{arm.seed}" / arm.arm_name


def arm_probe_paths(args: argparse.Namespace, arm: Arm) -> tuple[Path, Path]:
    """Return probe CSV and summary JSON paths for an arm."""
    root = Path(args.analysis_root) / "probes" / f"s{arm.seed}"
    return root / f"{arm.arm_name}.csv", root / f"{arm.arm_name}.summary.json"


def run_step(name: str, command: list[str], log_path: Path | None, env: dict[str, str], stream_output: bool) -> None:
    """Run a subprocess, optionally redirecting output to a log file."""
    print(f"[{utc_now()}] START {name}", flush=True)
    print("  " + " ".join(command), flush=True)
    if stream_output:
        subprocess.run(command, check=True, cwd=str(Path.cwd()), env=env)
    else:
        assert log_path is not None
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            log.write(f"[{utc_now()}] START {name}\n")
            log.write(" ".join(command) + "\n\n")
            log.flush()
            subprocess.run(command, check=True, cwd=str(Path.cwd()), env=env, stdout=log, stderr=subprocess.STDOUT)
            log.write(f"\n[{utc_now()}] DONE {name}\n")
    print(f"[{utc_now()}] DONE  {name}", flush=True)


def train_arm(args: argparse.Namespace, arm: Arm, env: dict[str, str]) -> tuple[Path | None, str, bool]:
    """Train or reuse one arm. Returns model path, source, whether new training happened."""
    if not args.force_train:
        existing = newest_completed_model(arm_model_root(args, arm), args.timesteps)
        if existing:
            print(f"[{utc_now()}] SKIP train {arm.label} -> {existing}", flush=True)
            return existing, "analysis_root", False

        reused = maybe_reuse_smoke_model(args, arm)
        if reused:
            print(f"[{utc_now()}] REUSE train {arm.label} -> {reused}", flush=True)
            return reused, "reuse_smoke_root", False

    command = [
        sys.executable,
        str(SCRIPT_DIR / "train_fpc_rl.py"),
        "train",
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
        "--seed",
        str(arm.seed),
        "--log-dir",
        str(arm_log_root(args, arm)),
        "--save-dir",
        str(arm_model_root(args, arm)),
        "--device",
        args.device,
        "--hpwl-reward-weight",
        str(args.hpwl_reward_weight),
        "--enable-stress-probe",
        "--stress-probe-bundle",
        str(args.stress_probe_bundle),
        "--stress-probe-loads",
        str(args.stress_probe_loads),
        "--stress-probe-device",
        args.stress_probe_device,
        "--stress-reward-weight",
        str(arm.weight),
        "--stress-reward-reference",
        str(args.stress_reward_reference),
        "--stress-reward-clip",
        str(args.stress_reward_clip),
    ]
    log_path = Path(args.analysis_root) / "subprocess_logs" / f"train_s{arm.seed}_{arm.arm_name}.log"
    run_step(f"train_{arm.label}", command, log_path, env, args.stream_output)
    model = newest_completed_model(arm_model_root(args, arm), args.timesteps)
    if not model:
        raise FileNotFoundError(f"No completed model found after training arm={arm.label}")
    return model, "trained", True


def probe_arm(args: argparse.Namespace, arm: Arm, model_path: Path, env: dict[str, str]) -> tuple[Path, Path]:
    """Probe one trained model."""
    out_csv, out_json = arm_probe_paths(args, arm)
    if out_csv.exists() and out_json.exists() and not args.force_probe:
        print(f"[{utc_now()}] SKIP probe {arm.label} -> {out_csv}", flush=True)
        return out_csv, out_json

    seed_base = args.eval_seed_base + arm.seed * 1000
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
        "--stress-probe-bundle",
        str(args.stress_probe_bundle),
        "--stress-probe-loads",
        str(args.stress_probe_loads),
        "--stress-probe-device",
        args.stress_probe_device,
        "--max-attempts",
        str(args.eval_max_attempts),
        "--out-csv",
        str(out_csv),
        "--out-json",
        str(out_json),
    ]
    log_path = Path(args.analysis_root) / "subprocess_logs" / f"probe_s{arm.seed}_{arm.arm_name}.log"
    run_step(f"probe_{arm.label}", command, log_path, env, args.stream_output)
    return out_csv, out_json


def make_arms(seeds: list[int], weights: list[float]) -> list[Arm]:
    """Build all control and treatment arms."""
    arms: list[Arm] = []
    for seed in seeds:
        arms.append(Arm(seed=seed, weight=0.0, arm_name="w000", label=f"s{seed}_w000"))
        for weight in weights:
            arms.append(Arm(seed=seed, weight=weight, arm_name=weight_arm_name(weight), label=f"s{seed}_{weight_arm_name(weight)}"))
    return arms


def get_mean(summary: dict, field: str) -> float | None:
    """Read a mean from probe summary JSON."""
    value = ((summary or {}).get(field) or {}).get("mean")
    return None if value is None else float(value)


def relative_delta(right: float | None, left: float | None) -> float | None:
    """Return fractional delta."""
    if right is None or left in (None, 0):
        return None
    return float((right - left) / left)


def stress_gain(stress_delta: float | None) -> float | None:
    """Return positive stress gain when treatment lowers stress."""
    return None if stress_delta is None else float(-stress_delta)


def hpwl_cost(hpwl_delta: float | None) -> float | None:
    """Return positive HPWL cost; HPWL improvements have zero cost."""
    return None if hpwl_delta is None else float(max(hpwl_delta, 0.0))


def tradeoff_ratio(stress_delta: float | None, hpwl_delta: float | None) -> float | None:
    """Return stress gain per HPWL cost when the cost is positive."""
    gain = stress_gain(stress_delta)
    cost = hpwl_cost(hpwl_delta)
    if gain is None or cost is None or cost <= 1e-12:
        return None
    return float(gain / cost)


def is_dominated(point: tuple[float, float], candidates: list[tuple[float, float]]) -> bool:
    """Return True if any candidate is no worse in HPWL/stress and better in one."""
    hpwl_delta, stress_delta = point
    for other_hpwl, other_stress in candidates:
        if (
            other_hpwl <= hpwl_delta
            and other_stress <= stress_delta
            and (other_hpwl < hpwl_delta or other_stress < stress_delta)
        ):
            return True
    return False


def add_row_pareto_flags(rows: list[dict]) -> None:
    """Annotate per-seed treatment rows with Pareto dominance flags."""
    by_seed: dict[int, list[dict]] = {}
    for row in rows:
        by_seed.setdefault(int(row["seed"]), []).append(row)

    for seed_rows in by_seed.values():
        points: list[tuple[str, float, float]] = [("w000", 0.0, 0.0)]
        for row in seed_rows:
            hpwl_delta = row.get("hpwl_mean_delta_frac")
            stress_delta = row.get("stress_mean_delta_frac")
            if hpwl_delta is None or stress_delta is None:
                continue
            points.append((str(row["arm_name"]), float(hpwl_delta), float(stress_delta)))

        for row in seed_rows:
            hpwl_delta = row.get("hpwl_mean_delta_frac")
            stress_delta = row.get("stress_mean_delta_frac")
            if hpwl_delta is None or stress_delta is None:
                row["pareto_dominated"] = None
                continue
            candidates = [
                (hpwl, stress)
                for name, hpwl, stress in points
                if name != row["arm_name"]
            ]
            row["pareto_dominated"] = is_dominated((float(hpwl_delta), float(stress_delta)), candidates)


def build_summary(args: argparse.Namespace, seeds: list[int], weights: list[float], arm_records: dict[str, dict]) -> dict:
    """Build per-seed and aggregate gate summary."""
    rows = []
    by_weight: dict[str, list[dict]] = {weight_arm_name(weight): [] for weight in weights}
    for seed in seeds:
        control_key = f"s{seed}_w000"
        control_record = arm_records.get(control_key, {})
        control_summary = read_json(control_record.get("probe_json", ""), default={}) if control_record.get("probe_json") else {}
        control_hpwl = get_mean(control_summary, "hpwl_mm")
        control_quality = get_mean(control_summary, "placement_quality")
        control_stress = get_mean(control_summary, "stress_score_v2")
        for weight in weights:
            arm_name = weight_arm_name(weight)
            key = f"s{seed}_{arm_name}"
            treat_record = arm_records.get(key, {})
            treat_summary = read_json(treat_record.get("probe_json", ""), default={}) if treat_record.get("probe_json") else {}
            treat_hpwl = get_mean(treat_summary, "hpwl_mm")
            treat_quality = get_mean(treat_summary, "placement_quality")
            treat_stress = get_mean(treat_summary, "stress_score_v2")
            hpwl_delta = relative_delta(treat_hpwl, control_hpwl)
            quality_delta = None if treat_quality is None or control_quality is None else float(treat_quality - control_quality)
            stress_delta = relative_delta(treat_stress, control_stress)
            probe_complete = (
                int((control_summary or {}).get("num_scored") or 0) >= args.eval_layouts
                and int((treat_summary or {}).get("num_scored") or 0) >= args.eval_layouts
            )
            stress_down = stress_delta is not None and stress_delta < 0.0
            hpwl_ok = hpwl_delta is not None and hpwl_delta <= args.hpwl_degrade_threshold
            quality_ok = quality_delta is not None and quality_delta >= -args.quality_drop_threshold
            pass_gate = bool(probe_complete and stress_down and hpwl_ok and quality_ok)
            gain = stress_gain(stress_delta)
            cost = hpwl_cost(hpwl_delta)
            row = {
                "seed": seed,
                "weight": weight,
                "arm_name": arm_name,
                "control_hpwl_mean": control_hpwl,
                "treatment_hpwl_mean": treat_hpwl,
                "hpwl_mean_delta_frac": hpwl_delta,
                "control_quality_mean": control_quality,
                "treatment_quality_mean": treat_quality,
                "quality_mean_delta": quality_delta,
                "control_stress_mean": control_stress,
                "treatment_stress_mean": treat_stress,
                "stress_mean_delta_frac": stress_delta,
                "stress_gain_frac": gain,
                "hpwl_cost_frac": cost,
                "tradeoff_ratio": tradeoff_ratio(stress_delta, hpwl_delta),
                "joint_hpwl_stress_regression": bool(
                    stress_delta is not None and hpwl_delta is not None and stress_delta > 0.0 and hpwl_delta > 0.0
                ),
                "probe_complete": probe_complete,
                "stress_down": stress_down,
                "hpwl_degrade_within_threshold": hpwl_ok,
                "quality_drop_within_threshold": quality_ok,
                "pass_gate": pass_gate,
            }
            rows.append(row)
            by_weight[arm_name].append(row)

    add_row_pareto_flags(rows)

    aggregate = {}
    for weight in weights:
        arm_name = weight_arm_name(weight)
        weight_rows = by_weight[arm_name]
        complete_rows = [row for row in weight_rows if row["probe_complete"]]
        stress_deltas = [row["stress_mean_delta_frac"] for row in complete_rows if row["stress_mean_delta_frac"] is not None]
        hpwl_deltas = [row["hpwl_mean_delta_frac"] for row in complete_rows if row["hpwl_mean_delta_frac"] is not None]
        quality_deltas = [row["quality_mean_delta"] for row in complete_rows if row["quality_mean_delta"] is not None]
        stress_gains = [row["stress_gain_frac"] for row in complete_rows if row["stress_gain_frac"] is not None]
        hpwl_costs = [row["hpwl_cost_frac"] for row in complete_rows if row["hpwl_cost_frac"] is not None]
        tradeoffs = [row["tradeoff_ratio"] for row in complete_rows if row["tradeoff_ratio"] is not None]
        aggregate[arm_name] = {
            "weight": weight,
            "num_seeds": len(weight_rows),
            "num_complete": len(complete_rows),
            "num_pass_gate": sum(1 for row in complete_rows if row["pass_gate"]),
            "num_stress_down": sum(1 for row in complete_rows if row["stress_down"]),
            "num_joint_hpwl_stress_regression": sum(1 for row in complete_rows if row["joint_hpwl_stress_regression"]),
            "num_pareto_dominated": sum(1 for row in complete_rows if row.get("pareto_dominated") is True),
            "all_complete": len(complete_rows) == len(seeds),
            "pass_all_seeds": len(complete_rows) == len(seeds) and all(row["pass_gate"] for row in complete_rows),
            "mean_stress_delta_frac": sum(stress_deltas) / len(stress_deltas) if stress_deltas else None,
            "max_stress_delta_frac": max(stress_deltas) if stress_deltas else None,
            "mean_stress_gain_frac": sum(stress_gains) / len(stress_gains) if stress_gains else None,
            "mean_hpwl_delta_frac": sum(hpwl_deltas) / len(hpwl_deltas) if hpwl_deltas else None,
            "max_hpwl_delta_frac": max(hpwl_deltas) if hpwl_deltas else None,
            "mean_hpwl_cost_frac": sum(hpwl_costs) / len(hpwl_costs) if hpwl_costs else None,
            "mean_tradeoff_ratio": sum(tradeoffs) / len(tradeoffs) if tradeoffs else None,
            "min_tradeoff_ratio": min(tradeoffs) if tradeoffs else None,
            "mean_quality_delta": sum(quality_deltas) / len(quality_deltas) if quality_deltas else None,
            "min_quality_delta": min(quality_deltas) if quality_deltas else None,
        }

    aggregate_points = [("w000", 0.0, 0.0)]
    for arm_name, item in aggregate.items():
        if item["mean_hpwl_delta_frac"] is not None and item["mean_stress_delta_frac"] is not None:
            aggregate_points.append((arm_name, item["mean_hpwl_delta_frac"], item["mean_stress_delta_frac"]))
    for arm_name, item in aggregate.items():
        if item["mean_hpwl_delta_frac"] is None or item["mean_stress_delta_frac"] is None:
            item["pareto_dominated"] = None
            continue
        candidates = [
            (hpwl, stress)
            for name, hpwl, stress in aggregate_points
            if name != arm_name
        ]
        item["pareto_dominated"] = is_dominated(
            (float(item["mean_hpwl_delta_frac"]), float(item["mean_stress_delta_frac"])),
            candidates,
        )

    recommended = [
        name
        for name, item in aggregate.items()
        if item["pass_all_seeds"]
    ]
    pareto_candidates = [
        name
        for name, item in aggregate.items()
        if (
            item["all_complete"]
            and item["num_stress_down"] >= 2
            and item["num_joint_hpwl_stress_regression"] == 0
            and item["mean_stress_delta_frac"] is not None
            and item["mean_stress_delta_frac"] < 0.0
            and item["pareto_dominated"] is False
        )
    ]
    return {
        "schema_version": "rl_stress_reward_repeated_ab_summary_v2_pareto",
        "created_at": utc_now(),
        "analysis_root": str(Path(args.analysis_root).resolve()),
        "gate": {
            "stress_mean_must_decrease": True,
            "hpwl_mean_degrade_threshold": args.hpwl_degrade_threshold,
            "quality_mean_drop_threshold": args.quality_drop_threshold,
            "pareto_rules": {
                "stress_mean_must_decrease": True,
                "hpwl_can_increase_but_cost_is_reported": True,
                "stress_down_min_seed_count": 2,
                "no_joint_hpwl_and_stress_regression": True,
                "candidate_must_not_be_pareto_dominated": True,
            },
        },
        "seeds": seeds,
        "weights": weights,
        "hpwl_reward_weight": args.hpwl_reward_weight,
        "stress_probe_bundle": str(Path(args.stress_probe_bundle).resolve()),
        "stress_probe_loads": str(Path(args.stress_probe_loads).resolve()),
        "eval_layouts": args.eval_layouts,
        "per_seed_weight": rows,
        "by_weight": aggregate,
        "decision": {
            "reward_coupling_recommended": bool(recommended),
            "weights_passing_all_seeds": recommended,
            "pareto_candidate_weights": pareto_candidates,
            "interpretation": (
                "At least one stress reward weight passed all seed-level gates."
                if recommended
                else (
                    "No strict gate passed; at least one weight remains a Pareto candidate."
                    if pareto_candidates
                    else "No stress reward weight has passed all seed-level gates yet."
                )
            ),
        },
        "arm_records": arm_records,
    }


def write_summary_artifacts(args: argparse.Namespace, summary: dict) -> tuple[Path, Path, Path]:
    """Write summary JSON, CSV, and Markdown."""
    root = Path(args.analysis_root)
    json_path = root / "repeated_ab_summary.json"
    csv_path = root / "repeated_ab_per_seed_weight.csv"
    md_path = root / "repeated_ab_summary.md"
    write_json(json_path, summary)

    fields = [
        "seed",
        "weight",
        "arm_name",
        "control_hpwl_mean",
        "treatment_hpwl_mean",
        "hpwl_mean_delta_frac",
        "control_quality_mean",
        "treatment_quality_mean",
        "quality_mean_delta",
        "control_stress_mean",
        "treatment_stress_mean",
        "stress_mean_delta_frac",
        "stress_gain_frac",
        "hpwl_cost_frac",
        "tradeoff_ratio",
        "pareto_dominated",
        "joint_hpwl_stress_regression",
        "probe_complete",
        "stress_down",
        "hpwl_degrade_within_threshold",
        "quality_drop_within_threshold",
        "pass_gate",
    ]
    write_csv(csv_path, fields, summary["per_seed_weight"])

    lines = [
        "# RL Stress Reward Repeated A/B Summary",
        "",
        f"Generated at: {summary['created_at']}",
        f"Analysis root: `{summary['analysis_root']}`",
        "",
        "## Gate",
        "",
        "- Stress mean must decrease versus same-seed control.",
        f"- HPWL mean degradation must be <= `{summary['gate']['hpwl_mean_degrade_threshold']}`.",
        f"- Placement quality mean drop must be <= `{summary['gate']['quality_mean_drop_threshold']}`.",
        "- Pareto view also reports HPWL cost instead of treating all HPWL degradation as automatic failure.",
        f"- Probe layouts per trained model: `{summary['eval_layouts']}`.",
        "",
        "## By Weight",
        "",
        "| Weight | Complete seeds | Stress-down seeds | Joint-regression seeds | Mean stress delta | Mean HPWL delta | Mean quality delta | Mean tradeoff ratio | Pareto dominated | Strict pass seeds |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for item in summary["by_weight"].values():
        lines.append(
            "| "
            f"{item['weight']} | "
            f"{item['num_complete']}/{item['num_seeds']} | "
            f"{item['num_stress_down']} | "
            f"{item['num_joint_hpwl_stress_regression']} | "
            f"{item['mean_stress_delta_frac']} | "
            f"{item['mean_hpwl_delta_frac']} | "
            f"{item['mean_quality_delta']} | "
            f"{item['mean_tradeoff_ratio']} | "
            f"{item['pareto_dominated']} | "
            f"{item['num_pass_gate']} |"
        )
    lines.extend([
        "",
        "## Decision",
        "",
        summary["decision"]["interpretation"],
        "",
        f"Weights passing all seeds: `{summary['decision']['weights_passing_all_seeds']}`",
        f"Pareto candidate weights: `{summary['decision'].get('pareto_candidate_weights', [])}`",
        "",
        "## Per Seed And Weight",
        "",
        "| Seed | Weight | Stress delta | HPWL delta | Quality delta | Tradeoff ratio | Pareto dominated | Joint regression | Strict pass |",
        "|---:|---:|---:|---:|---:|---:|---|---|---|",
    ])
    for row in summary["per_seed_weight"]:
        lines.append(
            "| "
            f"{row['seed']} | "
            f"{row['weight']} | "
            f"{row['stress_mean_delta_frac']} | "
            f"{row['hpwl_mean_delta_frac']} | "
            f"{row['quality_mean_delta']} | "
            f"{row['tradeoff_ratio']} | "
            f"{row['pareto_dominated']} | "
            f"{row['joint_hpwl_stress_regression']} | "
            f"{row['pass_gate']} |"
        )
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, csv_path, md_path


def write_plan(args: argparse.Namespace, arms: list[Arm]) -> Path:
    """Write a planned-arm manifest."""
    rows = [
        {
            "seed": arm.seed,
            "weight": arm.weight,
            "arm_name": arm.arm_name,
            "label": arm.label,
            "model_root": str(arm_model_root(args, arm)),
            "log_root": str(arm_log_root(args, arm)),
            "probe_csv": str(arm_probe_paths(args, arm)[0]),
        }
        for arm in arms
    ]
    path = Path(args.analysis_root) / "repeated_ab_plan.json"
    write_json(
        path,
        {
            "schema_version": "rl_stress_reward_repeated_ab_plan_v1",
            "created_at": utc_now(),
            "analysis_root": str(Path(args.analysis_root).resolve()),
            "hpwl_reward_weight": args.hpwl_reward_weight,
            "arms": rows,
        },
    )
    return path


def main() -> None:
    """Run repeated A/B."""
    args = make_parser().parse_args()
    seeds = parse_ints(args.seeds)
    weights = parse_floats(args.weights)
    arms = make_arms(seeds, weights)
    Path(args.analysis_root).mkdir(parents=True, exist_ok=True)
    plan_path = write_plan(args, arms)
    print(f"Wrote repeated A/B plan to: {plan_path}", flush=True)
    if args.plan_only:
        return

    env = make_env()
    arm_records: dict[str, dict] = read_json(Path(args.analysis_root) / "arm_records.json", default={}) or {}
    new_train_count = 0

    for arm in arms:
        model_path, model_source, did_train = train_arm(args, arm, env)
        if model_path is None:
            raise FileNotFoundError(f"No model path for arm={arm.label}")
        if did_train:
            new_train_count += 1
        record = arm_records.get(arm.label, {})
        record.update(
            {
                "seed": arm.seed,
                "weight": arm.weight,
                "arm_name": arm.arm_name,
                "label": arm.label,
                "model_path": str(model_path),
                "model_source": model_source,
                "updated_at": utc_now(),
            }
        )
        arm_records[arm.label] = record
        write_json(Path(args.analysis_root) / "arm_records.json", arm_records)

        if args.max_new_train_arms and new_train_count >= args.max_new_train_arms:
            print(f"[{utc_now()}] Reached --max-new-train-arms={args.max_new_train_arms}", flush=True)
            break

    for arm in arms:
        record = arm_records.get(arm.label)
        if not record or not record.get("model_path"):
            continue
        out_csv, out_json = probe_arm(args, arm, Path(record["model_path"]), env)
        record.update(
            {
                "probe_csv": str(out_csv),
                "probe_json": str(out_json),
                "probed_at": utc_now(),
            }
        )
        arm_records[arm.label] = record
        write_json(Path(args.analysis_root) / "arm_records.json", arm_records)

    summary = build_summary(args, seeds, weights, arm_records)
    json_path, csv_path, md_path = write_summary_artifacts(args, summary)
    print(f"Wrote repeated A/B summary JSON to: {json_path}", flush=True)
    print(f"Wrote repeated A/B per-seed CSV to: {csv_path}", flush=True)
    print(f"Wrote repeated A/B summary Markdown to: {md_path}", flush=True)


if __name__ == "__main__":
    main()
