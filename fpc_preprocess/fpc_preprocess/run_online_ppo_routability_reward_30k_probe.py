"""Run a formal multi-seed PPO routability experiment plus stochastic probe.

This runner trains direct HPWL + routability PPO arms from the frozen rl_2m
checkpoint, then probes stochastic rollout distributions and top-k candidates.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from stress_pipeline_common import ensure_parent, read_json, utc_now, write_csv, write_json


SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"
DEFAULT_ANALYSIS_ROOT = PIPELINE_ROOT / "analysis" / "rl_online_ppo_routability_reward_30k_probe"
DEFAULT_RESUME = SCRIPT_DIR / "fpc_rl_models" / "fpc_v2_20260401_215309_resume" / "fpc_v2_final.zip"
DEFAULT_ROUTE_REFERENCE = PIPELINE_ROOT / "routability_dataset_v1" / "sample_index.csv"


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run formal direct-routability PPO multi-seed experiment.")
    p.add_argument("--analysis-root", default=str(DEFAULT_ANALYSIS_ROOT))
    p.add_argument("--resume", default=str(DEFAULT_RESUME), help="Base RL checkpoint for all route-reward seeds.")
    p.add_argument("--route-reference-csv", default=str(DEFAULT_ROUTE_REFERENCE))
    p.add_argument("--timesteps", type=int, default=30000, help="Training timesteps per seed.")
    p.add_argument("--seeds", default="42,43,44", help="Comma-separated PPO seeds.")
    p.add_argument("--n-envs", type=int, default=1)
    p.add_argument("--n-steps", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--device", default="cuda", help="PPO/probe device.")
    p.add_argument("--route-reward-weight", type=float, default=0.05)
    p.add_argument("--route-reward-reference", type=float, default=0.5)
    p.add_argument("--route-reward-clip", type=float, default=2.0)
    p.add_argument("--probe-layouts", type=int, default=48, help="Unique stochastic layouts per arm.")
    p.add_argument("--probe-top-k", type=int, default=10, help="Top-k route candidates to summarize/export.")
    p.add_argument("--probe-max-attempts", type=int, default=240, help="Max rollout attempts per arm.")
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


def parse_seeds(raw: str) -> list[int]:
    seeds = []
    for item in str(raw).split(","):
        item = item.strip()
        if item:
            seeds.append(int(item))
    if not seeds:
        raise ValueError("No seeds provided.")
    return seeds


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


def train_seed(args: argparse.Namespace, seed: int, env: dict[str, str]) -> Path:
    analysis_root = Path(args.analysis_root)
    save_root = analysis_root / "models" / f"route_seed{seed}"
    existing = newest_completed_model(save_root, args.timesteps)
    if existing and not args.force_train:
        print(f"[{utc_now()}] SKIP train seed={seed} -> {existing}", flush=True)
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
        str(seed),
        "--log-dir",
        str(analysis_root / "logs" / f"route_seed{seed}"),
        "--save-dir",
        str(save_root),
        "--device",
        args.device,
        "--disable-tensorboard",
        "--enable-route-probe",
        "--route-reference-csv",
        str(args.route_reference_csv),
        "--route-reward-weight",
        str(args.route_reward_weight),
        "--route-reward-reference",
        str(args.route_reward_reference),
        "--route-reward-clip",
        str(args.route_reward_clip),
    ]
    run_step(
        f"train_route_seed{seed}",
        command,
        analysis_root / "logs" / f"train_route_seed{seed}.log",
        env,
        args.stream_output,
    )
    model = newest_completed_model(save_root, args.timesteps)
    if not model:
        raise FileNotFoundError(f"No completed model found after seed={seed}: {save_root}")
    return model


def probe_arm(
    args: argparse.Namespace,
    arm_name: str,
    model_path: Path,
    seed_base: int,
    env: dict[str, str],
) -> tuple[Path, Path, Path]:
    analysis_root = Path(args.analysis_root)
    out_csv = analysis_root / "probe" / f"{arm_name}.csv"
    out_json = analysis_root / "probe" / f"{arm_name}.summary.json"
    out_layouts = analysis_root / "probe" / f"{arm_name}.layouts.jsonl"
    if out_csv.exists() and out_json.exists() and out_layouts.exists() and not args.force_probe:
        print(f"[{utc_now()}] SKIP probe {arm_name} -> {out_csv}", flush=True)
        return out_csv, out_json, out_layouts

    command = [
        sys.executable,
        str(SCRIPT_DIR / "probe_rl_routability_scores.py"),
        "--source",
        "rl_checkpoint",
        "--model-path",
        str(model_path),
        "--num-layouts",
        str(args.probe_layouts),
        "--seed-base",
        str(seed_base),
        "--policy-mode",
        "stochastic",
        "--device",
        args.device,
        "--route-reference-csv",
        str(args.route_reference_csv),
        "--top-k",
        str(args.probe_top_k),
        "--max-attempts",
        str(args.probe_max_attempts),
        "--out-csv",
        str(out_csv),
        "--out-json",
        str(out_json),
        "--out-layouts-jsonl",
        str(out_layouts),
    ]
    run_step(
        f"probe_{arm_name}",
        command,
        analysis_root / "logs" / f"probe_{arm_name}.log",
        env,
        args.stream_output,
    )
    return out_csv, out_json, out_layouts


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
        return {"count": 0, "mean": None, "std": None, "min": None, "p25": None, "median": None, "p75": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "p25": float(np.percentile(arr, 25.0)),
        "median": float(np.percentile(arr, 50.0)),
        "p75": float(np.percentile(arr, 75.0)),
        "max": float(arr.max()),
    }


def summarize_rows(rows: list[dict]) -> dict:
    return {
        "n_rows": len(rows),
        "hpwl_mm": summarize_values(numeric(rows, "hpwl_mm")),
        "route_score": summarize_values(numeric(rows, "route_score")),
        "overflow_sum": summarize_values(numeric(rows, "overflow_sum")),
        "overflow_p95": summarize_values(numeric(rows, "overflow_p95")),
        "overflow_max": summarize_values(numeric(rows, "overflow_max")),
        "escape_penalty": summarize_values(numeric(rows, "escape_penalty")),
    }


def pct_delta(treatment: float | None, control: float | None) -> float | None:
    if treatment is None or control is None or abs(control) <= 1e-12:
        return None
    return float((treatment - control) / abs(control))


def top_k_rows(rows: list[dict], top_k: int) -> list[dict]:
    ranked = sorted(
        rows,
        key=lambda row: (
            float(row.get("route_score", "inf")),
            float(row.get("hpwl_mm", "inf")),
        ),
    )
    return ranked[: max(1, top_k)]


def project_rows(rows: list[dict], fieldnames: list[str]) -> list[dict]:
    """Keep only CSV-safe fields."""
    return [{field: row.get(field, "") for field in fieldnames} for row in rows]


def write_markdown_summary(path: Path, summary: dict) -> None:
    base = summary["base_arm"]
    pooled = summary["treated_pooled"]
    diagnosis = summary["diagnosis"]
    lines = [
        "# Direct Routability PPO 30k x 3 Seeds",
        "",
        f"- Created: `{summary['created_at']}`",
        f"- Resume checkpoint: `{summary['resume']}`",
        f"- Seeds: `{', '.join(str(seed) for seed in summary['seeds'])}`",
        f"- Timesteps per seed: `{summary['timesteps']}`",
        f"- Probe layouts per arm: `{summary['probe_layouts']}`",
        "",
        "## Baseline vs Treated",
        "",
        f"- Base mean route_score: `{base['route_score']['mean']:.6f}`",
        f"- Treated pooled mean route_score: `{pooled['route_score']['mean']:.6f}`",
        f"- Base median route_score: `{base['route_score']['median']:.6f}`",
        f"- Treated pooled median route_score: `{pooled['route_score']['median']:.6f}`",
        f"- Base best route_score: `{base['route_score']['min']:.6f}`",
        f"- Treated pooled best route_score: `{pooled['route_score']['min']:.6f}`",
        f"- Base mean HPWL: `{base['hpwl_mm']['mean']:.3f}`",
        f"- Treated pooled mean HPWL: `{pooled['hpwl_mm']['mean']:.3f}`",
        "",
        "## Diagnosis",
        "",
        f"- Seeds with lower mean route_score than base: `{diagnosis['seeds_better_mean_route']}/{len(summary['seeds'])}`",
        f"- Seeds with lower median route_score than base: `{diagnosis['seeds_better_median_route']}/{len(summary['seeds'])}`",
        f"- Pooled mean route_score delta: `{diagnosis['pooled_route_score_mean_pct']}`",
        f"- Pooled mean HPWL delta: `{diagnosis['pooled_hpwl_mean_pct']}`",
        f"- Distribution shift supported: `{diagnosis['distribution_shift_supported']}`",
        f"- Better single best candidate found: `{diagnosis['better_single_best_found']}`",
        "",
        "## Top-K Treated Candidates",
        "",
    ]
    for row in summary["treated_top_k"]:
        lines.append(
            f"- `{row['arm_name']}` / `{row['layout_id']}` / seed `{row['seed']}` / route_score `{float(row['route_score']):.6f}` / HPWL `{float(row['hpwl_mm']):.3f}`"
        )
    ensure_parent(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = make_parser().parse_args()
    analysis_root = Path(args.analysis_root)
    env = make_env()
    seeds = parse_seeds(args.seeds)

    base_arm_name = "base_rl2m_stochastic"
    base_model = Path(args.resume)
    _, base_summary_path, _ = probe_arm(args, base_arm_name, base_model, 80000, env)
    base_rows = read_rows(analysis_root / "probe" / f"{base_arm_name}.csv")

    seed_models: dict[int, Path] = {}
    seed_rows: dict[int, list[dict]] = {}
    for offset, seed in enumerate(seeds):
        model = train_seed(args, seed, env)
        seed_models[seed] = model
        arm_name = f"route_seed{seed}"
        probe_arm(args, arm_name, model, 81000 + offset * 1000, env)
        rows = read_rows(analysis_root / "probe" / f"{arm_name}.csv")
        for row in rows:
            row["arm_name"] = arm_name
            row["ppo_seed"] = str(seed)
        seed_rows[seed] = rows

    base_summary = summarize_rows(base_rows)
    treated_pooled_rows = [row for rows in seed_rows.values() for row in rows]
    treated_pooled_summary = summarize_rows(treated_pooled_rows)

    per_seed_summary = {}
    seeds_better_mean_route = 0
    seeds_better_median_route = 0
    base_mean_route = base_summary["route_score"]["mean"]
    base_median_route = base_summary["route_score"]["median"]
    for seed, rows in seed_rows.items():
        arm_summary = summarize_rows(rows)
        per_seed_summary[str(seed)] = {
            "model_path": str(seed_models[seed].resolve()),
            "probe_csv": str((analysis_root / "probe" / f"route_seed{seed}.csv").resolve()),
            "summary": arm_summary,
        }
        if arm_summary["route_score"]["mean"] is not None and base_mean_route is not None and arm_summary["route_score"]["mean"] < base_mean_route:
            seeds_better_mean_route += 1
        if arm_summary["route_score"]["median"] is not None and base_median_route is not None and arm_summary["route_score"]["median"] < base_median_route:
            seeds_better_median_route += 1

    base_top_k = top_k_rows([dict(row, arm_name=base_arm_name) for row in base_rows], args.probe_top_k)
    treated_top_k = top_k_rows(treated_pooled_rows, args.probe_top_k)
    base_top_k_fields = ["arm_name", "layout_id", "seed", "hpwl_mm", "route_score", "overflow_sum", "overflow_p95", "overflow_max", "escape_penalty"]
    treated_top_k_fields = ["arm_name", "layout_id", "seed", "ppo_seed", "hpwl_mm", "route_score", "overflow_sum", "overflow_p95", "overflow_max", "escape_penalty"]
    write_csv(
        analysis_root / "probe" / "base_top_k.csv",
        base_top_k_fields,
        project_rows(base_top_k, base_top_k_fields),
    )
    write_csv(
        analysis_root / "probe" / "treated_top_k.csv",
        treated_top_k_fields,
        project_rows(treated_top_k, treated_top_k_fields),
    )

    diagnosis = {
        "seeds_better_mean_route": seeds_better_mean_route,
        "seeds_better_median_route": seeds_better_median_route,
        "pooled_route_score_mean_pct": pct_delta(treated_pooled_summary["route_score"]["mean"], base_summary["route_score"]["mean"]),
        "pooled_hpwl_mean_pct": pct_delta(treated_pooled_summary["hpwl_mm"]["mean"], base_summary["hpwl_mm"]["mean"]),
        "distribution_shift_supported": bool(
            seeds_better_mean_route >= 2
            and seeds_better_median_route >= 2
            and (
                treated_pooled_summary["route_score"]["mean"] is not None
                and base_summary["route_score"]["mean"] is not None
                and treated_pooled_summary["route_score"]["mean"] < base_summary["route_score"]["mean"]
            )
        ),
        "better_single_best_found": bool(
            treated_pooled_summary["route_score"]["min"] is not None
            and base_summary["route_score"]["min"] is not None
            and treated_pooled_summary["route_score"]["min"] < base_summary["route_score"]["min"]
        ),
    }

    summary = {
        "schema_version": "ppo_routability_30k_probe_v1",
        "created_at": utc_now(),
        "analysis_root": str(analysis_root.resolve()),
        "resume": str(base_model.resolve()),
        "route_reference_csv": str(Path(args.route_reference_csv).resolve()),
        "timesteps": int(args.timesteps),
        "seeds": seeds,
        "n_envs": int(args.n_envs),
        "n_steps": int(args.n_steps),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "device": args.device,
        "route_reward_weight": float(args.route_reward_weight),
        "route_reward_reference": float(args.route_reward_reference),
        "route_reward_clip": float(args.route_reward_clip),
        "probe_layouts": int(args.probe_layouts),
        "probe_top_k": int(args.probe_top_k),
        "base_arm": base_summary,
        "per_seed": per_seed_summary,
        "treated_pooled": treated_pooled_summary,
        "base_top_k": base_top_k,
        "treated_top_k": treated_top_k,
        "diagnosis": diagnosis,
        "base_probe_summary": read_json(base_summary_path, default={}) or {},
    }
    summary_path = analysis_root / "formal_summary.json"
    write_json(summary_path, summary)
    write_markdown_summary(analysis_root / "formal_summary.md", summary)
    print(f"Wrote formal summary: {summary_path}")
    print(
        "Distribution shift supported? "
        f"{diagnosis['distribution_shift_supported']} | Better single best? {diagnosis['better_single_best_found']}"
    )


if __name__ == "__main__":
    main()
