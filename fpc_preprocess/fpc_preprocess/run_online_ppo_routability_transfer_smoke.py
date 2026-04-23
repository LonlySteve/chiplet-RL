"""Run a minimal scratch-vs-transfer PPO smoke for route-aware encoder transfer."""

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
DEFAULT_OUT_ROOT = PIPELINE_ROOT / "analysis" / "rl_online_ppo_routability_transfer_smoke"
DEFAULT_ROUTE_REFERENCE = PIPELINE_ROOT / "routability_dataset_v2_ruleaware" / "sample_index.csv"
DEFAULT_TRANSFER_WEIGHTS = (
    PIPELINE_ROOT / "models" / "routability_surrogate_v2_ruleaware_seed42_cuda" / "best_model.pt"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Scratch-vs-transfer PPO smoke for route-aware encoder transfer.")
    p.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT), help="Output root.")
    p.add_argument("--timesteps", type=int, default=8192, help="Total PPO timesteps per arm.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for both arms.")
    p.add_argument("--n-envs", type=int, default=1, help="Parallel env count.")
    p.add_argument("--n-steps", type=int, default=1024, help="PPO rollout length.")
    p.add_argument("--batch-size", type=int, default=128, help="PPO batch size.")
    p.add_argument("--lr", type=float, default=3e-4, help="Learning rate.")
    p.add_argument("--device", default="cuda", help="Torch device.")
    p.add_argument("--route-reference-csv", default=str(DEFAULT_ROUTE_REFERENCE), help="Reference CSV for route-score percentiles.")
    p.add_argument("--transfer-weights", default=str(DEFAULT_TRANSFER_WEIGHTS), help="Pretrained route encoder weights.")
    p.add_argument("--route-reward-weight", type=float, default=0.05, help="Terminal route penalty weight.")
    p.add_argument("--route-reward-reference", type=float, default=0.5, help="Route reward normalization reference.")
    p.add_argument("--route-reward-clip", type=float, default=2.0, help="Route reward clip.")
    p.add_argument("--hpwl-reward-weight", type=float, default=1.0, help="Dense/final HPWL reward weight.")
    p.add_argument("--n-eval", type=int, default=12, help="Deterministic eval episodes.")
    p.add_argument("--probe-layouts", type=int, default=24, help="Stochastic probe rollout count.")
    p.add_argument("--probe-top-k", type=int, default=10, help="Top-k candidates kept in probe summary.")
    return p


def run(cmd: list[str], workdir: Path) -> None:
    print("RUN>", " ".join(str(part) for part in cmd))
    env = os.environ.copy()
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("OMP_NUM_THREADS", "1")
    subprocess.run(cmd, cwd=str(workdir), check=True, env=env)


def latest_final_model(models_root: Path) -> Path | None:
    candidates = sorted(models_root.glob("**/fpc_v2_final.zip"), key=lambda p: p.stat().st_mtime)
    return candidates[-1] if candidates else None


def ensure_train(tag: str, args: argparse.Namespace, out_root: Path, pretrained: bool) -> Path:
    arm_root = out_root / tag
    models_root = arm_root / "models"
    logs_root = arm_root / "logs"
    existing = latest_final_model(models_root)
    if existing:
        print(f"[{tag}] Reusing existing trained model: {existing}")
        return existing

    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "train_fpc_rl.py"),
        "train",
        "--total-timesteps", str(args.timesteps),
        "--grid-size", "40",
        "--n-envs", str(args.n_envs),
        "--n-steps", str(args.n_steps),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--seed", str(args.seed),
        "--gat-unfreeze-step", "2048",
        "--gat-variant", "route_v2",
        "--device", args.device,
        "--disable-tensorboard",
        "--enable-route-probe",
        "--route-reference-csv", str(Path(args.route_reference_csv).resolve()),
        "--route-reward-weight", str(args.route_reward_weight),
        "--route-reward-reference", str(args.route_reward_reference),
        "--route-reward-clip", str(args.route_reward_clip),
        "--hpwl-reward-weight", str(args.hpwl_reward_weight),
        "--stress-reward-weight", "0.0",
        "--log-dir", str(logs_root.resolve()),
        "--save-dir", str(models_root.resolve()),
    ]
    if pretrained:
        cmd.extend(["--gat-weights-path", str(Path(args.transfer_weights).resolve())])
    run(cmd, SCRIPT_DIR.parent)
    trained = latest_final_model(models_root)
    if trained is None:
        raise FileNotFoundError(f"[{tag}] Training finished but no final model was found under {models_root}")
    return trained


def ensure_eval(tag: str, args: argparse.Namespace, out_root: Path, model_path: Path) -> Path:
    arm_root = out_root / tag
    eval_csv = arm_root / "eval.csv"
    if eval_csv.exists():
        return eval_csv
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "train_fpc_rl.py"),
        "eval",
        "--model-path", str(model_path),
        "--grid-size", "40",
        "--n-eval", str(args.n_eval),
        "--device", args.device,
        "--enable-route-probe",
        "--route-reference-csv", str(Path(args.route_reference_csv).resolve()),
        "--route-reward-weight", str(args.route_reward_weight),
        "--route-reward-reference", str(args.route_reward_reference),
        "--route-reward-clip", str(args.route_reward_clip),
        "--hpwl-reward-weight", str(args.hpwl_reward_weight),
        "--stress-reward-weight", "0.0",
        "--eval-out", str(eval_csv.resolve()),
    ]
    run(cmd, SCRIPT_DIR.parent)
    return eval_csv


def ensure_probe(tag: str, args: argparse.Namespace, out_root: Path, model_path: Path) -> tuple[Path, Path]:
    arm_root = out_root / tag
    probe_csv = arm_root / "probe_stochastic.csv"
    probe_json = arm_root / "probe_stochastic.summary.json"
    probe_layouts = arm_root / "probe_stochastic.layouts.jsonl"
    if probe_json.exists():
        return probe_csv, probe_json
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "probe_rl_routability_scores.py"),
        "--source", "rl_checkpoint",
        "--model-path", str(model_path),
        "--num-layouts", str(args.probe_layouts),
        "--seed-base", "9000",
        "--policy-mode", "stochastic",
        "--device", args.device,
        "--route-reference-csv", str(Path(args.route_reference_csv).resolve()),
        "--out-csv", str(probe_csv.resolve()),
        "--out-json", str(probe_json.resolve()),
        "--out-layouts-jsonl", str(probe_layouts.resolve()),
        "--top-k", str(args.probe_top_k),
    ]
    run(cmd, SCRIPT_DIR.parent)
    return probe_csv, probe_json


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


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_md(path: Path, summary: dict) -> None:
    scratch = summary["arms"]["scratch"]
    transfer = summary["arms"]["transfer"]
    lines = [
        "# PPO Routability Transfer Smoke",
        "",
        f"- created_at: `{summary['created_at']}`",
        f"- timesteps: `{summary['timesteps']}`",
        f"- seed: `{summary['seed']}`",
        f"- route_reference_csv: `{summary['route_reference_csv']}`",
        "",
        "## Arms",
        "",
        f"- scratch model: `{scratch['model_path']}`",
        f"- transfer model: `{transfer['model_path']}`",
        "",
        "## Deterministic Eval",
        "",
        f"- scratch mean hpwl: `{scratch['eval']['mean_hpwl']:.6f}`",
        f"- scratch mean route_score: `{scratch['eval']['mean_route_score']:.6f}`",
        f"- transfer mean hpwl: `{transfer['eval']['mean_hpwl']:.6f}`",
        f"- transfer mean route_score: `{transfer['eval']['mean_route_score']:.6f}`",
        "",
        "## Stochastic Probe",
        "",
        f"- scratch probe mean hpwl: `{scratch['probe']['hpwl_mm']['mean']:.6f}`",
        f"- scratch probe mean route_score: `{scratch['probe']['route_score']['mean']:.6f}`",
        f"- transfer probe mean hpwl: `{transfer['probe']['hpwl_mm']['mean']:.6f}`",
        f"- transfer probe mean route_score: `{transfer['probe']['route_score']['mean']:.6f}`",
        "",
        "## Delta (transfer - scratch)",
        "",
        f"- deterministic mean hpwl delta: `{summary['delta']['eval_mean_hpwl']:.6f}`",
        f"- deterministic mean route_score delta: `{summary['delta']['eval_mean_route_score']:.6f}`",
        f"- probe mean hpwl delta: `{summary['delta']['probe_mean_hpwl']:.6f}`",
        f"- probe mean route_score delta: `{summary['delta']['probe_mean_route_score']:.6f}`",
        f"- probe best route_score delta: `{summary['delta']['probe_best_route_score']:.6f}`",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = make_parser().parse_args()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    scratch_model = ensure_train("scratch", args, out_root, pretrained=False)
    transfer_model = ensure_train("transfer", args, out_root, pretrained=True)

    scratch_eval_csv = ensure_eval("scratch", args, out_root, scratch_model)
    transfer_eval_csv = ensure_eval("transfer", args, out_root, transfer_model)

    _, scratch_probe_json = ensure_probe("scratch", args, out_root, scratch_model)
    _, transfer_probe_json = ensure_probe("transfer", args, out_root, transfer_model)

    scratch_eval = summarize_eval(scratch_eval_csv)
    transfer_eval = summarize_eval(transfer_eval_csv)
    scratch_probe = load_json(scratch_probe_json)
    transfer_probe = load_json(transfer_probe_json)

    summary = {
        "schema_version": "ppo_routability_transfer_smoke_v1",
        "created_at": utc_now(),
        "timesteps": int(args.timesteps),
        "seed": int(args.seed),
        "device": args.device,
        "route_reference_csv": str(Path(args.route_reference_csv).resolve()),
        "transfer_weights": str(Path(args.transfer_weights).resolve()),
        "arms": {
            "scratch": {
                "model_path": str(scratch_model.resolve()),
                "eval_csv": str(scratch_eval_csv.resolve()),
                "probe_json": str(scratch_probe_json.resolve()),
                "eval": scratch_eval,
                "probe": scratch_probe,
            },
            "transfer": {
                "model_path": str(transfer_model.resolve()),
                "eval_csv": str(transfer_eval_csv.resolve()),
                "probe_json": str(transfer_probe_json.resolve()),
                "eval": transfer_eval,
                "probe": transfer_probe,
            },
        },
        "delta": {
            "eval_mean_hpwl": float(transfer_eval["mean_hpwl"] - scratch_eval["mean_hpwl"]),
            "eval_mean_route_score": float(transfer_eval["mean_route_score"] - scratch_eval["mean_route_score"]),
            "probe_mean_hpwl": float(transfer_probe["hpwl_mm"]["mean"] - scratch_probe["hpwl_mm"]["mean"]),
            "probe_mean_route_score": float(transfer_probe["route_score"]["mean"] - scratch_probe["route_score"]["mean"]),
            "probe_best_route_score": float(transfer_probe["route_score"]["min"] - scratch_probe["route_score"]["min"]),
        },
    }

    write_json(out_root / "summary.json", summary)
    write_md(out_root / "summary.md", summary)
    print(f"Wrote summary JSON to: {out_root / 'summary.json'}")
    print(f"Wrote summary MD to: {out_root / 'summary.md'}")


if __name__ == "__main__":
    main()
