"""Stochastic checkpoint selection for AlphaChip-style PPO runs.

Evaluates sampled checkpoints with fixed seeds, then selects Pareto candidates.
Lower HPWL/route_score/bad_tail/common80_bad_tail is better.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = SCRIPT_DIR / "stress_pipeline_v3_reliability" / "routability_dataset_v6_legal_tail_hetero_trainref"
DEFAULT_ROUTE_REFERENCE = DEFAULT_DATASET / "sample_index.csv"


METRIC_FIELDS = [
    "label",
    "step",
    "model_path",
    "n_eval",
    "illegal_count",
    "hpwl_mean",
    "route_score_mean",
    "bad_tail_mean",
    "bad_tail_max",
    "common80_bad_tail_mean",
    "route_overflow_p99_mean",
    "route_overflow_max_mean",
    "weighted_score",
    "pareto",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=True)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def checkpoint_step(path: Path) -> int:
    if path.name == "fpc_v2_final.zip":
        return 10**12
    match = re.search(r"fpc_v2_(\d+)_steps\.zip$", path.name)
    return int(match.group(1)) if match else -1


def discover_checkpoints(models_root: Path, stride_steps: int, max_checkpoints: int) -> list[Path]:
    candidates = sorted(models_root.glob("**/fpc_v2_*_steps.zip"), key=lambda p: (checkpoint_step(p), p.stat().st_mtime))
    final = sorted(models_root.glob("**/fpc_v2_final.zip"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        return final[-1:] if final else []

    selected = []
    for idx, path in enumerate(candidates):
        step = checkpoint_step(path)
        if idx == 0 or idx == len(candidates) - 1 or step % max(stride_steps, 1) == 0:
            selected.append(path)
    if final:
        selected.append(final[-1])

    dedup = []
    seen = set()
    for path in selected:
        key = str(path.resolve())
        if key not in seen:
            dedup.append(path)
            seen.add(key)
    if max_checkpoints > 0 and len(dedup) > max_checkpoints:
        indices = np.linspace(0, len(dedup) - 1, max_checkpoints, dtype=int)
        dedup = [dedup[int(i)] for i in indices]
    return dedup


def safe_load_ppo(model_path: Path, device: str):
    import torch.optim
    from sb3_contrib import MaskablePPO

    import train_fpc_rl  # noqa: F401

    original_load = torch.optim.Optimizer.load_state_dict

    def safe_load(self, state_dict, strict=True):
        try:
            original_load(self, state_dict)
        except (RuntimeError, ValueError):
            print("[selector] optimizer state mismatch; skipped", flush=True)

    torch.optim.Optimizer.load_state_dict = safe_load
    try:
        return MaskablePPO.load(str(model_path.resolve()), device=device)
    finally:
        torch.optim.Optimizer.load_state_dict = original_load


def common80_metrics(env, info: dict) -> dict:
    from routability_metrics import score_layout_routability

    try:
        canvas_meta = json.loads((SCRIPT_DIR / "canvas_mask.json").read_text(encoding="utf-8"))
        scale = float(canvas_meta.get("scale", 2.7142802973469147))
    except Exception:
        scale = 2.7142802973469147
    layout = env._build_terminal_layout_record(float(info["hpwl"]))
    layout["grid_size"] = [80, 80]
    layout["mm_per_cell"] = float(200.0 / 80.0 / max(scale, 1e-6))
    for component in layout.get("components", []):
        for key in ("row", "col", "grid_h", "grid_w"):
            component.pop(key, None)
    common = score_layout_routability(layout)
    return {
        "common80_bad_tail": float(common.get("bad_tail_score", 0.0)),
    }


def summarize(label: str, model_path: Path, step: int, rows: list[dict]) -> dict:
    def values(key: str) -> np.ndarray:
        return np.asarray([float(row[key]) for row in rows if row.get(key) not in ("", None)], dtype=np.float64)

    hpwl = values("hpwl")
    route = values("route_score")
    bad = values("bad_tail")
    c80 = values("common80_bad_tail")
    p99 = values("route_overflow_p99")
    omax = values("route_overflow_max")
    row = {
        "label": label,
        "step": int(step),
        "model_path": str(model_path.resolve()),
        "n_eval": len(rows),
        "illegal_count": sum(1 for item in rows if item.get("illegal")),
        "hpwl_mean": float(hpwl.mean()) if hpwl.size else float("inf"),
        "route_score_mean": float(route.mean()) if route.size else float("inf"),
        "bad_tail_mean": float(bad.mean()) if bad.size else float("inf"),
        "bad_tail_max": float(bad.max()) if bad.size else float("inf"),
        "common80_bad_tail_mean": float(c80.mean()) if c80.size else float("inf"),
        "route_overflow_p99_mean": float(p99.mean()) if p99.size else float("inf"),
        "route_overflow_max_mean": float(omax.mean()) if omax.size else float("inf"),
        "pareto": False,
    }
    row["weighted_score"] = float(
        row["hpwl_mean"]
        + 500.0 * row["route_score_mean"]
        + 500.0 * row["bad_tail_max"]
        + 500.0 * row["common80_bad_tail_mean"]
        + 1000.0 * row["illegal_count"]
    )
    return row


def evaluate_checkpoint(args: argparse.Namespace, model_path: Path, label: str, n_eval: int) -> dict:
    from fpc_env import FPCPlacementEnv

    model = safe_load_ppo(model_path, args.device)
    env = FPCPlacementEnv(
        data_dir=str(SCRIPT_DIR),
        grid_size=int(args.grid_size),
        enable_route_probe=True,
        route_reference_csv=str(Path(args.route_reference_csv).resolve()),
        route_reward_weight=float(args.route_reward_weight),
        route_reward_reference=0.5,
        route_reward_clip=float(args.route_reward_clip),
        route_reward_mode="tail_lagrangian_hard",
        route_constraint_threshold=1.0,
        route_tail_threshold=float(args.route_tail_threshold),
        route_tail_weight=float(args.route_tail_weight),
        route_tail_lagrange_lr=float(args.route_tail_lagrange_lr),
        route_tail_lagrange_max=float(args.route_tail_lagrange_max),
        route_tail_cvar_quantile=0.8,
        route_tail_history_size=256,
        hpwl_reward_weight=float(args.hpwl_reward_weight),
        hpwl_mode="pin",
    )
    rows = []
    for ep in range(n_eval):
        obs, _ = env.reset(seed=int(args.seed_base) + ep)
        done = False
        info = {}
        while not done:
            action, _ = model.predict(obs, deterministic=False, action_masks=env.action_masks())
            obs, _, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
        common = common80_metrics(env, info) if "hpwl" in info else {"common80_bad_tail": ""}
        rows.append(
            {
                "episode": ep + 1,
                "illegal": bool(info.get("illegal", False)),
                "hpwl": info.get("hpwl", ""),
                "route_score": info.get("route_score", ""),
                "bad_tail": info.get("route_bad_tail_score", ""),
                "common80_bad_tail": common["common80_bad_tail"],
                "route_overflow_p99": info.get("route_overflow_p99", ""),
                "route_overflow_max": info.get("route_overflow_max", ""),
            }
        )
    env.close()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summarize(label, model_path, checkpoint_step(model_path), rows)


def mark_pareto(rows: list[dict]) -> None:
    keys = ["hpwl_mean", "route_score_mean", "bad_tail_max", "common80_bad_tail_mean"]
    for row in rows:
        row["pareto"] = True
        vals = [float(row[key]) for key in keys]
        for other in rows:
            if other is row:
                continue
            ovals = [float(other[key]) for key in keys]
            if all(o <= v for o, v in zip(ovals, vals)) and any(o < v for o, v in zip(ovals, vals)):
                row["pareto"] = False
                break


def select_stage2(stage1_rows: list[dict], max_candidates: int) -> list[dict]:
    picks = []
    for key in ["hpwl_mean", "route_score_mean", "bad_tail_max", "common80_bad_tail_mean", "weighted_score"]:
        picks.extend(sorted(stage1_rows, key=lambda row: float(row[key]))[:3])
    picks.extend([row for row in stage1_rows if row.get("pareto")])
    dedup = {}
    for row in picks:
        dedup[row["model_path"]] = row
    return sorted(dedup.values(), key=lambda row: float(row["weighted_score"]))[:max_candidates]


def choose_recommended(rows: list[dict], tail_max_gate: float, common80_gate: float) -> dict:
    feasible = [
        row for row in rows
        if int(row["illegal_count"]) == 0
        and float(row["bad_tail_max"]) <= tail_max_gate
        and float(row["common80_bad_tail_mean"]) <= common80_gate
    ]
    if feasible:
        best = min(feasible, key=lambda row: float(row["hpwl_mean"]))
        return {"rule": "min_hpwl_under_tail_gates", "checkpoint": best}
    best = min(rows, key=lambda row: float(row["weighted_score"]))
    return {"rule": "min_weighted_score_no_tail_gate_pass", "checkpoint": best}


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Select PPO checkpoints by fixed-seed stochastic Pareto evaluation.")
    p.add_argument("--models-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--route-reference-csv", default=str(DEFAULT_ROUTE_REFERENCE))
    p.add_argument("--grid-size", type=int, default=200)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed-base", type=int, default=20000)
    p.add_argument("--stage1-eval", type=int, default=16)
    p.add_argument("--stage2-eval", type=int, default=64)
    p.add_argument("--stride-steps", type=int, default=1_000_000)
    p.add_argument("--max-stage1-checkpoints", type=int, default=48)
    p.add_argument("--max-stage2-candidates", type=int, default=10)
    p.add_argument("--route-tail-threshold", type=float, default=0.35)
    p.add_argument("--route-tail-weight", type=float, default=1.0)
    p.add_argument("--route-tail-lagrange-lr", type=float, default=0.05)
    p.add_argument("--route-tail-lagrange-max", type=float, default=8.0)
    p.add_argument("--route-reward-weight", type=float, default=1.0)
    p.add_argument("--route-reward-clip", type=float, default=3.0)
    p.add_argument("--hpwl-reward-weight", type=float, default=1.0)
    p.add_argument("--tail-max-gate", type=float, default=0.38)
    p.add_argument("--common80-gate", type=float, default=0.37)
    return p


def main() -> None:
    args = make_parser().parse_args()
    out_dir = Path(args.out_dir).resolve()
    models_root = Path(args.models_root).resolve()
    checkpoints = discover_checkpoints(models_root, args.stride_steps, args.max_stage1_checkpoints)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found under {models_root}")

    manifest = {
        "schema_version": "alphachip_checkpoint_selector_v1",
        "created_at": utc_now(),
        "models_root": str(models_root),
        "out_dir": str(out_dir),
        "stage1_eval": int(args.stage1_eval),
        "stage2_eval": int(args.stage2_eval),
        "checkpoints": [str(path.resolve()) for path in checkpoints],
    }
    write_json(out_dir / "candidate_manifest.json", manifest)

    stage1_rows = []
    for idx, ckpt in enumerate(checkpoints, start=1):
        label = f"stage1_{idx:03d}_{ckpt.stem}"
        print(f"[{utc_now()}] stage1 {idx}/{len(checkpoints)} {ckpt}", flush=True)
        stage1_rows.append(evaluate_checkpoint(args, ckpt, label, int(args.stage1_eval)))
        write_csv(out_dir / "stage1_stochastic.csv", stage1_rows, METRIC_FIELDS)
    mark_pareto(stage1_rows)
    write_csv(out_dir / "stage1_stochastic.csv", stage1_rows, METRIC_FIELDS)

    stage2_candidates = select_stage2(stage1_rows, int(args.max_stage2_candidates))
    write_json(out_dir / "stage2_candidate_manifest.json", {"candidates": stage2_candidates})
    stage2_rows = []
    for idx, row in enumerate(stage2_candidates, start=1):
        ckpt = Path(row["model_path"])
        label = f"stage2_{idx:03d}_{ckpt.stem}"
        print(f"[{utc_now()}] stage2 {idx}/{len(stage2_candidates)} {ckpt}", flush=True)
        stage2_rows.append(evaluate_checkpoint(args, ckpt, label, int(args.stage2_eval)))
        write_csv(out_dir / "stage2_stochastic.csv", stage2_rows, METRIC_FIELDS)
    mark_pareto(stage2_rows)
    write_csv(out_dir / "stage2_stochastic.csv", stage2_rows, METRIC_FIELDS)

    summary = {
        "schema_version": "alphachip_checkpoint_selector_summary_v1",
        "created_at": utc_now(),
        "best_by_hpwl": sorted(stage2_rows, key=lambda row: float(row["hpwl_mean"]))[:5],
        "best_by_bad_tail_max": sorted(stage2_rows, key=lambda row: float(row["bad_tail_max"]))[:5],
        "best_by_common80_bad_tail": sorted(stage2_rows, key=lambda row: float(row["common80_bad_tail_mean"]))[:5],
        "pareto": [row for row in stage2_rows if row.get("pareto")],
        "recommended": choose_recommended(stage2_rows, args.tail_max_gate, args.common80_gate),
    }
    write_json(out_dir / "checkpoint_selection_summary.json", summary)
    print(f"[{utc_now()}] DONE -> {out_dir / 'checkpoint_selection_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
