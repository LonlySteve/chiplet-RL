"""Export compact PPO teacher rollouts for FlexChip policy distillation.

The exporter is intentionally read-only with respect to the teacher checkpoint.
It writes a new dataset directory containing:

- manifest.json: run/schema metadata.
- episodes.jsonl: one terminal summary per episode, including action sequence.
- layouts.jsonl: final layout records compatible with the stress pipeline.
- shards/*.npz: per-step teacher supervision arrays.

By default the shard format stores compact supervision: selected action,
selected probability/log-probability, entropy/value diagnostics, and teacher
top-k valid action probabilities. Full observation tensors are optional because
200x200 placement observations are large; student training can reconstruct
states from the saved seed and action prefix when needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.distributions import Distribution


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ROUTE_REFERENCE = (
    SCRIPT_DIR
    / "stress_pipeline_v3_reliability"
    / "routability_dataset_v6_legal_tail_hetero_trainref"
    / "sample_index.csv"
)


Distribution.set_default_validate_args(False)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=True)


def append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")


def safe_float(value: Any) -> float | None:
    if value in ("", None):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def layout_hash_from_env(env) -> str:
    payload = sorted((name, int(pos[0]), int(pos[1])) for name, pos in env._placements.items())
    text = json.dumps(payload, separators=(",", ":"))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def placement_signature(layout: dict) -> str:
    parts = []
    for row in sorted(layout.get("components", []), key=lambda item: item.get("refdes", "")):
        if "row" in row and "col" in row:
            parts.append(f"{row.get('refdes')}@{int(row['row'])},{int(row['col'])}")
        else:
            parts.append(
                f"{row.get('refdes')}@{float(row.get('center_x_mm', 0.0)):.4f},"
                f"{float(row.get('center_y_mm', 0.0)):.4f}"
            )
    return "|".join(parts)


def load_model(model_path: Path, device: str):
    import torch.optim
    from sb3_contrib import MaskablePPO

    import train_fpc_rl  # noqa: F401 - registers custom policy/extractor classes

    original_load = torch.optim.Optimizer.load_state_dict

    def safe_load(self, state_dict, strict=True):
        try:
            original_load(self, state_dict)
        except (RuntimeError, ValueError):
            print("[distill-export] optimizer state mismatch; skipped", flush=True)

    torch.optim.Optimizer.load_state_dict = safe_load
    try:
        return MaskablePPO.load(str(model_path.resolve()), device=device)
    finally:
        torch.optim.Optimizer.load_state_dict = original_load


def make_env(args: argparse.Namespace):
    from fpc_env import FPCPlacementEnv

    route_reference_csv = str(Path(args.route_reference_csv).resolve()) if args.route_reference_csv else ""
    return FPCPlacementEnv(
        data_dir=str(SCRIPT_DIR),
        grid_size=int(args.grid_size),
        enable_route_probe=bool(args.enable_route_probe or route_reference_csv),
        route_reference_csv=route_reference_csv,
        route_reward_weight=0.0,
        route_reward_reference=0.5,
        route_reward_clip=float(args.route_reward_clip),
        route_reward_mode=str(args.route_reward_mode),
        route_constraint_threshold=float(args.route_constraint_threshold),
        route_tail_threshold=float(args.route_tail_threshold),
        route_tail_weight=float(args.route_tail_weight),
        route_tail_lagrange_lr=float(args.route_tail_lagrange_lr),
        route_tail_lagrange_max=float(args.route_tail_lagrange_max),
        route_tail_cvar_quantile=float(args.route_tail_cvar_quantile),
        route_tail_history_size=int(args.route_tail_history_size),
        route_overflow_p99_threshold=float(args.route_overflow_p99_threshold),
        route_overflow_max_threshold=float(args.route_overflow_max_threshold),
        route_overflow_weight=float(args.route_overflow_weight),
        hpwl_reward_weight=1.0,
        hpwl_mode=str(args.hpwl_mode),
    )


def obs_to_numpy(obs: dict[str, Any]) -> dict[str, np.ndarray]:
    return {key: np.asarray(value).copy() for key, value in obs.items()}


def teacher_distribution(model, obs: dict, action_mask: np.ndarray):
    obs_tensor, _ = model.policy.obs_to_tensor(obs)
    mask = np.asarray(action_mask, dtype=bool).reshape(1, -1)
    with torch.no_grad():
        try:
            dist = model.policy.get_distribution(obs_tensor, action_masks=mask)
        except TypeError:
            dist = model.policy.get_distribution(obs_tensor)
            if hasattr(dist, "apply_masking"):
                dist.apply_masking(mask)
        values = None
        if hasattr(model.policy, "predict_values"):
            try:
                values = model.policy.predict_values(obs_tensor)
            except Exception:
                values = None
    base_dist = getattr(dist, "distribution", dist)
    probs = getattr(base_dist, "probs", None)
    logits = getattr(base_dist, "logits", None)
    entropy = getattr(base_dist, "entropy", None)
    if probs is None:
        raise RuntimeError("Could not extract teacher action probabilities.")
    probs_np = probs.detach().cpu().numpy().reshape(-1).astype(np.float32)
    logits_np = None
    if logits is not None:
        logits_np = logits.detach().cpu().numpy().reshape(-1).astype(np.float32)
    entropy_value = None
    if entropy is not None:
        entropy_value = float(entropy().detach().cpu().numpy().reshape(-1)[0])
    value_value = None
    if values is not None:
        value_value = float(values.detach().cpu().numpy().reshape(-1)[0])
    return probs_np, logits_np, entropy_value, value_value


def select_teacher_action(
    model,
    obs: dict,
    action_mask: np.ndarray,
    probs: np.ndarray,
    deterministic: bool,
) -> int:
    if deterministic:
        valid = np.flatnonzero(action_mask)
        return int(valid[np.argmax(probs[valid])])
    action, _ = model.predict(obs, deterministic=False, action_masks=action_mask)
    return int(action)


def topk_valid_distribution(
    action_mask: np.ndarray,
    probs: np.ndarray,
    logits: np.ndarray | None,
    action: int,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.flatnonzero(action_mask)
    if valid.size == 0:
        return np.asarray([], dtype=np.int32), np.asarray([], dtype=np.float32), np.asarray([], dtype=np.float32)
    if top_k <= 0 or top_k >= valid.size:
        selected = valid
    else:
        valid_probs = probs[valid]
        local = np.argpartition(-valid_probs, kth=min(top_k - 1, valid_probs.size - 1))[:top_k]
        selected = valid[local]
        if action not in set(int(x) for x in selected):
            selected = np.concatenate([selected, np.asarray([action], dtype=selected.dtype)])
    order = np.argsort(-probs[selected])
    selected = selected[order].astype(np.int32)
    selected_probs = probs[selected].astype(np.float32)
    if logits is None:
        selected_logits = np.log(np.maximum(selected_probs, 1e-45)).astype(np.float32)
    else:
        selected_logits = logits[selected].astype(np.float32)
    return selected, selected_probs, selected_logits


def build_layout_record(env, info: dict, layout_id: str, args: argparse.Namespace, seed: int, mode: str) -> dict:
    layout = env._build_terminal_layout_record(float(info["hpwl"]))
    layout["schema_version"] = "layout_v1"
    layout["layout_id"] = layout_id
    layout["board_id"] = args.board_id
    layout["source_type"] = args.source_type
    layout["source_run"] = args.source_run
    layout["source_model_path"] = str(Path(args.model_path).resolve())
    layout["seed"] = int(seed)
    layout["policy_mode"] = mode
    layout["layout_hash"] = layout_hash_from_env(env)
    layout["terminal_info"] = info
    layout["placement_signature"] = placement_signature(layout)
    layout["is_placeholder"] = False
    return layout


def flush_shard(out_dir: Path, shard_index: int, rows: list[dict], obs_rows: list[dict] | None) -> dict:
    if not rows:
        return {}

    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_name = f"rollout_shard_{shard_index:05d}.npz"
    shard_path = shard_dir / shard_name

    topk_offsets = [0]
    topk_actions = []
    topk_probs = []
    topk_logits = []
    for row in rows:
        topk_actions.extend(row.pop("topk_actions"))
        topk_probs.extend(row.pop("topk_probs"))
        topk_logits.extend(row.pop("topk_logits"))
        topk_offsets.append(len(topk_actions))

    arrays = {
        "episode_index": np.asarray([row["episode_index"] for row in rows], dtype=np.int32),
        "step_index": np.asarray([row["step_index"] for row in rows], dtype=np.int16),
        "action": np.asarray([row["action"] for row in rows], dtype=np.int32),
        "valid_action_count": np.asarray([row["valid_action_count"] for row in rows], dtype=np.int32),
        "selected_prob": np.asarray([row["selected_prob"] for row in rows], dtype=np.float32),
        "selected_logprob": np.asarray([row["selected_logprob"] for row in rows], dtype=np.float32),
        "entropy": np.asarray([row["entropy"] for row in rows], dtype=np.float32),
        "value": np.asarray([row["value"] for row in rows], dtype=np.float32),
        "reward": np.asarray([row["reward"] for row in rows], dtype=np.float32),
        "done": np.asarray([row["done"] for row in rows], dtype=np.uint8),
        "topk_offsets": np.asarray(topk_offsets, dtype=np.int64),
        "topk_actions": np.asarray(topk_actions, dtype=np.int32),
        "topk_probs": np.asarray(topk_probs, dtype=np.float32),
        "topk_logits": np.asarray(topk_logits, dtype=np.float32),
    }

    if obs_rows:
        keys = sorted(obs_rows[0].keys())
        for key in keys:
            arrays[f"obs/{key}"] = np.stack([row[key] for row in obs_rows]).astype(np.float32)

    np.savez_compressed(shard_path, **arrays)
    return {
        "path": str(shard_path),
        "num_steps": len(rows),
        "num_topk_entries": len(topk_actions),
    }


def export_rollouts(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory is not empty: {out_dir}. Use --overwrite to replace metadata files.")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        for name in ("episodes.jsonl", "layouts.jsonl", "manifest.json", "summary.json", "shard_manifest.json"):
            path = out_dir / name
            if path.exists():
                path.unlink()
        shard_dir = out_dir / "shards"
        if shard_dir.exists():
            for path in shard_dir.glob("rollout_shard_*.npz"):
                path.unlink()

    model_path = Path(args.model_path).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Teacher checkpoint not found: {model_path}")

    model = load_model(model_path, args.device)
    env = make_env(args)
    deterministic = args.policy_mode == "deterministic"
    obs_mode_full = args.obs_mode == "full"

    manifest = {
        "schema_version": "teacher_distillation_rollouts_v1",
        "created_at": utc_now(),
        "model_path": str(model_path),
        "source_run": args.source_run,
        "source_type": args.source_type,
        "layout_prefix": args.layout_prefix,
        "board_id": args.board_id,
        "grid_size": int(args.grid_size),
        "num_episodes_requested": int(args.num_episodes),
        "seed_base": int(args.seed_base),
        "policy_mode": args.policy_mode,
        "top_k": int(args.top_k),
        "obs_mode": args.obs_mode,
        "route_reference_csv": str(Path(args.route_reference_csv).resolve()) if args.route_reference_csv else "",
        "hpwl_mode": args.hpwl_mode,
        "outputs": {
            "episodes_jsonl": str(out_dir / "episodes.jsonl"),
            "layouts_jsonl": str(out_dir / "layouts.jsonl"),
            "shards_dir": str(out_dir / "shards"),
        },
    }
    write_json(out_dir / "manifest.json", manifest)

    shard_rows: list[dict] = []
    shard_obs: list[dict] | None = [] if obs_mode_full else None
    shard_manifest = []
    episode_summaries = []
    layout_rows = []
    completed = 0
    failed = 0

    for episode_idx in range(int(args.num_episodes)):
        seed = int(args.seed_base) + episode_idx
        if not deterministic:
            np.random.seed(seed)
            torch.manual_seed(seed)
        obs, _ = env.reset(seed=seed)
        done = False
        step = 0
        actions = []
        info = {}

        while not done:
            action_mask = env.action_masks().astype(bool)
            valid_count = int(action_mask.sum())
            if valid_count <= 0:
                info = {"stuck": True, "placed": step}
                break

            probs, logits, entropy, value = teacher_distribution(model, obs, action_mask)
            action = select_teacher_action(model, obs, action_mask, probs, deterministic)
            top_actions, top_probs, top_logits = topk_valid_distribution(
                action_mask=action_mask,
                probs=probs,
                logits=logits,
                action=action,
                top_k=int(args.top_k),
            )
            selected_prob = float(probs[action])
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            actions.append(int(action))

            shard_rows.append(
                {
                    "episode_index": episode_idx,
                    "step_index": step,
                    "action": int(action),
                    "valid_action_count": valid_count,
                    "selected_prob": selected_prob,
                    "selected_logprob": float(np.log(max(selected_prob, 1e-45))),
                    "entropy": float(entropy) if entropy is not None else np.nan,
                    "value": float(value) if value is not None else np.nan,
                    "reward": float(reward),
                    "done": int(done),
                    "topk_actions": top_actions.tolist(),
                    "topk_probs": top_probs.tolist(),
                    "topk_logits": top_logits.tolist(),
                }
            )
            if shard_obs is not None:
                shard_obs.append(obs_to_numpy(obs))
            obs = next_obs
            step += 1

        complete = ("hpwl" in info) and (step == env.num_components)
        layout_id = f"{args.layout_prefix}_{episode_idx + 1:06d}" if complete else None
        layout_hash = layout_hash_from_env(env) if complete else ""
        if complete:
            completed += 1
            layout = build_layout_record(env, info, layout_id, args, seed, args.policy_mode)
            layout_rows.append(layout)
            terminal_info = info
        else:
            failed += 1
            terminal_info = info

        episode_summaries.append(
            {
                "episode_index": episode_idx,
                "seed": seed,
                "complete": bool(complete),
                "num_steps": int(step),
                "action_sequence": actions,
                "layout_id": layout_id,
                "layout_hash": layout_hash,
                "hpwl": safe_float(terminal_info.get("hpwl")),
                "route_score": safe_float(terminal_info.get("route_score")),
                "route_bad_tail_score": safe_float(terminal_info.get("route_bad_tail_score")),
                "route_constraint_violation": safe_float(terminal_info.get("route_constraint_violation")),
                "route_feasible": terminal_info.get("route_feasible", ""),
            }
        )

        if len(episode_summaries) >= int(args.jsonl_flush_episodes):
            append_jsonl(out_dir / "episodes.jsonl", episode_summaries)
            append_jsonl(out_dir / "layouts.jsonl", layout_rows)
            episode_summaries = []
            layout_rows = []

        if (episode_idx + 1) % int(args.shard_episodes) == 0:
            shard_info = flush_shard(out_dir, len(shard_manifest), shard_rows, shard_obs)
            if shard_info:
                shard_manifest.append(shard_info)
            shard_rows = []
            shard_obs = [] if obs_mode_full else None
            write_json(out_dir / "shard_manifest.json", {"shards": shard_manifest})

        print(
            f"[{utc_now()}] episode {episode_idx + 1}/{args.num_episodes} "
            f"complete={complete} steps={step} hpwl={terminal_info.get('hpwl', '')}",
            flush=True,
        )

    if episode_summaries:
        append_jsonl(out_dir / "episodes.jsonl", episode_summaries)
    if layout_rows:
        append_jsonl(out_dir / "layouts.jsonl", layout_rows)
    shard_info = flush_shard(out_dir, len(shard_manifest), shard_rows, shard_obs)
    if shard_info:
        shard_manifest.append(shard_info)

    summary = {
        "schema_version": "teacher_distillation_rollouts_summary_v1",
        "created_at": utc_now(),
        "completed_episodes": completed,
        "failed_episodes": failed,
        "num_shards": len(shard_manifest),
        "shards": shard_manifest,
    }
    write_json(out_dir / "shard_manifest.json", {"shards": shard_manifest})
    write_json(out_dir / "summary.json", summary)
    env.close()


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export compact MaskablePPO teacher rollouts for distillation.")
    p.add_argument("--model-path", required=True, help="Teacher MaskablePPO checkpoint zip.")
    p.add_argument("--out-dir", required=True, help="Output distillation dataset directory.")
    p.add_argument("--source-run", default="E_frozen_continue_3M", help="Human-readable teacher run label.")
    p.add_argument("--source-type", default="ppo_teacher_distillation", help="Source tag stored on exported layouts.")
    p.add_argument("--layout-prefix", default="layout_teacher", help="Prefix for generated layout_id values.")
    p.add_argument("--board-id", default="wandai_hw_v2p4")
    p.add_argument("--num-episodes", type=int, default=64)
    p.add_argument("--seed-base", type=int, default=30000)
    p.add_argument("--policy-mode", choices=("deterministic", "stochastic"), default="stochastic")
    p.add_argument("--grid-size", type=int, default=200)
    p.add_argument("--device", default="cuda")
    p.add_argument("--top-k", type=int, default=128, help="Store top-k valid teacher actions per step; <=0 stores all valid actions.")
    p.add_argument("--obs-mode", choices=("none", "full"), default="none", help="Full obs is large at grid 200; default stores compact reconstructable trajectories.")
    p.add_argument("--shard-episodes", type=int, default=16)
    p.add_argument("--jsonl-flush-episodes", type=int, default=16)
    p.add_argument("--overwrite", action="store_true")

    p.add_argument("--enable-route-probe", action="store_true")
    p.add_argument("--route-reference-csv", default=str(DEFAULT_ROUTE_REFERENCE))
    p.add_argument("--route-reward-clip", type=float, default=3.0)
    p.add_argument("--route-reward-mode", default="constraint_gated")
    p.add_argument("--route-constraint-threshold", type=float, default=0.45)
    p.add_argument("--route-tail-threshold", type=float, default=0.37)
    p.add_argument("--route-tail-weight", type=float, default=3.0)
    p.add_argument("--route-tail-lagrange-lr", type=float, default=0.05)
    p.add_argument("--route-tail-lagrange-max", type=float, default=8.0)
    p.add_argument("--route-tail-cvar-quantile", type=float, default=0.8)
    p.add_argument("--route-tail-history-size", type=int, default=256)
    p.add_argument("--route-overflow-p99-threshold", type=float, default=18.0)
    p.add_argument("--route-overflow-max-threshold", type=float, default=110.0)
    p.add_argument("--route-overflow-weight", type=float, default=1.0)
    p.add_argument("--hpwl-mode", choices=("legacy", "pin"), default="pin")
    return p


def main() -> None:
    args = make_parser().parse_args()
    sys.path.insert(0, str(SCRIPT_DIR))
    export_rollouts(args)


if __name__ == "__main__":
    main()
