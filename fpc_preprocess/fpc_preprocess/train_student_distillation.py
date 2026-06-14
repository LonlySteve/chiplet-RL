"""Train a supervised student policy from compact PPO teacher rollouts.

This is intentionally separate from ``train_fpc_rl.py``.  The PPO script remains
the online RL entrypoint; this file only performs offline behavior distillation
on exported teacher trajectories.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.distributions import Distribution

from distill_replay_utils import (
    environment_fingerprint,
    load_step_records,
    make_env_from_manifest,
    read_json,
    read_jsonl,
    remap_remote_path,
    write_json,
)


SCRIPT_DIR = Path(__file__).resolve().parent
Distribution.set_default_validate_args(False)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_teacher_policy_state(model_path: Path, device: str) -> dict[str, torch.Tensor]:
    import torch.optim
    from sb3_contrib import MaskablePPO

    import train_fpc_rl  # noqa: F401 - registers custom policy/extractor classes

    original_load = torch.optim.Optimizer.load_state_dict

    def safe_load(self, state_dict, strict=True):
        try:
            original_load(self, state_dict)
        except (RuntimeError, ValueError):
            print("[student-distill] skipped incompatible teacher optimizer state", flush=True)

    torch.optim.Optimizer.load_state_dict = safe_load
    try:
        teacher = MaskablePPO.load(str(model_path), device=device)
        return {k: v.detach().clone() for k, v in teacher.policy.state_dict().items()}
    finally:
        torch.optim.Optimizer.load_state_dict = original_load


def copy_matching_policy_tensors(model, state: dict[str, torch.Tensor]) -> dict:
    target = model.policy.state_dict()
    copied = []
    copied_uninitialized = []
    skipped_shape = []
    missing = []
    for key, value in target.items():
        source = state.get(key)
        if source is None:
            missing.append(key)
            continue
        try:
            target_shape = tuple(value.shape)
        except RuntimeError:
            target[key] = source.detach().clone()
            copied_uninitialized.append(key)
            continue
        if tuple(source.shape) != target_shape:
            skipped_shape.append(key)
            continue
        target[key] = source.detach().clone().to(value.device)
        copied.append(key)
    model.policy.load_state_dict(target, strict=True)
    return {
        "copied": len(copied),
        "copied_uninitialized": len(copied_uninitialized),
        "missing": len(missing),
        "skipped_shape": len(skipped_shape),
        "copied_uninitialized_keys": copied_uninitialized[:50],
        "skipped_shape_keys": skipped_shape[:50],
    }


def make_student_model(args: argparse.Namespace, env, manifest: dict):
    from sb3_contrib import MaskablePPO
    from train_fpc_rl import FPCFeatureExtractor

    policy_kwargs = dict(
        features_extractor_class=FPCFeatureExtractor,
        features_extractor_kwargs=dict(
            features_dim=int(args.features_dim),
            gat_weights_path=str(args.gat_weights_path or ""),
            gat_variant=str(args.gat_variant),
            gat_hidden_dim=int(args.gat_hidden_dim),
            gat_hetero_layers=int(args.gat_hetero_layers),
            gat_hetero_structural_pools=bool(args.gat_hetero_structural_pools),
            enable_gat=not bool(args.disable_gat),
            data_dir=str(SCRIPT_DIR),
        ),
    )
    model = MaskablePPO(
        "MultiInputPolicy",
        env,
        learning_rate=float(args.lr),
        n_steps=128,
        batch_size=int(args.batch_size),
        n_epochs=1,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.0,
        max_grad_norm=float(args.max_grad_norm),
        tensorboard_log=None,
        verbose=0,
        seed=int(args.seed),
        device=str(args.device),
        policy_kwargs=policy_kwargs,
    )
    model.policy.optimizer = torch.optim.Adam(model.policy.parameters(), lr=float(args.lr), eps=1e-5)
    initialize_policy_parameters(model, env)

    init_summary = {"mode": args.init_mode}
    if args.init_mode == "teacher":
        teacher_path = Path(args.teacher_model_path or remap_remote_path(str(manifest.get("model_path", ""))))
        if not teacher_path.exists():
            raise FileNotFoundError(f"Teacher checkpoint not found for init: {teacher_path}")
        init_summary["teacher_model_path"] = str(teacher_path)
        init_summary.update(copy_matching_policy_tensors(model, load_teacher_policy_state(teacher_path, str(args.device))))
        model.policy.optimizer = torch.optim.Adam(model.policy.parameters(), lr=float(args.lr), eps=1e-5)
    return model, init_summary


def initialize_policy_parameters(model, env) -> None:
    obs, _ = env.reset(seed=0)
    mask = env.action_masks().astype(bool).reshape(1, -1)
    with torch.no_grad():
        probs, _ = distribution_probs(model.policy, stack_obs([{key: np.asarray(value).copy() for key, value in obs.items()}]), mask)
        _ = probs.shape


def split_episodes(episodes: list[dict], val_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
    rows = list(episodes)
    rng = random.Random(int(seed))
    rng.shuffle(rows)
    n_val = max(1, int(round(len(rows) * float(val_fraction)))) if len(rows) > 1 else 0
    val = sorted(rows[:n_val], key=lambda row: int(row["episode_index"]))
    train = sorted(rows[n_val:], key=lambda row: int(row["episode_index"]))
    return train, val


def stack_obs(obs_rows: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {key: np.stack([row[key] for row in obs_rows]).astype(np.float32) for key in obs_rows[0]}


def iter_batches(
    env,
    episodes: list[dict],
    step_records: dict[tuple[int, int], dict],
    batch_size: int,
    shuffle_episodes: bool,
    seed: int,
):
    order = list(episodes)
    if shuffle_episodes:
        rng = random.Random(int(seed))
        rng.shuffle(order)
    obs_batch = []
    mask_batch = []
    action_batch = []
    top_actions_batch = []
    top_probs_batch = []

    def flush():
        nonlocal obs_batch, mask_batch, action_batch, top_actions_batch, top_probs_batch
        if not obs_batch:
            return None
        max_top = max(len(row) for row in top_actions_batch)
        top_actions = np.zeros((len(obs_batch), max_top), dtype=np.int64)
        top_probs = np.zeros((len(obs_batch), max_top), dtype=np.float32)
        top_mask = np.zeros((len(obs_batch), max_top), dtype=bool)
        for i, (actions, probs) in enumerate(zip(top_actions_batch, top_probs_batch)):
            n = len(actions)
            top_actions[i, :n] = actions
            top_probs[i, :n] = probs
            top_mask[i, :n] = True
        payload = {
            "obs": stack_obs(obs_batch),
            "action_masks": np.stack(mask_batch).astype(bool),
            "actions": np.asarray(action_batch, dtype=np.int64),
            "topk_actions": top_actions,
            "topk_probs": top_probs,
            "topk_mask": top_mask,
        }
        obs_batch = []
        mask_batch = []
        action_batch = []
        top_actions_batch = []
        top_probs_batch = []
        return payload

    for ep in order:
        ep_idx = int(ep["episode_index"])
        actions = [int(x) for x in ep.get("action_sequence", [])]
        obs, _ = env.reset(seed=int(ep["seed"]))
        for step_idx, action in enumerate(actions):
            step = step_records[(ep_idx, step_idx)]
            mask = env.action_masks().astype(bool)
            if int(mask.sum()) != int(step["valid_action_count"]):
                raise RuntimeError(f"valid_count mismatch at episode={ep_idx} step={step_idx}")
            if action < 0 or action >= mask.size or not bool(mask[action]):
                raise RuntimeError(f"invalid action at episode={ep_idx} step={step_idx}: {action}")
            obs_batch.append({key: np.asarray(value).copy() for key, value in obs.items()})
            mask_batch.append(mask)
            action_batch.append(action)
            top_actions_batch.append(np.asarray(step["topk_actions"], dtype=np.int64))
            top_probs_batch.append(np.asarray(step["topk_probs"], dtype=np.float32))
            if len(obs_batch) >= int(batch_size):
                yield flush()
            if step_idx + 1 < len(actions):
                obs, _, terminated, truncated, _ = env.step(action)
                if bool(terminated or truncated):
                    raise RuntimeError(f"unexpected early done at episode={ep_idx} step={step_idx}")
    tail = flush()
    if tail is not None:
        yield tail


def distribution_probs(policy, obs: dict[str, np.ndarray], action_masks: np.ndarray):
    obs_tensor, _ = policy.obs_to_tensor(obs)
    try:
        dist = policy.get_distribution(obs_tensor, action_masks=action_masks)
    except TypeError:
        dist = policy.get_distribution(obs_tensor)
        if hasattr(dist, "apply_masking"):
            dist.apply_masking(action_masks)
    base = getattr(dist, "distribution", dist)
    probs = getattr(base, "probs", None)
    entropy = getattr(base, "entropy", None)
    if probs is None:
        raise RuntimeError("Student policy distribution does not expose probabilities.")
    entropy_value = entropy().mean() if entropy is not None else torch.tensor(0.0, device=probs.device)
    return probs, entropy_value


def batch_loss(model, batch: dict, args: argparse.Namespace, train: bool) -> dict[str, float]:
    policy = model.policy
    probs, entropy = distribution_probs(policy, batch["obs"], batch["action_masks"])
    device = probs.device
    actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=device)
    top_actions = torch.as_tensor(batch["topk_actions"], dtype=torch.long, device=device)
    top_probs = torch.as_tensor(batch["topk_probs"], dtype=torch.float32, device=device)
    top_mask = torch.as_tensor(batch["topk_mask"], dtype=torch.bool, device=device)
    mask_tensor = torch.as_tensor(batch["action_masks"], dtype=torch.bool, device=device)

    log_probs = torch.log(torch.clamp(probs, min=1e-45))
    selected_logp = log_probs.gather(1, actions.view(-1, 1)).squeeze(1)
    nll = -selected_logp.mean()

    safe_top_actions = torch.where(top_mask, top_actions, torch.zeros_like(top_actions))
    top_logp = log_probs.gather(1, safe_top_actions)
    teacher_mass = (top_probs * top_mask.float()).sum(dim=1, keepdim=True).clamp_min(1e-12)
    teacher = (top_probs / teacher_mass) * top_mask.float()
    topk_ce = -(teacher * top_logp).sum(dim=1).mean()
    invalid_mass = (probs * (~mask_tensor).float()).sum(dim=1).mean()

    with torch.no_grad():
        topk = torch.topk(probs, k=min(int(args.metrics_topk), probs.shape[1]), dim=1).indices
        top1_acc = (topk[:, :1] == actions.view(-1, 1)).any(dim=1).float().mean()
        top5_acc = (topk[:, : min(5, topk.shape[1])] == actions.view(-1, 1)).any(dim=1).float().mean()
        topn_acc = (topk == actions.view(-1, 1)).any(dim=1).float().mean()

    loss = (
        float(args.nll_weight) * nll
        + float(args.topk_ce_weight) * topk_ce
        - float(args.entropy_weight) * entropy
    )
    if train:
        policy.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=float(args.max_grad_norm))
        policy.optimizer.step()

    return {
        "loss": float(loss.detach().cpu().item()),
        "nll": float(nll.detach().cpu().item()),
        "topk_ce": float(topk_ce.detach().cpu().item()),
        "entropy": float(entropy.detach().cpu().item()),
        "invalid_mass": float(invalid_mass.detach().cpu().item()),
        "top1_acc": float(top1_acc.detach().cpu().item()),
        "top5_acc": float(top5_acc.detach().cpu().item()),
        f"top{int(args.metrics_topk)}_acc": float(topn_acc.detach().cpu().item()),
        "num_samples": int(actions.shape[0]),
    }


def run_epoch(model, env, episodes, step_records, args, train: bool, epoch: int) -> dict[str, float]:
    model.policy.set_training_mode(train)
    sums: dict[str, float] = {}
    total = 0
    with torch.set_grad_enabled(train):
        for batch in iter_batches(
            env=env,
            episodes=episodes,
            step_records=step_records,
            batch_size=int(args.batch_size),
            shuffle_episodes=train,
            seed=int(args.seed) + epoch,
        ):
            metrics = batch_loss(model, batch, args, train=train)
            n = int(metrics.pop("num_samples"))
            total += n
            for key, value in metrics.items():
                sums[key] = sums.get(key, 0.0) + float(value) * n
    return {key: value / max(total, 1) for key, value in sums.items()} | {"num_samples": float(total)}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def train(args: argparse.Namespace) -> None:
    dataset_dir = Path(args.dataset_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = read_json(dataset_dir / "manifest.json")
    episodes = [row for row in read_jsonl(dataset_dir / "episodes.jsonl") if row.get("complete")]
    step_records, shard_summary = load_step_records(dataset_dir, include_topk=True)
    train_eps, val_eps = split_episodes(episodes, float(args.val_fraction), int(args.seed))

    env = make_env_from_manifest(manifest)
    model, init_summary = make_student_model(args, env, manifest)

    history = []
    best_val = float("inf")
    best_path = out_dir / "student_best.zip"
    for epoch in range(1, int(args.epochs) + 1):
        train_metrics = run_epoch(model, env, train_eps, step_records, args, train=True, epoch=epoch)
        val_metrics = run_epoch(model, env, val_eps, step_records, args, train=False, epoch=epoch)
        row = {"epoch": epoch}
        row.update({f"train_{k}": v for k, v in train_metrics.items()})
        row.update({f"val_{k}": v for k, v in val_metrics.items()})
        history.append(row)
        print(json.dumps(row, ensure_ascii=True), flush=True)
        if val_metrics["loss"] < best_val:
            best_val = float(val_metrics["loss"])
            model.save(str(best_path))

    final_path = out_dir / "student_final.zip"
    model.save(str(final_path))
    write_csv(out_dir / "training_metrics.csv", history)
    train_summary = {
        "schema_version": "student_distillation_training_v1",
        "created_at": utc_now(),
        "dataset_dir": str(dataset_dir),
        "out_dir": str(out_dir),
        "init_summary": init_summary,
        "num_episodes": len(episodes),
        "train_episode_indices": [int(row["episode_index"]) for row in train_eps],
        "val_episode_indices": [int(row["episode_index"]) for row in val_eps],
        "shard_summary": shard_summary,
        "environment_fingerprint": environment_fingerprint(SCRIPT_DIR),
        "args": vars(args),
        "best_val_loss": best_val,
        "outputs": {
            "student_best": str(best_path),
            "student_final": str(final_path),
            "training_metrics": str(out_dir / "training_metrics.csv"),
        },
    }
    write_json(out_dir / "training_summary.json", train_summary)
    env.close()


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a student policy from FlexChip teacher distillation rollouts.")
    p.add_argument("--dataset-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--teacher-model-path", default="")
    p.add_argument("--init-mode", choices=("teacher", "random"), default="teacher")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=41000)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--features-dim", type=int, default=256)
    p.add_argument("--gat-variant", default="physical_hetero_v2", choices=("legacy", "route_v2", "physical_hetero", "physical_hetero_v2"))
    p.add_argument("--gat-hidden-dim", type=int, default=64)
    p.add_argument("--gat-hetero-layers", type=int, default=2)
    p.add_argument("--gat-hetero-structural-pools", action="store_true")
    p.add_argument("--gat-weights-path", default="")
    p.add_argument("--disable-gat", action="store_true")
    p.add_argument("--nll-weight", type=float, default=1.0)
    p.add_argument("--topk-ce-weight", type=float, default=0.25)
    p.add_argument("--entropy-weight", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--metrics-topk", type=int, default=128)
    return p


def main() -> None:
    args = make_parser().parse_args()
    sys.path.insert(0, str(SCRIPT_DIR))
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    random.seed(int(args.seed))
    train(args)


if __name__ == "__main__":
    main()
