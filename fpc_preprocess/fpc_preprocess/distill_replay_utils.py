"""Replay utilities for FlexChip teacher distillation datasets.

The compact teacher rollout export stores seed, action sequence, and per-step
teacher supervision instead of full 200x200 observations.  This module rebuilds
the environment trajectory from that compact representation and validates that
the current code/data version reproduces the exported terminal metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REMOTE_CODE_MARKER = "/root/shared-nvme/flexchip/chiplet-RL/fpc_preprocess/fpc_preprocess"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=True)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def environment_fingerprint(data_dir: Path = SCRIPT_DIR) -> dict:
    files = [
        "fpc_env.py",
        "components_features.json",
        "netlist_graph.json",
        "canvas_mask.npy",
        "export_teacher_distillation_rollouts.py",
    ]
    return {
        "data_dir": str(data_dir.resolve()),
        "files": {
            name: {
                "path": str((data_dir / name).resolve()),
                "sha256": sha256_file(data_dir / name),
            }
            for name in files
        },
    }


def remap_remote_path(path_text: str) -> str:
    """Map a known remote repo path to the local/active script directory."""
    if not path_text:
        return ""
    path = Path(path_text)
    if path.exists():
        return str(path)
    normalized = path_text.replace("\\", "/")
    if normalized.startswith(DEFAULT_REMOTE_CODE_MARKER + "/"):
        suffix = normalized[len(DEFAULT_REMOTE_CODE_MARKER) + 1 :]
        candidate = SCRIPT_DIR / suffix
        if candidate.exists():
            return str(candidate.resolve())
    return path_text


def make_env_from_manifest(manifest: dict):
    from fpc_env import FPCPlacementEnv

    route_reference_csv = remap_remote_path(str(manifest.get("route_reference_csv", "") or ""))
    return FPCPlacementEnv(
        data_dir=str(SCRIPT_DIR),
        grid_size=int(manifest.get("grid_size", 200)),
        enable_route_probe=bool(route_reference_csv),
        route_reference_csv=route_reference_csv,
        route_reward_weight=0.0,
        route_reward_reference=0.5,
        route_reward_clip=3.0,
        route_reward_mode="constraint_gated",
        route_constraint_threshold=0.45,
        route_tail_threshold=0.37,
        route_tail_weight=3.0,
        route_tail_lagrange_lr=0.05,
        route_tail_lagrange_max=8.0,
        route_tail_cvar_quantile=0.8,
        route_tail_history_size=256,
        route_overflow_p99_threshold=18.0,
        route_overflow_max_threshold=110.0,
        route_overflow_weight=1.0,
        hpwl_reward_weight=1.0,
        hpwl_mode=str(manifest.get("hpwl_mode", "pin") or "pin"),
    )


def layout_hash_from_env(env) -> str:
    payload = sorted((name, int(pos[0]), int(pos[1])) for name, pos in env._placements.items())
    text = json.dumps(payload, separators=(",", ":"))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def as_float(value: Any) -> float | None:
    if value in ("", None):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def close_float(a: Any, b: Any, tol: float) -> bool:
    fa = as_float(a)
    fb = as_float(b)
    if fa is None or fb is None:
        return fa is None and fb is None
    return math.isclose(fa, fb, rel_tol=tol, abs_tol=tol)


def bool_equal(a: Any, b: Any) -> bool:
    return bool(a) == bool(b)


def load_step_records(dataset_dir: Path, include_topk: bool = False) -> tuple[dict[tuple[int, int], dict], dict]:
    shard_dir = dataset_dir / "shards"
    records: dict[tuple[int, int], dict] = {}
    summary = {
        "num_shards": 0,
        "num_steps": 0,
        "num_topk_entries": 0,
        "nonfinite_topk_probs": 0,
        "nonfinite_topk_logits": 0,
        "nonfinite_selected_prob": 0,
        "nonfinite_selected_logprob": 0,
        "nonfinite_entropy": 0,
        "nonfinite_value": 0,
    }
    for shard_path in sorted(shard_dir.glob("rollout_shard_*.npz")):
        data = np.load(shard_path)
        n = int(data["action"].shape[0])
        offsets = data["topk_offsets"]
        if offsets.shape[0] != n + 1:
            raise ValueError(f"{shard_path.name}: topk_offsets length mismatch")
        if int(offsets[-1]) != int(data["topk_actions"].shape[0]):
            raise ValueError(f"{shard_path.name}: topk_offsets final value mismatch")

        summary["num_shards"] += 1
        summary["num_steps"] += n
        summary["num_topk_entries"] += int(data["topk_actions"].shape[0])
        for key, target in [
            ("topk_probs", "nonfinite_topk_probs"),
            ("topk_logits", "nonfinite_topk_logits"),
            ("selected_prob", "nonfinite_selected_prob"),
            ("selected_logprob", "nonfinite_selected_logprob"),
            ("entropy", "nonfinite_entropy"),
            ("value", "nonfinite_value"),
        ]:
            arr = data[key]
            summary[target] += int(arr.size - np.isfinite(arr).sum())

        for i in range(n):
            ep = int(data["episode_index"][i])
            step = int(data["step_index"][i])
            lo = int(offsets[i])
            hi = int(offsets[i + 1])
            key = (ep, step)
            if key in records:
                raise ValueError(f"Duplicate shard step record: episode={ep} step={step}")
            top_actions = data["topk_actions"][lo:hi]
            top_probs = data["topk_probs"][lo:hi]
            records[key] = {
                "action": int(data["action"][i]),
                "valid_action_count": int(data["valid_action_count"][i]),
                "selected_prob": float(data["selected_prob"][i]),
                "selected_logprob": float(data["selected_logprob"][i]),
                "entropy": float(data["entropy"][i]),
                "value": float(data["value"][i]),
                "reward": float(data["reward"][i]),
                "done": int(data["done"][i]),
                "topk_contains_action": int(data["action"][i]) in set(int(x) for x in top_actions),
                "topk_size": int(top_actions.shape[0]),
                "topk_prob_mass": float(np.sum(top_probs, dtype=np.float64)),
            }
            if include_topk:
                records[key]["topk_actions"] = top_actions.astype(np.int64).copy()
                records[key]["topk_probs"] = top_probs.astype(np.float32).copy()
    return records, summary


def validate_replay(
    dataset_dir: Path,
    limit_episodes: int = 0,
    float_tol: float = 1e-6,
    include_episode_details: bool = True,
) -> dict:
    dataset_dir = dataset_dir.resolve()
    manifest = read_json(dataset_dir / "manifest.json")
    summary = read_json(dataset_dir / "summary.json")
    episodes = read_jsonl(dataset_dir / "episodes.jsonl")
    step_records, shard_summary = load_step_records(dataset_dir)
    if limit_episodes > 0:
        episodes = episodes[: int(limit_episodes)]

    env = make_env_from_manifest(manifest)
    episode_reports = []
    totals = {
        "episodes_checked": 0,
        "complete_expected": 0,
        "complete_replayed": 0,
        "steps_expected": 0,
        "steps_replayed": 0,
        "missing_step_records": 0,
        "step_action_mismatch": 0,
        "valid_count_mismatch": 0,
        "invalid_actions": 0,
        "done_mismatch": 0,
        "topk_missing_action": 0,
        "layout_hash_mismatch": 0,
        "hpwl_mismatch": 0,
        "route_score_mismatch": 0,
        "bad_tail_mismatch": 0,
        "route_constraint_mismatch": 0,
        "route_feasible_mismatch": 0,
        "terminal_missing": 0,
    }

    for ep in episodes:
        ep_idx = int(ep["episode_index"])
        seed = int(ep["seed"])
        actions = [int(x) for x in ep.get("action_sequence", [])]
        totals["episodes_checked"] += 1
        totals["complete_expected"] += int(bool(ep.get("complete")))
        totals["steps_expected"] += int(ep.get("num_steps", len(actions)))

        obs, _ = env.reset(seed=seed)
        del obs
        done = False
        info: dict[str, Any] = {}
        ep_errors = []

        for step_idx, action in enumerate(actions):
            step_record = step_records.get((ep_idx, step_idx))
            mask = env.action_masks().astype(bool)
            valid_count = int(mask.sum())
            if step_record is None:
                totals["missing_step_records"] += 1
                ep_errors.append(f"missing_step_record:{step_idx}")
            else:
                if int(step_record["action"]) != action:
                    totals["step_action_mismatch"] += 1
                    ep_errors.append(f"step_action_mismatch:{step_idx}")
                if int(step_record["valid_action_count"]) != valid_count:
                    totals["valid_count_mismatch"] += 1
                    ep_errors.append(f"valid_count_mismatch:{step_idx}")
                if not bool(step_record["topk_contains_action"]):
                    totals["topk_missing_action"] += 1
                    ep_errors.append(f"topk_missing_action:{step_idx}")
            if action < 0 or action >= mask.size or not bool(mask[action]):
                totals["invalid_actions"] += 1
                ep_errors.append(f"invalid_action:{step_idx}")
                break

            _, _, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            totals["steps_replayed"] += 1
            if step_record is not None and int(step_record["done"]) != int(done):
                totals["done_mismatch"] += 1
                ep_errors.append(f"done_mismatch:{step_idx}")
            if done and step_idx + 1 < len(actions):
                ep_errors.append(f"early_done:{step_idx}")
                break

        replay_complete = ("hpwl" in info) and len(actions) == env.num_components and done
        totals["complete_replayed"] += int(replay_complete)
        if bool(ep.get("complete")) and not replay_complete:
            totals["terminal_missing"] += 1
            ep_errors.append("terminal_missing")

        replay_hash = layout_hash_from_env(env) if replay_complete else ""
        if bool(ep.get("complete")) and replay_hash != str(ep.get("layout_hash", "")):
            totals["layout_hash_mismatch"] += 1
            ep_errors.append("layout_hash_mismatch")
        if not close_float(info.get("hpwl"), ep.get("hpwl"), float_tol):
            totals["hpwl_mismatch"] += 1
            ep_errors.append("hpwl_mismatch")
        if not close_float(info.get("route_score"), ep.get("route_score"), float_tol):
            totals["route_score_mismatch"] += 1
            ep_errors.append("route_score_mismatch")
        if not close_float(info.get("route_bad_tail_score"), ep.get("route_bad_tail_score"), float_tol):
            totals["bad_tail_mismatch"] += 1
            ep_errors.append("bad_tail_mismatch")
        if not close_float(info.get("route_constraint_violation"), ep.get("route_constraint_violation"), float_tol):
            totals["route_constraint_mismatch"] += 1
            ep_errors.append("route_constraint_mismatch")
        if not bool_equal(info.get("route_feasible"), ep.get("route_feasible")):
            totals["route_feasible_mismatch"] += 1
            ep_errors.append("route_feasible_mismatch")

        if include_episode_details:
            episode_reports.append(
                {
                    "episode_index": ep_idx,
                    "seed": seed,
                    "expected_complete": bool(ep.get("complete")),
                    "replay_complete": bool(replay_complete),
                    "expected_steps": int(ep.get("num_steps", len(actions))),
                    "replay_steps": len(actions) if replay_complete else min(len(actions), env._current_step),
                    "expected_layout_hash": ep.get("layout_hash", ""),
                    "replay_layout_hash": replay_hash,
                    "expected_hpwl": ep.get("hpwl"),
                    "replay_hpwl": as_float(info.get("hpwl")),
                    "expected_route_score": ep.get("route_score"),
                    "replay_route_score": as_float(info.get("route_score")),
                    "expected_bad_tail": ep.get("route_bad_tail_score"),
                    "replay_bad_tail": as_float(info.get("route_bad_tail_score")),
                    "expected_route_feasible": ep.get("route_feasible"),
                    "replay_route_feasible": info.get("route_feasible"),
                    "errors": ep_errors,
                }
            )

    env.close()
    hard_error_keys = [
        "missing_step_records",
        "step_action_mismatch",
        "valid_count_mismatch",
        "invalid_actions",
        "done_mismatch",
        "topk_missing_action",
        "layout_hash_mismatch",
        "hpwl_mismatch",
        "route_score_mismatch",
        "bad_tail_mismatch",
        "route_constraint_mismatch",
        "route_feasible_mismatch",
        "terminal_missing",
    ]
    passed = all(int(totals[key]) == 0 for key in hard_error_keys)
    return {
        "schema_version": "distill_replay_validation_v1",
        "created_at": utc_now(),
        "dataset_dir": str(dataset_dir),
        "manifest": manifest,
        "summary": summary,
        "environment_fingerprint": environment_fingerprint(SCRIPT_DIR),
        "shard_summary": shard_summary,
        "totals": totals,
        "passed": bool(passed),
        "episodes": episode_reports,
    }


def write_markdown_report(path: Path, report: dict) -> None:
    totals = report["totals"]
    shard = report["shard_summary"]
    lines = [
        "# Distillation Replay Validation",
        "",
        f"Generated: `{report['created_at']}`",
        f"Dataset: `{report['dataset_dir']}`",
        f"Passed: `{report['passed']}`",
        "",
        "## Totals",
        "",
        "| metric | value |",
        "| --- | ---: |",
    ]
    for key in sorted(totals):
        lines.append(f"| {key} | {totals[key]} |")
    lines.extend(
        [
            "",
            "## Shards",
            "",
            "| metric | value |",
            "| --- | ---: |",
        ]
    )
    for key in sorted(shard):
        lines.append(f"| {key} | {shard[key]} |")
    failing = [ep for ep in report.get("episodes", []) if ep.get("errors")]
    lines.extend(["", "## Failing Episodes", ""])
    if not failing:
        lines.append("None.")
    else:
        for ep in failing[:50]:
            lines.append(
                f"- episode `{ep['episode_index']}` seed `{ep['seed']}`: "
                + ", ".join(ep.get("errors", []))
            )
        if len(failing) > 50:
            lines.append(f"- ... {len(failing) - 50} more")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Validate compact FlexChip teacher distillation replay data.")
    sub = p.add_subparsers(dest="cmd")

    v = sub.add_parser("validate")
    v.add_argument("--dataset-dir", required=True)
    v.add_argument("--out-json", default="")
    v.add_argument("--out-md", default="")
    v.add_argument("--limit-episodes", type=int, default=0)
    v.add_argument("--float-tol", type=float, default=1e-6)
    v.add_argument("--no-episode-details", action="store_true")
    v.add_argument("--fail-on-mismatch", action="store_true")
    return p


def main() -> None:
    args = make_parser().parse_args()
    if args.cmd != "validate":
        raise SystemExit("Expected subcommand: validate")
    report = validate_replay(
        dataset_dir=Path(args.dataset_dir),
        limit_episodes=int(args.limit_episodes),
        float_tol=float(args.float_tol),
        include_episode_details=not bool(args.no_episode_details),
    )
    if args.out_json:
        write_json(Path(args.out_json), report)
    else:
        print(json.dumps(report, indent=2, ensure_ascii=True))
    if args.out_md:
        write_markdown_report(Path(args.out_md), report)
    print(
        f"Replay validation passed={report['passed']} "
        f"episodes={report['totals']['episodes_checked']} "
        f"steps={report['totals']['steps_replayed']}",
        flush=True,
    )
    if args.fail_on_mismatch and not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    sys.path.insert(0, str(SCRIPT_DIR))
    main()
