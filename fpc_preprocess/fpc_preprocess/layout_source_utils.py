"""
Utilities for collecting FlexChip layouts from random or RL rollouts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from torch.distributions import Distribution

from stress_pipeline_common import default_stiffness_proxy, detect_component_type


Distribution.set_default_validate_args(False)


def get_default_model_path(source: str, data_dir: Path) -> Path | None:
    """Return the default checkpoint path for a named source."""
    mapping = {
        "rl_1m": data_dir / "fpc_rl_models" / "fpc_v2_20260331_213544_resume" / "fpc_v2_final.zip",
        "rl_2m": data_dir / "fpc_rl_models" / "fpc_v2_20260401_215309_resume" / "fpc_v2_final.zip",
    }
    return mapping.get(source)


def infer_source_run(model_path: Path | None) -> str | None:
    """Infer a run name from the checkpoint parent directory."""
    if model_path is None:
        return None
    return model_path.parent.name


def load_env(data_dir: Path, grid_size: int = 40):
    """Create the FlexChip environment lazily."""
    from fpc_env import FPCPlacementEnv

    return FPCPlacementEnv(data_dir=str(data_dir), grid_size=grid_size)


def load_maskable_ppo(model_path: Path, device: str = "cpu"):
    """Load a MaskablePPO checkpoint while ignoring optimizer mismatches."""
    from sb3_contrib import MaskablePPO
    import torch.optim

    _orig_load = torch.optim.Optimizer.load_state_dict

    def _safe_load(self, state_dict, strict=True):
        try:
            _orig_load(self, state_dict)
        except (ValueError, RuntimeError):
            pass

    torch.optim.Optimizer.load_state_dict = _safe_load
    try:
        return MaskablePPO.load(str(model_path), device=device)
    finally:
        torch.optim.Optimizer.load_state_dict = _orig_load


def rollout_episode(env, model=None, seed: int = 0, deterministic: bool = True) -> dict:
    """Run one full placement episode and return a structured record."""
    obs, _ = env.reset(seed=seed)
    placements = []
    done = False
    info = {}
    step = 0

    while not done:
        masks = env.action_masks()
        valid = np.where(masks)[0]
        if len(valid) == 0:
            info = {"stuck": True, "placed": step}
            break

        if model is None:
            action = int(np.random.choice(valid))
        else:
            action, _ = model.predict(obs, deterministic=deterministic, action_masks=masks)
            action = int(action)

        r, c = action // env.grid_size, action % env.grid_size
        name = env._names_sorted[step]
        ch, cw = env._gh[step], env._gw[step]
        comp = env._comp_data[name]
        footprint = str(comp.get("footprint", "") or "")
        value = str(comp.get("value", "") or "")
        comp_type = detect_component_type(name, footprint=footprint, value=value)
        mm = env._mm_per_cell

        placements.append(
            {
                "refdes": name,
                "footprint": footprint,
                "value": value,
                "place_step": step,
                "row": int(r),
                "col": int(c),
                "grid_h": int(ch),
                "grid_w": int(cw),
                "x_mm": float(c * mm),
                "y_mm": float(r * mm),
                "center_x_mm": float((c + cw / 2.0) * mm),
                "center_y_mm": float((r + ch / 2.0) * mm),
                "w_mm": float(comp.get("width_mm", 0.0)),
                "h_mm": float(comp.get("length_mm", 0.0)),
                "length_mm": float(comp.get("length_mm", 0.0)),
                "width_mm": float(comp.get("width_mm", 0.0)),
                "height_mm": float(comp.get("height_mm", 0.0)),
                "rot_deg": 0,
                "type": comp_type,
                "stiffness_proxy": default_stiffness_proxy(comp_type),
                "is_fixed": False,
                "is_placeholder": False,
            }
        )

        obs, reward, done, _, info = env.step(action)
        step += 1

    complete = ("hpwl" in info) and (len(placements) == env.num_components)
    placements_by_refdes = sorted(placements, key=lambda row: row["refdes"])
    return {
        "seed": seed,
        "complete": bool(complete),
        "hpwl_mm": float(info["hpwl"]) if "hpwl" in info else None,
        "num_placed": len(placements),
        "placements": placements_by_refdes,
        "terminal_info": info,
    }


def placement_signature(placements: list[dict]) -> str:
    """Create a stable signature for uniqueness checks."""
    parts = [
        f"{row['refdes']}@{row['row']},{row['col']}"
        for row in sorted(placements, key=lambda item: item["refdes"])
    ]
    return "|".join(parts)


def collect_layout_records(
    source: str,
    data_dir: Path,
    num_layouts: int,
    start_seed: int = 1000,
    model_path: Path | None = None,
    deterministic: bool = True,
    device: str = "cpu",
    allow_duplicates: bool = False,
    max_attempts: int | None = None,
    board_id: str = "wandai_hw_v2p4",
):
    """Collect layout records from random or RL rollouts."""
    env = load_env(data_dir)
    source_type = source
    model = None

    if source in {"rl_1m", "rl_2m", "rl_checkpoint"}:
        resolved_model_path = model_path or get_default_model_path(source, data_dir)
        if resolved_model_path is None or not resolved_model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found for source={source}: {resolved_model_path}")
        model = load_maskable_ppo(resolved_model_path, device=device)
        source_run = infer_source_run(resolved_model_path)
        source_model_path = str(resolved_model_path)
    else:
        source_run = None
        source_model_path = None

    max_attempts = max_attempts or max(num_layouts * 5, num_layouts)
    results = []
    seen = set()
    attempts = 0

    while len(results) < num_layouts and attempts < max_attempts:
        seed = start_seed + attempts
        rollout = rollout_episode(env, model=model, seed=seed, deterministic=deterministic)
        attempts += 1

        if not rollout["complete"]:
            continue

        signature = placement_signature(rollout["placements"])
        if not allow_duplicates and signature in seen:
            continue
        seen.add(signature)

        layout_id = f"layout_{source_type}_{len(results) + 1:06d}"
        results.append(
            {
                "schema_version": "layout_v1",
                "layout_id": layout_id,
                "board_id": board_id,
                "source_type": source_type,
                "source_run": source_run,
                "source_model_path": source_model_path,
                "seed": rollout["seed"],
                "grid_size": env.grid_size,
                "mm_per_cell": float(env._mm_per_cell),
                "hpwl_mm": rollout["hpwl_mm"],
                "n_components": env.num_components,
                "policy_mode": "deterministic" if deterministic else "stochastic",
                "terminal_info": rollout["terminal_info"],
                "placement_signature": signature,
                "is_placeholder": False,
                "components": rollout["placements"],
            }
        )

    summary = {
        "requested_layouts": num_layouts,
        "exported_layouts": len(results),
        "attempts": attempts,
        "source": source_type,
        "source_run": source_run,
        "source_model_path": source_model_path,
        "deterministic": deterministic,
    }
    return results, summary


def load_layout_records(path: Path) -> list[dict]:
    """Read layout JSONL records."""
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
