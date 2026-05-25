"""Train a lightweight model-based transition-aware physical hetero encoder.

This is not a full TTDM ODE/reverse-dynamics implementation. It learns a small
state-action transition model with:

  z_t = encoder(state_t)
  z_hat_{t+1} = dynamics(z_t, action)
  decoder(z_t), decoder(z_hat_{t+1}) -> region-demand summaries

It still exports the PhysicalHeteroGNNEncoder weights so train_fpc_rl.py can
load them with:

  --gat-variant physical_hetero --gat-weights-path path/to/best_encoder.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces
from torch import nn
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = SCRIPT_DIR / "stress_pipeline_v3_reliability"
DEFAULT_DATASET_DIR = PIPELINE_ROOT / "transition_dataset_v1"
DEFAULT_OUT_DIR = PIPELINE_ROOT / "models" / "transition_aware_v1"

sys.path.insert(0, str(SCRIPT_DIR))
from fpc_env import FPCPlacementEnv
from train_fpc_rl import FPCFeatureExtractor


SCALAR_TARGETS = ["delta_hpwl", "delta_route_score", "delta_bad_tail"]
ACTION_FEATURE_NAMES = [
    "action_row_norm",
    "action_col_norm",
    "component_w_norm",
    "component_h_norm",
    "is_ic",
    "is_passive",
    "progress",
]
DATASET_SCHEMA_VERSION = "transition_dataset_v2_model_based"
BASE_ARRAY_FIELDS = [
    "density_map",
    "canvas_mask",
    "boundary_dist",
    "connect_heat",
    "component_features",
    "node_positions",
    "action_features",
    "targets",
    "episode",
    "step",
    "action",
]
MODEL_BASED_FIELDS = [
    "next_density_map",
    "next_canvas_mask",
    "next_boundary_dist",
    "next_connect_heat",
    "next_node_positions",
    "current_region_demand",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(label: str) -> torch.device:
    if str(label).startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but not available; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(label)


def block_mean(values: np.ndarray, out_size: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.shape == (out_size, out_size):
        return values.astype(np.float32, copy=True)
    src_h, src_w = values.shape
    if src_h % out_size == 0 and src_w % out_size == 0:
        row_factor = src_h // out_size
        col_factor = src_w // out_size
        return values.reshape(out_size, row_factor, out_size, col_factor).mean(axis=(1, 3)).astype(np.float32)
    row_edges = np.linspace(0, src_h, out_size + 1)
    col_edges = np.linspace(0, src_w, out_size + 1)
    out = np.zeros((out_size, out_size), dtype=np.float32)
    for row in range(out_size):
        r0 = int(np.floor(row_edges[row]))
        r1 = int(np.ceil(row_edges[row + 1]))
        for col in range(out_size):
            c0 = int(np.floor(col_edges[col]))
            c1 = int(np.ceil(col_edges[col + 1]))
            block = values[r0:r1, c0:c1]
            out[row, col] = float(block.mean()) if block.size else 0.0
    return out


def downsample_obs(obs: dict[str, np.ndarray], out_size: int) -> dict[str, np.ndarray]:
    return {
        "density_map": block_mean(obs["density_map"][0], out_size)[None, ...],
        "canvas_mask": block_mean(obs["canvas_mask"][0], out_size)[None, ...],
        "boundary_dist": block_mean(obs["boundary_dist"][0], out_size)[None, ...],
        "connect_heat": block_mean(obs["connect_heat"][0], out_size)[None, ...],
        "component_features": np.asarray(obs["component_features"], dtype=np.float32).copy(),
        "node_positions": np.asarray(obs["node_positions"], dtype=np.float32).copy(),
    }


def bounded01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


def partial_route_proxy(obs: dict[str, np.ndarray], region_grid: int) -> dict[str, np.ndarray | float]:
    """Fast partial-state route proxy aligned with the physical_hetero region features.

    The direct route_score_v3 scorer is terminal-layout oriented and penalizes
    missing components heavily.  For transition pretraining we instead use the
    same demand/capacity/overflow maps the PPO hetero encoder sees.
    """

    valid = block_mean(obs["canvas_mask"][0], region_grid)
    density = block_mean(obs["density_map"][0], region_grid)
    boundary = block_mean(obs["boundary_dist"][0], region_grid)
    demand = block_mean(obs["connect_heat"][0], region_grid)
    capacity = valid * (0.15 + 0.85 * boundary) * np.maximum(1.0 - 0.92 * density, 0.05)
    overflow = np.maximum(demand - capacity, 0.0)
    valid_overflow = overflow[valid > 0.5]
    valid_capacity = capacity[valid > 0.5]

    if valid_overflow.size:
        overflow_mean = float(valid_overflow.mean())
        overflow_p95 = float(np.percentile(valid_overflow, 95.0))
        overflow_p99 = float(np.percentile(valid_overflow, 99.0))
        overflow_max = float(valid_overflow.max())
    else:
        overflow_mean = overflow_p95 = overflow_p99 = overflow_max = 0.0
    if valid_capacity.size:
        capacity_p05 = float(np.percentile(valid_capacity, 5.0))
        capacity_low_fraction = float((valid_capacity < 0.18).mean())
    else:
        capacity_p05 = 0.0
        capacity_low_fraction = 0.0

    congestion_overflow = bounded01(
        0.40 * math.tanh(overflow_mean / 0.08)
        + 0.35 * math.tanh(overflow_p95 / 0.15)
        + 0.25 * math.tanh(overflow_max / 0.25)
    )
    capacity_deficit = bounded01(
        0.65 * capacity_low_fraction + 0.35 * max(0.0, 0.35 - capacity_p05) / 0.35
    )
    escape_proxy = bounded01(0.60 * math.tanh(overflow_p95 / 0.16) + 0.40 * math.tanh(overflow_max / 0.28))
    bad_tail = bounded01(
        max(
            math.tanh(overflow_p99 / 0.18),
            math.tanh(overflow_max / 0.30),
            0.75 * escape_proxy + 0.25 * capacity_deficit,
        )
    )
    route_score = bounded01(
        0.45 * congestion_overflow
        + 0.15 * capacity_deficit
        + 0.25 * escape_proxy
        + 0.15 * bad_tail
    )
    return {
        "route_score": route_score,
        "bad_tail": bad_tail,
        "region_demand": demand.astype(np.float32, copy=False),
    }


def action_features(action: int, grid_size: int, component_features: np.ndarray) -> np.ndarray:
    row = int(action) // int(grid_size)
    col = int(action) % int(grid_size)
    comp = np.asarray(component_features, dtype=np.float32)
    return np.asarray(
        [
            (row + 0.5) / max(float(grid_size), 1.0),
            (col + 0.5) / max(float(grid_size), 1.0),
            comp[0],
            comp[1],
            comp[2],
            comp[3],
            comp[4],
        ],
        dtype=np.float32,
    )


def npz_path(dataset_dir: Path) -> Path:
    return dataset_dir / "transitions.npz"


def metadata_path(dataset_dir: Path) -> Path:
    return dataset_dir / "metadata.json"


def index_path(dataset_dir: Path) -> Path:
    return dataset_dir / "transition_index.csv"


def load_existing(dataset_dir: Path) -> tuple[dict[str, np.ndarray] | None, dict | None]:
    path = npz_path(dataset_dir)
    meta = metadata_path(dataset_dir)
    if not path.exists() or not meta.exists():
        return None, None
    arrays = dict(np.load(path, allow_pickle=False))
    with meta.open("r", encoding="utf-8") as f:
        return arrays, json.load(f)


def validate_transition_schema(arrays: dict[str, np.ndarray], meta: dict) -> None:
    schema = str((meta or {}).get("schema_version", ""))
    if schema != DATASET_SCHEMA_VERSION:
        raise ValueError(
            f"Transition dataset schema is {schema!r}, expected {DATASET_SCHEMA_VERSION!r}. "
            "Rebuild with the build subcommand and --overwrite."
        )
    missing_meta = [
        key
        for key in ["grid_size", "obs_grid_size", "region_grid", "hpwl_mode", "target_names", "action_feature_names"]
        if key not in meta
    ]
    if missing_meta:
        raise ValueError(f"Transition dataset metadata is missing {missing_meta}. Rebuild with --overwrite.")
    missing = [key for key in BASE_ARRAY_FIELDS + MODEL_BASED_FIELDS if key not in arrays]
    if missing:
        raise ValueError(f"Transition dataset is missing required fields {missing}. Rebuild with --overwrite.")

    n = int(arrays["targets"].shape[0])
    inconsistent = [key for key in BASE_ARRAY_FIELDS + MODEL_BASED_FIELDS if int(arrays[key].shape[0]) != n]
    if inconsistent:
        raise ValueError(f"Transition dataset fields have inconsistent sample counts: {inconsistent}.")

    region_grid = int(meta.get("region_grid", 0))
    region_dim = region_grid * region_grid
    expected_target_dim = len(SCALAR_TARGETS) + region_dim
    if int(arrays["targets"].shape[1]) != expected_target_dim:
        raise ValueError(
            f"Transition target dim is {arrays['targets'].shape[1]}, expected {expected_target_dim} "
            f"from region_grid={region_grid}."
        )
    if len(meta.get("target_names", [])) != expected_target_dim:
        raise ValueError(f"target_names length must be {expected_target_dim}.")
    if list(meta.get("action_feature_names", [])) != ACTION_FEATURE_NAMES:
        raise ValueError("action_feature_names does not match the current transition action feature schema.")
    if int(arrays["action_features"].shape[1]) != len(ACTION_FEATURE_NAMES):
        raise ValueError(f"action_features dim must be {len(ACTION_FEATURE_NAMES)}.")
    if int(arrays["current_region_demand"].shape[1]) != region_dim:
        raise ValueError(
            f"current_region_demand dim is {arrays['current_region_demand'].shape[1]}, expected {region_dim}."
        )


def validate_resume_args(meta: dict, args: argparse.Namespace) -> None:
    expected = {
        "grid_size": int(args.grid_size),
        "obs_grid_size": int(args.obs_grid_size),
        "region_grid": int(args.region_grid),
        "hpwl_mode": str(args.hpwl_mode),
    }
    mismatches = {
        key: (meta.get(key), value)
        for key, value in expected.items()
        if meta.get(key) != value
    }
    if mismatches:
        details = ", ".join(f"{key}: existing={old!r} requested={new!r}" for key, (old, new) in mismatches.items())
        raise ValueError(f"Refusing to resume transition dataset with incompatible settings: {details}.")


def save_transition_dataset(dataset_dir: Path, arrays: dict[str, np.ndarray], meta: dict, rows: list[dict]) -> None:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz_path(dataset_dir), **arrays)
    with metadata_path(dataset_dir).open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    if rows:
        with index_path(dataset_dir).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def read_index_rows(dataset_dir: Path) -> list[dict]:
    path = index_path(dataset_dir)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_dataset(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    dataset_dir = Path(args.dataset_dir)
    existing, existing_meta = load_existing(dataset_dir)
    rows = read_index_rows(dataset_dir)
    if existing is not None and not args.overwrite:
        validate_transition_schema(existing, existing_meta or {})
        validate_resume_args(existing_meta or {}, args)
        count = int(existing["targets"].shape[0])
        if count >= args.num_transitions:
            print(f"Existing transition dataset already has {count} samples: {dataset_dir}")
            return
        print(f"Resuming transition dataset from {count} to {args.num_transitions} samples.")
    elif existing is not None and args.overwrite:
        existing = None
        existing_meta = None
        rows = []

    map_keys = ["density_map", "canvas_mask", "boundary_dist", "connect_heat"]
    next_map_keys = [f"next_{key}" for key in map_keys]
    buffers: dict[str, list[np.ndarray]] = {key: [] for key in map_keys}
    buffers.update(
        {
            **{key: [] for key in next_map_keys},
            "component_features": [],
            "node_positions": [],
            "next_node_positions": [],
            "action_features": [],
            "current_region_demand": [],
            "targets": [],
            "episode": [],
            "step": [],
            "action": [],
        }
    )
    if existing is not None:
        for key, value in existing.items():
            buffers[key] = [item for item in value]

    env = FPCPlacementEnv(grid_size=args.grid_size, hpwl_mode=args.hpwl_mode)
    rng = np.random.default_rng(args.seed + 17)
    sample_count = len(buffers["targets"])
    if existing is not None and "episode" in existing and np.asarray(existing["episode"]).size:
        episode = int(np.asarray(existing["episode"]).reshape(-1).max()) + 1
    else:
        episode = int(max([int(row.get("episode", -1)) for row in rows], default=-1)) + 1

    max_episodes = max(args.max_episodes, 1)
    attempted_episodes = 0
    while sample_count < args.num_transitions and attempted_episodes < max_episodes:
        episode_start_count = sample_count
        obs, _ = env.reset(seed=args.seed + episode)
        prev_hpwl = float(env._compute_hpwl())
        prev_proxy = partial_route_proxy(obs, args.region_grid)
        done = False
        step = 0
        while not done and sample_count < args.num_transitions:
            mask = env.action_masks()
            valid_actions = np.flatnonzero(mask)
            if valid_actions.size == 0:
                break
            action = int(rng.choice(valid_actions))
            obs_small = downsample_obs(obs, args.obs_grid_size)
            act_feat = action_features(action, args.grid_size, obs["component_features"])

            next_obs, _reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            if info.get("illegal"):
                raise RuntimeError("Transition builder selected an illegal action despite action_masks.")

            next_hpwl = float(env._compute_hpwl())
            next_proxy = partial_route_proxy(next_obs, args.region_grid)
            next_obs_small = downsample_obs(next_obs, args.obs_grid_size)
            current_region_demand = np.asarray(prev_proxy["region_demand"], dtype=np.float32).reshape(-1)
            region_demand = np.asarray(next_proxy["region_demand"], dtype=np.float32).reshape(-1)

            target = np.concatenate(
                [
                    np.asarray(
                        [
                            next_hpwl - prev_hpwl,
                            float(next_proxy["route_score"]) - float(prev_proxy["route_score"]),
                            float(next_proxy["bad_tail"]) - float(prev_proxy["bad_tail"]),
                        ],
                        dtype=np.float32,
                    ),
                    region_demand,
                ]
            )
            for key in map_keys:
                buffers[key].append(obs_small[key])
                buffers[f"next_{key}"].append(next_obs_small[key])
            buffers["component_features"].append(obs_small["component_features"])
            buffers["node_positions"].append(obs_small["node_positions"])
            buffers["next_node_positions"].append(next_obs_small["node_positions"])
            buffers["action_features"].append(act_feat)
            buffers["current_region_demand"].append(current_region_demand)
            buffers["targets"].append(target)
            buffers["episode"].append(np.asarray(episode, dtype=np.int32))
            buffers["step"].append(np.asarray(step, dtype=np.int16))
            buffers["action"].append(np.asarray(action, dtype=np.int32))
            rows.append(
                {
                    "sample_id": sample_count,
                    "episode": episode,
                    "step": step,
                    "action": action,
                    "prev_hpwl": prev_hpwl,
                    "next_hpwl": next_hpwl,
                    "delta_hpwl": float(target[0]),
                    "prev_route_score": float(prev_proxy["route_score"]),
                    "next_route_score": float(next_proxy["route_score"]),
                    "delta_route_score": float(target[1]),
                    "prev_bad_tail": float(prev_proxy["bad_tail"]),
                    "next_bad_tail": float(next_proxy["bad_tail"]),
                    "delta_bad_tail": float(target[2]),
                }
            )
            sample_count += 1
            obs = next_obs
            prev_hpwl = next_hpwl
            prev_proxy = next_proxy
            step += 1
        if sample_count == episode_start_count:
            print(f"Episode {episode} produced no transitions; check grid size/action mask legality.")
        episode += 1
        attempted_episodes += 1

    if sample_count < args.num_transitions:
        raise RuntimeError(
            f"Only collected {sample_count}/{args.num_transitions} transitions after {attempted_episodes} episodes. "
            "Use a larger --grid-size or inspect the action mask."
        )

    arrays = {}
    for key, values in buffers.items():
        arrays[key] = np.stack(values).astype(
            np.float32 if key not in {"episode", "step", "action"} else values[0].dtype
        )
    target_names = SCALAR_TARGETS + [f"next_region_demand_{i:03d}" for i in range(args.region_grid * args.region_grid)]
    meta = {
        "schema_version": DATASET_SCHEMA_VERSION,
        "num_samples": int(arrays["targets"].shape[0]),
        "grid_size": int(args.grid_size),
        "obs_grid_size": int(args.obs_grid_size),
        "region_grid": int(args.region_grid),
        "hpwl_mode": str(args.hpwl_mode),
        "target_names": target_names,
        "action_feature_names": ACTION_FEATURE_NAMES,
        "route_label": "partial_route_proxy_from_density_capacity_demand_maps",
        "model_based_fields": [
            "next_density_map",
            "next_canvas_mask",
            "next_boundary_dist",
            "next_connect_heat",
            "next_node_positions",
            "current_region_demand",
        ],
        "existing_meta": existing_meta or {},
    }
    save_transition_dataset(dataset_dir, arrays, meta, rows)
    print(f"Saved {meta['num_samples']} transition samples -> {dataset_dir}")


class TransitionDataset(Dataset):
    def __init__(self, arrays: dict[str, np.ndarray], indices: np.ndarray):
        self.arrays = arrays
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        idx = int(self.indices[item])
        return {
            "density_map": torch.from_numpy(self.arrays["density_map"][idx]).float(),
            "canvas_mask": torch.from_numpy(self.arrays["canvas_mask"][idx]).float(),
            "boundary_dist": torch.from_numpy(self.arrays["boundary_dist"][idx]).float(),
            "connect_heat": torch.from_numpy(self.arrays["connect_heat"][idx]).float(),
            "node_positions": torch.from_numpy(self.arrays["node_positions"][idx]).float(),
            "next_density_map": torch.from_numpy(self.arrays["next_density_map"][idx]).float(),
            "next_canvas_mask": torch.from_numpy(self.arrays["next_canvas_mask"][idx]).float(),
            "next_boundary_dist": torch.from_numpy(self.arrays["next_boundary_dist"][idx]).float(),
            "next_connect_heat": torch.from_numpy(self.arrays["next_connect_heat"][idx]).float(),
            "next_node_positions": torch.from_numpy(self.arrays["next_node_positions"][idx]).float(),
            "action_features": torch.from_numpy(self.arrays["action_features"][idx]).float(),
            "current_region_demand": torch.from_numpy(self.arrays["current_region_demand"][idx]).float(),
            "targets": torch.from_numpy(self.arrays["targets"][idx]).float(),
        }


class TransitionAwareModel(nn.Module):
    def __init__(
        self,
        obs_grid_size: int,
        num_components: int,
        target_dim: int,
        data_dir: Path,
        hidden_dim: int,
        hetero_layers: int,
        init_encoder: str = "",
    ):
        super().__init__()
        observation_space = spaces.Dict(
            {
                "density_map": spaces.Box(0, 1, shape=(1, obs_grid_size, obs_grid_size), dtype=np.float32),
                "canvas_mask": spaces.Box(0, 1, shape=(1, obs_grid_size, obs_grid_size), dtype=np.float32),
                "boundary_dist": spaces.Box(0, 1, shape=(1, obs_grid_size, obs_grid_size), dtype=np.float32),
                "connect_heat": spaces.Box(0, 1, shape=(1, obs_grid_size, obs_grid_size), dtype=np.float32),
                "component_features": spaces.Box(0, 1, shape=(5,), dtype=np.float32),
                "node_positions": spaces.Box(0, 1, shape=(num_components, 2), dtype=np.float32),
            }
        )
        self.graph_builder = FPCFeatureExtractor(
            observation_space,
            features_dim=256,
            gat_weights_path=init_encoder,
            gat_variant="physical_hetero",
            gat_hidden_dim=hidden_dim,
            gat_hetero_layers=hetero_layers,
            enable_gat=True,
            data_dir=str(data_dir),
        )
        self.graph_builder.gat_frozen = False
        self.encoder = self.graph_builder.gat
        self.encoder.train()
        for param in self.encoder.parameters():
            param.requires_grad = True
        self.target_head = nn.Sequential(
            nn.Linear(self.encoder.embedding_dim + len(ACTION_FEATURE_NAMES), hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim * 2, target_dim),
        )
        self.dynamics = nn.Sequential(
            nn.Linear(self.encoder.embedding_dim + len(ACTION_FEATURE_NAMES), hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim * 2, self.encoder.embedding_dim),
        )
        region_dim = target_dim - len(SCALAR_TARGETS)
        self.region_decoder = nn.Sequential(
            nn.Linear(self.encoder.embedding_dim, hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim * 2, region_dim),
        )

    def encode_state(self, batch: dict[str, torch.Tensor], prefix: str = "") -> torch.Tensor:
        observations = {
            "density_map": batch[f"{prefix}density_map"],
            "canvas_mask": batch[f"{prefix}canvas_mask"],
            "boundary_dist": batch[f"{prefix}boundary_dist"],
            "connect_heat": batch[f"{prefix}connect_heat"],
        }
        positions_key = f"{prefix}node_positions" if prefix else "node_positions"
        return self.graph_builder._gat_forward_physical_hetero(observations, batch[positions_key])

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        embedding = self.encode_state(batch)
        action_embedding = torch.cat([embedding, batch["action_features"]], dim=1)
        pred_next_embedding = self.dynamics(action_embedding)
        with torch.no_grad():
            next_embedding = self.encode_state(batch, prefix="next_")
        return {
            "target_pred": self.target_head(action_embedding),
            "embedding": embedding,
            "next_embedding": next_embedding,
            "pred_next_embedding": pred_next_embedding,
            "current_region_pred": self.region_decoder(embedding),
            "next_region_pred": self.region_decoder(pred_next_embedding),
        }


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def split_indices(arrays: dict[str, np.ndarray], val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    n = int(arrays["targets"].shape[0])
    episodes = np.asarray(arrays["episode"]).reshape(-1)
    unique = np.unique(episodes)
    rng = np.random.default_rng(seed)
    if unique.shape[0] >= 2:
        rng.shuffle(unique)
        val_count = max(1, int(round(unique.shape[0] * val_fraction)))
        val_episodes = set(unique[:val_count].tolist())
        val_idx = np.asarray([i for i, ep in enumerate(episodes) if ep in val_episodes], dtype=np.int64)
        train_idx = np.asarray([i for i, ep in enumerate(episodes) if ep not in val_episodes], dtype=np.int64)
    else:
        order = np.arange(n, dtype=np.int64)
        rng.shuffle(order)
        val_count = max(1, int(round(n * val_fraction)))
        val_idx = order[:val_count]
        train_idx = order[val_count:]
    if train_idx.size == 0:
        train_idx = val_idx.copy()
    return train_idx, val_idx


def target_stats(targets: np.ndarray, train_idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    train_targets = torch.as_tensor(targets[train_idx], dtype=torch.float32)
    mean = train_targets.mean(dim=0)
    std = train_targets.std(dim=0, unbiased=False).clamp_min(1e-6)
    return mean, std


def spearman_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2 or float(np.ptp(y_true)) <= 1e-12 or float(np.ptp(y_pred)) <= 1e-12:
        return 0.0
    true_rank = np.argsort(np.argsort(y_true, kind="mergesort"), kind="mergesort").astype(np.float64)
    pred_rank = np.argsort(np.argsort(y_pred, kind="mergesort"), kind="mergesort").astype(np.float64)
    corr = np.corrcoef(true_rank, pred_rank)[0, 1]
    return 0.0 if np.isnan(corr) else float(corr)


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
) -> tuple[float, dict]:
    model.eval()
    mean = mean.to(device)
    std = std.to(device)
    pred_rows = []
    true_rows = []
    latent_losses = []
    decoder_losses = []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            output = model(batch)
            pred = output["target_pred"] * std + mean
            next_region_target = batch["targets"][:, len(SCALAR_TARGETS):]
            latent_losses.append(
                F.smooth_l1_loss(output["pred_next_embedding"], output["next_embedding"]).cpu().item()
            )
            decoder_losses.append(
                (
                    F.smooth_l1_loss(output["current_region_pred"], batch["current_region_demand"])
                    + F.smooth_l1_loss(output["next_region_pred"], next_region_target)
                ).cpu().item()
            )
            pred_rows.append(pred.cpu().numpy())
            true_rows.append(batch["targets"].cpu().numpy())
    y_pred = np.concatenate(pred_rows, axis=0) if pred_rows else np.zeros((0, mean.numel()), dtype=np.float32)
    y_true = np.concatenate(true_rows, axis=0) if true_rows else np.zeros_like(y_pred)
    if y_true.size == 0:
        return float("inf"), {}
    mae = np.mean(np.abs(y_pred - y_true), axis=0)
    rmse = np.sqrt(np.mean(np.square(y_pred - y_true), axis=0))
    scalar = {}
    for idx, name in enumerate(SCALAR_TARGETS):
        scalar[name] = {
            "mae": float(mae[idx]),
            "rmse": float(rmse[idx]),
            "spearman": spearman_corr(y_true[:, idx], y_pred[:, idx]),
        }
    region_mse = float(np.mean(np.square(y_pred[:, len(SCALAR_TARGETS):] - y_true[:, len(SCALAR_TARGETS):])))
    score = float(np.mean(rmse[: len(SCALAR_TARGETS)]) + 0.25 * math.sqrt(max(region_mse, 0.0)))
    return score, {
        "scalar": scalar,
        "region_demand_mse": region_mse,
        "latent_smooth_l1": float(np.mean(latent_losses)) if latent_losses else 0.0,
        "decoder_smooth_l1": float(np.mean(decoder_losses)) if decoder_losses else 0.0,
    }


def train_encoder(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    dataset_dir = Path(args.dataset_dir)
    arrays, meta = load_existing(dataset_dir)
    if arrays is None or meta is None:
        raise FileNotFoundError(f"Transition dataset not found: {dataset_dir}. Run the build subcommand first.")
    validate_transition_schema(arrays, meta)

    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if str(args.init_encoder or "").strip() and not Path(args.init_encoder).exists():
        raise FileNotFoundError(f"--init-encoder not found: {args.init_encoder}")
    train_idx, val_idx = split_indices(arrays, args.val_fraction, args.seed)
    mean, std = target_stats(arrays["targets"], train_idx)

    train_loader = DataLoader(
        TransitionDataset(arrays, train_idx),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        TransitionDataset(arrays, val_idx),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = TransitionAwareModel(
        obs_grid_size=int(meta["obs_grid_size"]),
        num_components=int(arrays["node_positions"].shape[1]),
        target_dim=int(arrays["targets"].shape[1]),
        data_dir=SCRIPT_DIR,
        hidden_dim=args.hidden_dim,
        hetero_layers=args.hetero_layers,
        init_encoder=args.init_encoder,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    mean_d = mean.to(device)
    std_d = std.to(device)
    best_score = float("inf")
    best_summary = {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for batch in train_loader:
            batch = move_batch(batch, device)
            target = (batch["targets"] - mean_d) / std_d
            output = model(batch)
            pred = output["target_pred"]
            scalar_loss = F.smooth_l1_loss(pred[:, : len(SCALAR_TARGETS)], target[:, : len(SCALAR_TARGETS)])
            region_loss = F.smooth_l1_loss(pred[:, len(SCALAR_TARGETS):], target[:, len(SCALAR_TARGETS):])
            next_region_target = batch["targets"][:, len(SCALAR_TARGETS):]
            decoder_loss = (
                F.smooth_l1_loss(output["current_region_pred"], batch["current_region_demand"])
                + F.smooth_l1_loss(output["next_region_pred"], next_region_target)
            )
            latent_loss = F.smooth_l1_loss(output["pred_next_embedding"], output["next_embedding"].detach())
            loss = (
                scalar_loss
                + float(args.region_loss_weight) * region_loss
                + float(args.decoder_loss_weight) * decoder_loss
                + float(args.latent_loss_weight) * latent_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            count = int(batch["targets"].shape[0])
            total_loss += float(loss.detach().cpu().item()) * count
            total_count += count
        val_score, val_summary = evaluate_model(model, val_loader, mean, std, device)
        train_loss = total_loss / max(total_count, 1)
        print(f"epoch={epoch:03d} train_loss={train_loss:.6f} val_score={val_score:.6f}")
        if val_score < best_score:
            best_score = val_score
            best_summary = val_summary
            torch.save(model.state_dict(), out_dir / "best_model.pt")
            torch.save(model.encoder.state_dict(), out_dir / "best_encoder.pt")
            torch.save(
                {
                    "schema_version": "transition_latent_dynamics_v1",
                    "model_state_dict": model.state_dict(),
                    "encoder_state_dict": model.encoder.state_dict(),
                    "target_names": meta["target_names"],
                    "action_feature_names": meta["action_feature_names"],
                    "target_mean": mean,
                    "target_std": std,
                    "obs_grid_size": int(meta["obs_grid_size"]),
                    "region_grid": int(meta["region_grid"]),
                    "hidden_dim": int(args.hidden_dim),
                    "hetero_layers": int(args.hetero_layers),
                },
                out_dir / "best_transition_model.pt",
            )

    torch.save({"mean": mean, "std": std, "target_names": meta["target_names"]}, out_dir / "target_normalization.pt")
    summary = {
        "schema_version": "transition_aware_encoder_decoder_v1",
        "dataset_dir": str(dataset_dir),
        "samples": int(arrays["targets"].shape[0]),
        "train_samples": int(train_idx.shape[0]),
        "val_samples": int(val_idx.shape[0]),
        "best_score": float(best_score),
        "best_summary": best_summary,
        "exported_encoder": str(out_dir / "best_encoder.pt"),
        "exported_transition_model": str(out_dir / "best_transition_model.pt"),
        "ppo_usage": "--gat-variant physical_hetero --gat-weights-path <out-dir>/best_encoder.pt --freeze-gat",
        "model_based_usage": "Use best_transition_model.pt for latent one-step rollout scoring before PPO integration.",
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved transition-aware encoder -> {out_dir / 'best_encoder.pt'}")


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build/train transition-aware physical hetero encoder.")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Generate transition samples from legal PPO environment actions.")
    b.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    b.add_argument("--num-transitions", type=int, default=2048)
    b.add_argument("--grid-size", type=int, default=200)
    b.add_argument("--obs-grid-size", type=int, default=40)
    b.add_argument("--region-grid", type=int, default=12)
    b.add_argument("--hpwl-mode", choices=["legacy", "pin"], default="pin")
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--overwrite", action="store_true")
    b.add_argument("--max-episodes", type=int, default=400, help="Fail-fast cap for transition collection.")

    t = sub.add_parser("train", help="Train transition-aware model and export encoder checkpoint.")
    t.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR))
    t.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    t.add_argument("--init-encoder", default="", help="Optional physical_hetero encoder checkpoint to initialize from.")
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--weight-decay", type=float, default=1e-4)
    t.add_argument("--hidden-dim", type=int, default=64)
    t.add_argument("--hetero-layers", type=int, default=2)
    t.add_argument("--region-loss-weight", type=float, default=0.25)
    t.add_argument("--decoder-loss-weight", type=float, default=0.25)
    t.add_argument("--latent-loss-weight", type=float, default=0.10)
    t.add_argument("--val-fraction", type=float, default=0.20)
    t.add_argument("--grad-clip", type=float, default=1.0)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--device", default="cuda")
    return p


def main() -> None:
    args = make_parser().parse_args()
    if args.cmd == "build":
        build_dataset(args)
    elif args.cmd == "train":
        train_encoder(args)


if __name__ == "__main__":
    main()
