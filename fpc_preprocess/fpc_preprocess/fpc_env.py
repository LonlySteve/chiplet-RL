"""
fpc_env.py - FlexChip FPC RL Placement Environment v2

v2 Changes:
- Dense reward: incremental HPWL + connectivity bonus per step
- Enhanced observation: boundary_dist + connect_heat channels
- Pre-computed neighbor index for fast connectivity lookup
- Optimized HPWL with caching

Architecture:
- 40x40 grid (downsampled from 200x200, each cell ~1.84mm)
- 112 components placed sequentially, large-first (fixed order)
- Dense HPWL reward at every step + final bonus
"""

import json
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pathlib import Path
from typing import Optional
from scipy.ndimage import distance_transform_edt

from stress_pipeline_common import detect_component_type
from design_rule_graph import component_footprint_table, load_design_rule_graph
from routability_metrics import (
    apply_reference_route_score,
    build_component_net_metadata,
    build_keepout_mask_for_grid,
    load_route_reference,
    score_layout_routability,
)


def _resize_binary_mask(mask: np.ndarray, out_size: int) -> np.ndarray:
    """Resize a binary square mask by majority blocks over the full source area."""
    if mask.shape == (out_size, out_size):
        return (mask > 0.5).astype(np.float32)
    src_h, src_w = mask.shape
    row_edges = np.linspace(0, src_h, out_size + 1)
    col_edges = np.linspace(0, src_w, out_size + 1)
    out = np.zeros((out_size, out_size), dtype=np.float32)
    for r in range(out_size):
        r0 = int(np.floor(row_edges[r]))
        r1 = int(np.ceil(row_edges[r + 1]))
        for c in range(out_size):
            c0 = int(np.floor(col_edges[c]))
            c1 = int(np.ceil(col_edges[c + 1]))
            block = mask[r0:r1, c0:c1]
            out[r, c] = 1.0 if block.size and block.mean() > 0.5 else 0.0
    return out


class FPCPlacementEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, data_dir: str = None, grid_size: int = 40,
                 render_mode: str = None, stress_probe_bundle: str = None,
                 stress_probe_loads: str = None, stress_probe_device: str = "cpu",
                 enable_route_probe: bool = False,
                 route_reference_csv: str = "",
                 route_reward_weight: float = 0.0,
                 route_reward_reference: float = 0.5,
                 route_reward_clip: float = 2.0,
                 route_reward_mode: str = "constraint",
                 route_constraint_threshold: float = 0.60,
                 route_tail_threshold: float = 0.70,
                 route_tail_weight: float = 1.0,
                 route_tail_lagrange_lr: float = 0.05,
                 route_tail_lagrange_max: float = 6.0,
                 route_tail_curriculum_start: float = None,
                 route_tail_curriculum_episodes: int = 2000,
                 route_tail_cvar_quantile: float = 0.80,
                 route_tail_history_size: int = 256,
                 route_overflow_p99_threshold: float = 0.0,
                 route_overflow_max_threshold: float = 0.0,
                 route_overflow_weight: float = 1.0,
                 risk_probe_model: str = "",
                 risk_probe_weight: float = 0.0,
                 risk_probe_threshold: float = 0.86,
                 risk_probe_clip: float = 3.0,
                 risk_probe_device: str = "cpu",
                 hpwl_reward_weight: float = 1.0,
                 hpwl_mode: str = "legacy",
                 stress_reward_weight: float = 0.0,
                 stress_reward_reference: float = 3.5,
                 stress_reward_clip: float = 1.0,
                 stress_balanced_std_lambda: float = -0.5,
                 stress_high_recall_std_lambda: float = 2.05,
                 stress_high_recall_threshold: float = None,
                 stress_high_recall_penalty_weight: float = 0.0,
                 stress_high_recall_reject: bool = False):
        super().__init__()
        self.grid_size = grid_size
        self.render_mode = render_mode
        self.stress_probe_bundle = stress_probe_bundle
        self.stress_probe_loads = stress_probe_loads
        self.stress_probe_device = stress_probe_device
        self.enable_route_probe = bool(enable_route_probe)
        self.route_reference_csv = str(route_reference_csv or "")
        self.route_reward_weight = float(route_reward_weight or 0.0)
        self.route_reward_reference = max(float(route_reward_reference or 0.5), 1e-6)
        self.route_reward_clip = max(float(route_reward_clip or 2.0), 0.0)
        self.route_reward_mode = str(route_reward_mode or "constraint").strip().lower()
        supported_route_modes = {
            "constraint",
            "constraint_gated",
            "weighted",
            "tail_hard",
            "tail_lagrangian",
            "tail_lagrangian_hard",
            "tail_curriculum",
            "tail_cvar",
        }
        if self.route_reward_mode not in supported_route_modes:
            raise ValueError(f"Unsupported route_reward_mode={route_reward_mode!r}; expected one of {sorted(supported_route_modes)}")
        self.route_constraint_threshold = float(route_constraint_threshold)
        self.route_tail_threshold = float(route_tail_threshold)
        self.route_tail_weight = float(route_tail_weight)
        self.route_tail_lagrange_lr = max(float(route_tail_lagrange_lr), 0.0)
        self.route_tail_lagrange_max = max(float(route_tail_lagrange_max), 0.0)
        self.route_tail_curriculum_start = (
            min(0.98, self.route_tail_threshold + 0.06)
            if route_tail_curriculum_start in ("", None)
            else float(route_tail_curriculum_start)
        )
        self.route_tail_curriculum_episodes = max(int(route_tail_curriculum_episodes), 1)
        self.route_tail_cvar_quantile = float(np.clip(route_tail_cvar_quantile, 0.0, 1.0))
        self.route_tail_history_size = max(int(route_tail_history_size), 1)
        self.route_overflow_p99_threshold = max(float(route_overflow_p99_threshold or 0.0), 0.0)
        self.route_overflow_max_threshold = max(float(route_overflow_max_threshold or 0.0), 0.0)
        self.route_overflow_weight = max(float(route_overflow_weight or 0.0), 0.0)
        self.risk_probe_model = str(risk_probe_model or "")
        self.risk_probe_weight = float(risk_probe_weight or 0.0)
        self.risk_probe_threshold = float(risk_probe_threshold)
        self.risk_probe_clip = max(float(risk_probe_clip or 0.0), 0.0)
        self.risk_probe_device = str(risk_probe_device or "cpu")
        self.hpwl_reward_weight = float(hpwl_reward_weight if hpwl_reward_weight is not None else 1.0)
        self.hpwl_mode = str(hpwl_mode or "legacy").strip().lower()
        if self.hpwl_mode not in {"legacy", "pin"}:
            raise ValueError(f"Unsupported hpwl_mode={hpwl_mode!r}; expected 'legacy' or 'pin'")
        self.stress_reward_weight = float(stress_reward_weight or 0.0)
        self.stress_reward_reference = max(float(stress_reward_reference or 3.5), 1e-6)
        self.stress_reward_clip = max(float(stress_reward_clip or 1.0), 0.0)
        self.stress_balanced_std_lambda = float(stress_balanced_std_lambda)
        self.stress_high_recall_std_lambda = float(stress_high_recall_std_lambda)
        self.stress_high_recall_threshold = (
            None if stress_high_recall_threshold in ("", None) else float(stress_high_recall_threshold)
        )
        self.stress_high_recall_penalty_weight = float(stress_high_recall_penalty_weight or 0.0)
        self.stress_high_recall_reject = bool(stress_high_recall_reject)

        if data_dir is None:
            data_dir = str(Path(__file__).parent)
        self.data_dir = Path(data_dir)
        self._design_graph = load_design_rule_graph(self.data_dir)

        # --- Load data ---
        self._load_components()
        self._load_netlist()
        self._load_canvas()

        # --- Sort by area descending (large first, fixed order) ---
        self._sort_by_area()
        self._precompute_grid_dims()
        self._max_dim = float(max(self._dims_sorted[:, 0].max(),
                                  self._dims_sorted[:, 1].max()))
        self._route_reference = self._load_route_reference()

        # --- Pre-compute boundary distance map ---
        self._boundary_dist = self._compute_boundary_dist()

        # --- Pre-compute neighbor lookup (sorted index space) ---
        self._build_neighbor_index()

        N = self.num_components
        G = self.grid_size

        self.action_space = spaces.Discrete(G * G)
        self.observation_space = spaces.Dict({
            "density_map": spaces.Box(0, 1, shape=(1, G, G), dtype=np.float32),
            "canvas_mask": spaces.Box(0, 1, shape=(1, G, G), dtype=np.float32),
            "boundary_dist": spaces.Box(0, 1, shape=(1, G, G), dtype=np.float32),
            "connect_heat": spaces.Box(0, 1, shape=(1, G, G), dtype=np.float32),
            "component_features": spaces.Box(0, 1, shape=(5,), dtype=np.float32),
            "node_positions": spaces.Box(0, 1, shape=(N, 2), dtype=np.float32),
        })

        # State
        self._density_map = None
        self._current_step = 0
        self._placements = {}
        self._node_positions = None
        self._action_mask_cache = None
        self._prev_hpwl = 0.0
        self._stress_probe = self._init_stress_probe()
        self._risk_probe = self._init_risk_probe()
        self._route_episode_count = 0
        self._route_tail_history = []
        self._route_tail_lagrange_multiplier = max(float(self.route_tail_weight), 0.0)

    def _init_stress_probe(self):
        """Create the optional stress surrogate probe used for logging only."""
        if not self.stress_probe_bundle:
            return None
        from rl_stress_probe import RLStressProbe

        return RLStressProbe(
            bundle_dir=self.stress_probe_bundle,
            load_cases_path=self.stress_probe_loads or None,
            device=self.stress_probe_device,
            balanced_std_lambda=self.stress_balanced_std_lambda,
            high_recall_std_lambda=self.stress_high_recall_std_lambda,
            high_recall_threshold=self.stress_high_recall_threshold,
        )

    def _init_risk_probe(self):
        """Create the optional frozen bad-tail GNN used as a terminal risk critic."""
        if not self.risk_probe_model:
            return None
        model_path = Path(self.risk_probe_model)
        if not model_path.exists():
            raise FileNotFoundError(f"risk_probe_model not found: {model_path}")

        import torch
        from train_routability_surrogate import RouteGNNRegressor

        device = torch.device(self.risk_probe_device if self.risk_probe_device else "cpu")
        if device.type == "cuda" and not torch.cuda.is_available():
            device = torch.device("cpu")
        try:
            state = torch.load(model_path, map_location=device, weights_only=True)
        except TypeError:
            state = torch.load(model_path, map_location=device)

        norm_path = model_path.parent / "target_normalization.pt"
        if norm_path.exists() and isinstance(state, dict) and any(str(key).startswith("encoder.") for key in state):
            from train_placement_quality_multitask_gnn import MultiTaskPlacementGNN

            try:
                norm = torch.load(norm_path, map_location="cpu", weights_only=True)
            except TypeError:
                norm = torch.load(norm_path, map_location="cpu")
            target_names = list(norm.get("target_names", []))
            if "bad_tail_score" in target_names:
                target_index = target_names.index("bad_tail_score")
            elif "bad_tail_score_percentile" in target_names:
                target_index = target_names.index("bad_tail_score_percentile")
            else:
                raise ValueError(f"risk_probe_model has no bad_tail target: {target_names}")
            summary_path = model_path.parent / "summary.json"
            hidden_dim = 64
            if summary_path.exists():
                try:
                    hidden_dim = int(json.loads(summary_path.read_text(encoding="utf-8")).get("hidden_dim", hidden_dim))
                except Exception:
                    hidden_dim = hidden_dim
            gat3_bias = state.get("encoder.gat3.bias")
            if gat3_bias is not None and hasattr(gat3_bias, "shape") and len(gat3_bias.shape) == 1:
                hidden_dim = int(gat3_bias.shape[0])
            model = MultiTaskPlacementGNN(
                input_dim=14,
                hidden_dim=hidden_dim,
                heads=4,
                dropout=0.15,
                target_count=len(target_names),
            )
            model.load_state_dict(state, strict=True)
            mean = np.asarray(norm.get("mean", []), dtype=np.float32)
            std = np.asarray(norm.get("std", []), dtype=np.float32)
            probe_kind = "multitask"
            target_mean = float(mean[target_index]) if target_index < len(mean) else 0.0
            target_std = float(std[target_index]) if target_index < len(std) else 1.0
        else:
            model = RouteGNNRegressor(input_dim=14, hidden_dim=64, heads=4, dropout=0.15)
            model.load_state_dict(state, strict=True)
            probe_kind = "single"
            target_index = 0
            target_mean = 0.0
            target_std = 1.0
        model.to(device)
        model.eval()
        for param in model.parameters():
            param.requires_grad = False

        edge_index = build_component_net_metadata()["edge_index"]
        edge_tensor = torch.as_tensor(edge_index, dtype=torch.long, device=device)
        return {
            "model": model,
            "edge_index": edge_tensor,
            "device": device,
            "path": str(model_path),
            "kind": probe_kind,
            "target_index": int(target_index),
            "target_mean": float(target_mean),
            "target_std": float(target_std),
        }

    # ------------------------------------------------------------------ #
    #  Data Loading
    # ------------------------------------------------------------------ #
    def _load_components(self):
        with open(self.data_dir / "components_features.json", encoding="utf-8") as f:
            self._comp_data = json.load(f)
        self._comp_names = list(self._comp_data.keys())
        self.num_components = len(self._comp_names)

        self._raw_dims = np.array([
            [self._comp_data[n]["length_mm"], self._comp_data[n]["width_mm"],
             self._comp_data[n]["height_mm"]]
            for n in self._comp_names
        ], dtype=np.float32)
        self._footprint_table = component_footprint_table(self._design_graph, include_clearance=True)
        for idx, name in enumerate(self._comp_names):
            footprint = self._footprint_table.get(name, {})
            h_mm = float(footprint.get("footprint_h_mm", 0.0) or 0.0)
            w_mm = float(footprint.get("footprint_w_mm", 0.0) or 0.0)
            if h_mm > 0.0 and w_mm > 0.0:
                self._raw_dims[idx, 0] = h_mm
                self._raw_dims[idx, 1] = w_mm

        self._is_ic = np.array([
            1.0 if n.startswith("U") else 0.0
            for n in self._comp_names], dtype=np.float32)
        self._is_passive = np.array([
            1.0 if n[0] in ("R", "C", "L") else 0.0
            for n in self._comp_names], dtype=np.float32)
        self._component_types = {
            name: detect_component_type(
                name,
                footprint=str(self._comp_data.get(name, {}).get("footprint", "") or ""),
                value=str(self._comp_data.get(name, {}).get("value", "") or ""),
            )
            for name in self._comp_names
        }

    def _load_netlist(self):
        with open(self.data_dir / "netlist_graph.json", encoding="utf-8") as f:
            data = json.load(f)
        self._nets = data["nets"]
        self._comp_to_idx = {n: i for i, n in enumerate(self._comp_names)}
        self._degree_counts = {name: 0 for name in self._comp_names}

        # Build edge_index for GAT
        src, dst = [], []
        for pins in self._nets.values():
            idxs = list({self._comp_to_idx[p["component"]]
                         for p in pins if p["component"] in self._comp_to_idx})
            for idx in idxs:
                self._degree_counts[self._comp_names[idx]] += 1
            for i in range(len(idxs)):
                for j in range(i + 1, len(idxs)):
                    src += [idxs[i], idxs[j]]
                    dst += [idxs[j], idxs[i]]
        self.edge_index = np.array([src, dst], dtype=np.int64)
        self._max_degree = max(self._degree_counts.values()) if self._degree_counts else 1
        self._max_degree = max(int(self._max_degree), 1)

    def _load_canvas(self):
        mask_200 = np.load(self.data_dir / "canvas_mask.npy")
        with open(self.data_dir / "canvas_mask.json", encoding="utf-8") as f:
            meta = json.load(f)
        self._scale = meta["scale"]
        source_grid = int(meta["grid_size"][0])
        cell_pixels = float(source_grid) / float(self.grid_size)
        self._mm_per_cell = cell_pixels / self._scale

        # Downsample: majority vote over the full source mask, including non-divisor grids.
        G = self.grid_size
        self._keepout_mask = (build_keepout_mask_for_grid(G) > 0.5).astype(np.float32)
        self._valid_mask = _resize_binary_mask(mask_200, G)
        self._valid_mask = np.where(self._keepout_mask > 0.5, 0.0, self._valid_mask).astype(np.float32)
        self._valid_integral = np.pad(self._valid_mask, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        rows, cols = np.indices((G, G), dtype=np.float32)
        self._grid_rows = rows
        self._grid_cols = cols

    def _sort_by_area(self):
        areas = self._raw_dims[:, 0] * self._raw_dims[:, 1]
        order = np.argsort(-areas)
        self._order = order
        self._names_sorted = [self._comp_names[i] for i in order]
        self._sorted_idx_by_name = {name: idx for idx, name in enumerate(self._names_sorted)}
        self._dims_sorted = self._raw_dims[order]
        self._is_ic_sorted = self._is_ic[order]
        self._is_passive_sorted = self._is_passive[order]

    def _precompute_grid_dims(self):
        self._gh = []
        self._gw = []
        for i in range(self.num_components):
            h = max(1, int(np.ceil(self._dims_sorted[i, 0] / self._mm_per_cell)))
            w = max(1, int(np.ceil(self._dims_sorted[i, 1] / self._mm_per_cell)))
            h = min(h, self.grid_size)
            w = min(w, self.grid_size)
            self._gh.append(h)
            self._gw.append(w)

    def _compute_boundary_dist(self):
        """Pre-compute normalized distance-to-boundary map."""
        G = self.grid_size
        # distance_transform_edt: distance from 0-cells to nearest 1-cell boundary
        # We want distance from each valid cell to nearest invalid cell
        dist = distance_transform_edt(self._valid_mask).astype(np.float32)
        max_dist = dist.max()
        if max_dist > 0:
            dist /= max_dist  # normalize to [0, 1]
        return dist

    def _build_neighbor_index(self):
        """Build sorted-index-space neighbor lookup for connectivity reward."""
        # Map: sorted_index → list of sorted_indices that share a net
        # Also map original comp_name → sorted_index
        self._name_to_sorted_idx = {n: i for i, n in enumerate(self._names_sorted)}

        self._sorted_neighbors = [set() for _ in range(self.num_components)]
        for pins in self._nets.values():
            comp_names_in_net = list({p["component"] for p in pins
                                     if p["component"] in self._name_to_sorted_idx})
            sorted_idxs = [self._name_to_sorted_idx[n] for n in comp_names_in_net]
            for i in range(len(sorted_idxs)):
                for j in range(i + 1, len(sorted_idxs)):
                    self._sorted_neighbors[sorted_idxs[i]].add(sorted_idxs[j])
                    self._sorted_neighbors[sorted_idxs[j]].add(sorted_idxs[i])

        # Convert to lists for faster iteration
        self._sorted_neighbors = [list(s) for s in self._sorted_neighbors]

    def _default_route_reference_path(self) -> Path:
        return self.data_dir / "stress_pipeline_v3_reliability" / "routability_dataset_v4_physical_footprint" / "sample_index.csv"

    def _load_route_reference(self):
        path = Path(self.route_reference_csv) if self.route_reference_csv else self._default_route_reference_path()
        if not path.exists():
            if self.route_reference_csv and self._route_reward_required():
                raise FileNotFoundError(f"route_reference_csv not found while route reward is enabled: {path}")
            return None
        values = load_route_reference(path)
        if not values:
            if self.route_reference_csv and self._route_reward_required():
                raise ValueError(f"route_reference_csv has no usable route metric fields while route reward is enabled: {path}")
            return None
        return {
            "path": str(path),
            "values": values,
        }

    def _route_probe_active(self) -> bool:
        return self.enable_route_probe or self.route_reward_weight > 0.0 or self._risk_probe is not None

    def _route_reward_required(self) -> bool:
        return self.route_reward_weight > 0.0 or (getattr(self, "_risk_probe", None) is not None and self.risk_probe_weight > 0.0)

    # ------------------------------------------------------------------ #
    #  Gym API
    # ------------------------------------------------------------------ #
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        G = self.grid_size
        self._density_map = np.zeros((G, G), dtype=np.float32)
        self._current_step = 0
        self._placements = {}
        self._node_positions = np.zeros((self.num_components, 2), dtype=np.float32)
        self._prev_hpwl = 0.0
        self._action_mask_cache = self._compute_action_mask()
        return self._get_obs(), {}

    def step(self, action):
        action = int(action)
        G = self.grid_size
        r, c = action // G, action % G

        name = self._names_sorted[self._current_step]
        ch, cw = self._gh[self._current_step], self._gw[self._current_step]

        # Validate
        if (r + ch > G or c + cw > G
                or not self._valid_mask[r:r+ch, c:c+cw].all()
                or self._density_map[r:r+ch, c:c+cw].any()):
            return self._get_obs(), -1.0, True, False, {"illegal": True}

        # Place
        self._density_map[r:r+ch, c:c+cw] = 1.0
        self._placements[name] = (r, c)

        orig_idx = self._order[self._current_step]
        self._node_positions[orig_idx] = [
            (c + cw / 2) / G,
            (r + ch / 2) / G,
        ]

        # --- Dense Reward ---
        # 1. Incremental HPWL reward
        current_hpwl = self._compute_hpwl()
        delta_hpwl = current_hpwl - self._prev_hpwl
        self._prev_hpwl = current_hpwl
        reward_hpwl_raw = -delta_hpwl / 200.0  # normalize ~[-0.5, 0.5]
        reward_hpwl = self.hpwl_reward_weight * reward_hpwl_raw

        # 2. Connectivity bonus
        reward_conn = self._connectivity_reward(self._current_step, r, c, ch, cw)

        reward = reward_hpwl + reward_conn

        self._current_step += 1

        if self._current_step >= self.num_components:
            # Final bonus based on total HPWL
            final_hpwl = current_hpwl
            reward_final_raw = -final_hpwl / 3000.0
            reward_final = self.hpwl_reward_weight * reward_final_raw
            reward += reward_final
            self._action_mask_cache = np.zeros(G * G, dtype=np.int8)
            info = {
                "hpwl": final_hpwl,
                "placement_quality": 1.0 / (1.0 + final_hpwl / 3000.0),
                "hpwl_reward_proxy": reward_final_raw,
                "hpwl_reward_weight": self.hpwl_reward_weight,
                "hpwl_mode": self.hpwl_mode,
                "hpwl_reward_adjustment": reward_final,
            }
            stress_info = self._compute_stress_probe_info(final_hpwl)
            reward += self._compute_stress_reward_adjustment(stress_info)
            info.update(stress_info)
            route_info = self._compute_route_probe_info(final_hpwl)
            reward += self._compute_route_reward_adjustment(route_info)
            reward += float(route_info.get("risk_probe_reward_adjustment", 0.0))
            info.update(route_info)
            return self._get_obs(), reward, True, False, info

        self._action_mask_cache = self._compute_action_mask()
        if not self._action_mask_cache.any():
            return self._get_obs(), -1.0, True, False, {"stuck": True,
                                                         "placed": self._current_step}
        return self._get_obs(), reward, False, False, {}

    def _compute_stress_probe_info(self, final_hpwl: float) -> dict:
        """Compute optional stress metrics at episode end without changing reward."""
        if self._stress_probe is None:
            return {}
        try:
            info = self._stress_probe.score_env_layout(self, final_hpwl=final_hpwl)
            info["stress_probe_enabled"] = True
            info["hpwl_reward_weight"] = self.hpwl_reward_weight
            info["stress_reward_weight"] = self.stress_reward_weight
            info["stress_reward_reference"] = self.stress_reward_reference
            info["stress_reward_clip"] = self.stress_reward_clip
            info["stress_high_recall_penalty_weight"] = self.stress_high_recall_penalty_weight
            info["stress_high_recall_reject"] = self.stress_high_recall_reject
            return info
        except Exception as exc:
            return {
                "stress_probe_enabled": True,
                "stress_probe_error": str(exc),
                "hpwl_reward_weight": self.hpwl_reward_weight,
                "stress_reward_weight": self.stress_reward_weight,
                "stress_reward_reference": self.stress_reward_reference,
                "stress_reward_clip": self.stress_reward_clip,
                "stress_high_recall_penalty_weight": self.stress_high_recall_penalty_weight,
                "stress_high_recall_reject": self.stress_high_recall_reject,
            }

    def _compute_stress_reward_adjustment(self, stress_info: dict) -> float:
        """Return optional terminal stress penalty; disabled by default."""
        total_adjustment = 0.0
        if "stress_score_v2" not in stress_info:
            stress_info["stress_reward_adjustment"] = 0.0
            return 0.0

        if self.stress_reward_weight > 0.0:
            normalized = float(stress_info["stress_score_v2"]) / self.stress_reward_reference
            if self.stress_reward_clip > 0:
                normalized = float(np.clip(normalized, 0.0, self.stress_reward_clip))
            total_adjustment += -self.stress_reward_weight * normalized

        high_recall_adjustment = 0.0
        high_recall_score = stress_info.get("stress_high_recall_score_v3hb")
        threshold = self.stress_high_recall_threshold
        is_filtered = False
        if high_recall_score not in ("", None) and threshold is not None:
            is_filtered = float(high_recall_score) >= threshold
        if is_filtered and self.stress_high_recall_penalty_weight > 0.0:
            over_threshold = max(0.0, float(high_recall_score) - float(threshold))
            scale = 1.0 + over_threshold / max(float(threshold), 1e-6)
            high_recall_adjustment = -self.stress_high_recall_penalty_weight * scale
            total_adjustment += high_recall_adjustment

        stress_info["stress_high_recall_reward_adjustment"] = float(high_recall_adjustment)
        stress_info["stress_high_recall_rejected"] = bool(is_filtered and self.stress_high_recall_reject)
        stress_info["stress_reward_adjustment"] = float(total_adjustment)
        return float(total_adjustment)

    def _build_terminal_layout_record(self, final_hpwl: float) -> dict:
        components = []
        for sorted_idx, name in enumerate(self._names_sorted):
            if name not in self._placements:
                continue
            row, col = self._placements[name]
            gh, gw = self._gh[sorted_idx], self._gw[sorted_idx]
            x_mm = col * self._mm_per_cell
            y_mm = row * self._mm_per_cell
            comp = dict(self._comp_data.get(name, {}) or {})
            footprint = self._footprint_table.get(name, {})
            comp.update(
                {
                    "refdes": name,
                    "row": int(row),
                    "col": int(col),
                    "grid_h": int(gh),
                    "grid_w": int(gw),
                    "x_mm": float(x_mm),
                    "y_mm": float(y_mm),
                    "center_x_mm": float((col + gw / 2.0) * self._mm_per_cell),
                    "center_y_mm": float((row + gh / 2.0) * self._mm_per_cell),
                    "w_mm": float(gw * self._mm_per_cell),
                    "h_mm": float(gh * self._mm_per_cell),
                    "footprint_source": footprint.get("footprint_source", ""),
                    "physical_w_mm": float(footprint.get("physical_w_mm", 0.0)),
                    "physical_h_mm": float(footprint.get("physical_h_mm", 0.0)),
                    "clearance_mm": float(footprint.get("clearance_mm", 0.0)),
                    "placement_footprint_w_mm": float(footprint.get("footprint_w_mm", gw * self._mm_per_cell)),
                    "placement_footprint_h_mm": float(footprint.get("footprint_h_mm", gh * self._mm_per_cell)),
                    "rot_deg": 0.0,
                }
            )
            components.append(comp)
        return {
            "layout_id": "env_terminal",
            "grid_size": [self.grid_size, self.grid_size],
            "mm_per_cell": float(self._mm_per_cell),
            "hpwl_mm": float(final_hpwl),
            "components": components,
        }

    def _compute_route_probe_info(self, final_hpwl: float) -> dict:
        """Compute direct route_score_v3 proxy metrics at episode end."""
        if not self._route_probe_active():
            return {}
        try:
            result = score_layout_routability(self._build_terminal_layout_record(final_hpwl))
            score_row = dict(result)
            apply_reference_route_score(score_row, self._route_reference["values"] if self._route_reference else {})
            info = {
                "route_probe_enabled": True,
                "route_reference_csv": self._route_reference["path"] if self._route_reference else "",
                "route_score": float(score_row["route_score"]),
                "route_score_version": score_row.get("route_score_version", "v3"),
                "route_congestion_overflow": float(result.get("congestion_overflow", 0.0)),
                "route_capacity_deficit": float(result.get("capacity_deficit", 0.0)),
                "route_capacity_mean": float(result.get("capacity_mean", 0.0)),
                "route_capacity_p05": float(result.get("capacity_p05", 0.0)),
                "route_capacity_low_fraction": float(result.get("capacity_low_fraction", 0.0)),
                "route_bad_tail_score": float(result.get("bad_tail_score", 0.0)),
                "route_overflow_sum": float(result.get("overflow_sum", 0.0)),
                "route_overflow_p95": float(result.get("overflow_p95", 0.0)),
                "route_overflow_p99": float(result.get("overflow_p99", 0.0)),
                "route_overflow_max": float(result.get("overflow_max", 0.0)),
                "route_escape_penalty": float(result.get("escape_penalty", 0.0)),
                "route_escape_score": float(result.get("escape_score", 0.0)),
                "route_legal_flag": int(result.get("legal_flag", 0)),
                "route_overlap_cells": int(result.get("overlap_cells", 0)),
                "route_oob_count": int(result.get("oob_count", 0)),
                "route_invalid_mask_count": int(result.get("invalid_mask_count", 0)),
                "route_congestion_overflow_percentile": float(score_row.get("congestion_overflow_percentile", 0.0)),
                "route_capacity_deficit_percentile": float(score_row.get("capacity_deficit_percentile", 0.0)),
                "route_bad_tail_score_percentile": float(score_row.get("bad_tail_score_percentile", 0.0)),
                "route_overflow_sum_percentile": float(score_row.get("overflow_sum_percentile", 0.0)),
                "route_overflow_p95_percentile": float(score_row.get("overflow_p95_percentile", 0.0)),
                "route_overflow_p99_percentile": float(score_row.get("overflow_p99_percentile", 0.0)),
                "route_overflow_max_percentile": float(score_row.get("overflow_max_percentile", 0.0)),
                "route_escape_penalty_percentile": float(score_row.get("escape_penalty_percentile", 0.0)),
                "route_utilization": float(result.get("utilization", 0.0)),
                "route_routed_net_count": int(result.get("routed_net_count", 0)),
                "route_net_bbox_area_mean": float(result.get("net_bbox_area_mean", 0.0)),
                "route_net_bbox_hpwl_mean": float(result.get("net_bbox_hpwl_mean", 0.0)),
                "route_routing_layer_count": int(result.get("routing_layer_count", 0)),
                "route_track_pitch_mil": float(result.get("track_pitch_mil", 0.0)),
                "route_layout_hpwl_mm": float(final_hpwl),
                "route_reward_mode": self.route_reward_mode,
                "route_reward_weight": self.route_reward_weight,
                "route_reward_reference": self.route_reward_reference,
                "route_reward_clip": self.route_reward_clip,
                "route_constraint_threshold": self.route_constraint_threshold,
                "route_tail_threshold": self.route_tail_threshold,
                "route_tail_weight": self.route_tail_weight,
                "route_tail_lagrange_lr": self.route_tail_lagrange_lr,
                "route_tail_lagrange_max": self.route_tail_lagrange_max,
                "route_tail_curriculum_start": self.route_tail_curriculum_start,
                "route_tail_curriculum_episodes": self.route_tail_curriculum_episodes,
                "route_tail_cvar_quantile": self.route_tail_cvar_quantile,
                "route_tail_history_size": self.route_tail_history_size,
                "route_overflow_p99_threshold": self.route_overflow_p99_threshold,
                "route_overflow_max_threshold": self.route_overflow_max_threshold,
                "route_overflow_weight": self.route_overflow_weight,
            }
            info.update(self._compute_risk_probe_info(result))
            return info
        except Exception as exc:
            if self._route_reward_required():
                raise RuntimeError(
                    "route probe failed while route/risk reward is enabled; aborting to avoid a silent zero route reward"
                ) from exc
            return {
                "route_probe_enabled": True,
                "route_probe_error": str(exc),
                "route_reference_csv": self._route_reference["path"] if self._route_reference else "",
                "route_reward_mode": self.route_reward_mode,
                "route_reward_weight": self.route_reward_weight,
                "route_reward_reference": self.route_reward_reference,
                "route_reward_clip": self.route_reward_clip,
                "route_constraint_threshold": self.route_constraint_threshold,
                "route_tail_threshold": self.route_tail_threshold,
                "route_tail_weight": self.route_tail_weight,
                "route_tail_lagrange_lr": self.route_tail_lagrange_lr,
                "route_tail_lagrange_max": self.route_tail_lagrange_max,
                "route_tail_curriculum_start": self.route_tail_curriculum_start,
                "route_tail_curriculum_episodes": self.route_tail_curriculum_episodes,
                "route_tail_cvar_quantile": self.route_tail_cvar_quantile,
                "route_tail_history_size": self.route_tail_history_size,
                "route_overflow_p99_threshold": self.route_overflow_p99_threshold,
                "route_overflow_max_threshold": self.route_overflow_max_threshold,
                "route_overflow_weight": self.route_overflow_weight,
            }

    def _compute_risk_probe_info(self, route_result: dict) -> dict:
        if self._risk_probe is None:
            return {
                "risk_probe_enabled": False,
                "risk_probe_reward_adjustment": 0.0,
            }
        info = {
            "risk_probe_enabled": True,
            "risk_probe_model": self._risk_probe["path"],
            "risk_probe_weight": self.risk_probe_weight,
            "risk_probe_threshold": self.risk_probe_threshold,
            "risk_probe_clip": self.risk_probe_clip,
            "risk_probe_reward_adjustment": 0.0,
        }
        try:
            import torch
            from torch_geometric.data import Data

            node_features = route_result.get("node_features")
            if node_features is None:
                raise ValueError("route_result missing node_features")
            device = self._risk_probe["device"]
            x = torch.as_tensor(np.asarray(node_features, dtype=np.float32), device=device)
            data = Data(x=x, edge_index=self._risk_probe["edge_index"])
            data.batch = torch.zeros(x.shape[0], dtype=torch.long, device=device)
            with torch.no_grad():
                raw = self._risk_probe["model"](data).view(-1)
                if self._risk_probe.get("kind") == "multitask":
                    idx = int(self._risk_probe.get("target_index", 0))
                    pred_norm = float(raw[idx].item())
                    pred = pred_norm * float(self._risk_probe.get("target_std", 1.0)) + float(
                        self._risk_probe.get("target_mean", 0.0)
                    )
                else:
                    pred = float(raw[0].item())
            bounded = float(np.clip(pred, 0.0, 1.0))
            violation = self._scaled_violation(bounded, self.risk_probe_threshold)
            normalized = violation
            if self.risk_probe_clip > 0:
                normalized = float(np.clip(normalized, 0.0, self.risk_probe_clip))
            adjustment = -self.risk_probe_weight * normalized
            info.update(
                {
                    "risk_probe_bad_tail_pred": pred,
                    "risk_probe_bad_tail_pred_bounded": bounded,
                    "risk_probe_violation": float(violation),
                    "risk_probe_reward_adjustment": float(adjustment),
                }
            )
        except Exception as exc:
            if self.risk_probe_weight > 0.0:
                raise RuntimeError(
                    "risk probe failed while risk_probe_weight is enabled; aborting to avoid a silent zero risk reward"
                ) from exc
            info["risk_probe_error"] = str(exc)
        return info

    def _scaled_violation(self, score: float, threshold: float) -> float:
        return max(0.0, float(score) - float(threshold)) / max(1.0 - float(threshold), 1e-6)

    def _relative_violation(self, score: float, threshold: float) -> float:
        if float(threshold) <= 0.0:
            return 0.0
        return max(0.0, float(score) - float(threshold)) / max(float(threshold), 1e-6)

    def _tail_effective_threshold(self) -> float:
        if self.route_reward_mode != "tail_curriculum":
            return self.route_tail_threshold
        progress = min(1.0, self._route_episode_count / max(float(self.route_tail_curriculum_episodes), 1.0))
        start = max(self.route_tail_threshold, self.route_tail_curriculum_start)
        return float(start + progress * (self.route_tail_threshold - start))

    def _tail_cvar_threshold(self) -> float:
        if len(self._route_tail_history) < 8:
            return self.route_tail_threshold
        return max(
            self.route_tail_threshold,
            float(np.percentile(np.asarray(self._route_tail_history, dtype=np.float64), self.route_tail_cvar_quantile * 100.0)),
        )

    def _record_tail_feedback(self, tail_score: float, effective_threshold: float) -> None:
        self._route_tail_history.append(float(tail_score))
        if len(self._route_tail_history) > self.route_tail_history_size:
            self._route_tail_history = self._route_tail_history[-self.route_tail_history_size:]
        if self.route_reward_mode in {"tail_lagrangian", "tail_lagrangian_hard"}:
            error = float(tail_score) - float(effective_threshold)
            updated = self._route_tail_lagrange_multiplier + self.route_tail_lagrange_lr * error
            self._route_tail_lagrange_multiplier = float(np.clip(updated, 0.0, self.route_tail_lagrange_max))
        self._route_episode_count += 1

    def _compute_route_reward_adjustment(self, route_info: dict) -> float:
        """Return optional terminal route penalty; disabled by default."""
        if "route_score" not in route_info:
            if self.route_reward_weight > 0.0:
                error = route_info.get("route_probe_error", "route_score missing")
                raise RuntimeError(
                    f"route reward is enabled but route_score is unavailable: {error}"
                )
            route_info["route_reward_adjustment"] = 0.0
            route_info["route_constraint_violation"] = 0.0
            route_info["route_bad_tail_violation"] = 0.0
            route_info["route_tail_effective_threshold"] = self.route_tail_threshold
            route_info["route_tail_lagrange_multiplier"] = self._route_tail_lagrange_multiplier
            route_info["route_tail_history_count"] = len(self._route_tail_history)
            route_info["route_overflow_p99_violation"] = 0.0
            route_info["route_overflow_max_violation"] = 0.0
            route_info["route_feasible"] = False
            return 0.0
        tail_score = float(route_info.get("route_bad_tail_score", route_info.get("bad_tail_score", 0.0)))
        effective_tail_threshold = self._tail_effective_threshold()
        if self.route_reward_mode == "tail_cvar":
            effective_tail_threshold = self._tail_cvar_threshold()
        route_violation = self._scaled_violation(float(route_info["route_score"]), self.route_constraint_threshold)
        tail_violation = self._scaled_violation(tail_score, effective_tail_threshold)
        overflow_p99_violation = self._relative_violation(
            float(route_info.get("route_overflow_p99", 0.0)), self.route_overflow_p99_threshold
        )
        overflow_max_violation = self._relative_violation(
            float(route_info.get("route_overflow_max", 0.0)), self.route_overflow_max_threshold
        )

        if self.route_reward_mode == "constraint":
            normalized = route_violation + self.route_tail_weight * tail_violation
        elif self.route_reward_mode == "constraint_gated":
            normalized = (
                route_violation
                + self.route_tail_weight * tail_violation
                + self.route_overflow_weight * (overflow_p99_violation + overflow_max_violation)
            )
        elif self.route_reward_mode == "tail_hard":
            normalized = self.route_tail_weight * (tail_violation + tail_violation * tail_violation)
        elif self.route_reward_mode == "tail_lagrangian":
            normalized = self._route_tail_lagrange_multiplier * tail_violation
        elif self.route_reward_mode == "tail_lagrangian_hard":
            normalized = self._route_tail_lagrange_multiplier * tail_violation
            normalized += self.route_tail_weight * tail_violation * tail_violation
        elif self.route_reward_mode == "tail_curriculum":
            normalized = self.route_tail_weight * (tail_violation + tail_violation * tail_violation)
        elif self.route_reward_mode == "tail_cvar":
            base_tail_violation = self._scaled_violation(tail_score, self.route_tail_threshold)
            normalized = self.route_tail_weight * (
                0.25 * base_tail_violation + tail_violation + tail_violation * tail_violation
            )
        else:
            normalized = float(route_info["route_score"]) / self.route_reward_reference
            tail_violation = 0.0

        route_info["route_constraint_violation"] = float(route_violation if self.route_reward_mode in {"constraint", "constraint_gated"} else 0.0)
        route_info["route_bad_tail_violation"] = float(tail_violation)
        route_info["route_overflow_p99_violation"] = float(overflow_p99_violation)
        route_info["route_overflow_max_violation"] = float(overflow_max_violation)
        route_info["route_feasible"] = bool(
            route_violation <= 0.0
            and tail_violation <= 0.0
            and overflow_p99_violation <= 0.0
            and overflow_max_violation <= 0.0
        )
        route_info["route_tail_effective_threshold"] = float(effective_tail_threshold)
        route_info["route_tail_lagrange_multiplier"] = float(self._route_tail_lagrange_multiplier)
        route_info["route_tail_history_count"] = len(self._route_tail_history)
        if self.route_reward_clip > 0:
            normalized = float(np.clip(normalized, 0.0, self.route_reward_clip))
        adjustment = -self.route_reward_weight * normalized
        route_info["route_reward_adjustment"] = float(adjustment)
        self._record_tail_feedback(tail_score, effective_tail_threshold)
        return float(adjustment)

    def action_masks(self) -> np.ndarray:
        """Required by sb3-contrib MaskablePPO."""
        return self._action_mask_cache.copy()

    # ------------------------------------------------------------------ #
    #  Reward Helpers
    # ------------------------------------------------------------------ #
    def _connectivity_reward(self, sorted_idx, r, c, ch, cw):
        """Reward for placing near already-placed netlist neighbors."""
        neighbors = self._sorted_neighbors[sorted_idx]
        if not neighbors:
            return 0.0

        # Center of current component in mm
        cx = (c + cw / 2) * self._mm_per_cell
        cy = (r + ch / 2) * self._mm_per_cell

        placed_dists = []
        for nb_idx in neighbors:
            nb_name = self._names_sorted[nb_idx]
            if nb_name not in self._placements:
                continue
            nb_r, nb_c = self._placements[nb_name]
            nb_ch, nb_cw = self._gh[nb_idx], self._gw[nb_idx]
            nb_cx = (nb_c + nb_cw / 2) * self._mm_per_cell
            nb_cy = (nb_r + nb_ch / 2) * self._mm_per_cell
            dist = abs(cx - nb_cx) + abs(cy - nb_cy)  # Manhattan distance
            placed_dists.append(dist)

        if not placed_dists:
            return 0.0  # no neighbors placed yet

        avg_dist = np.mean(placed_dists)
        # Canvas diagonal ~76mm. Reward [0, 0.1] for being close.
        return 0.1 * max(0.0, 1.0 - avg_dist / 40.0)

    # ------------------------------------------------------------------ #
    #  Observations
    # ------------------------------------------------------------------ #
    def _get_obs(self):
        G = self.grid_size
        progress = self._current_step / self.num_components
        if self._current_step < self.num_components:
            mx = self._max_dim
            w_n = self._dims_sorted[self._current_step, 1] / mx
            h_n = self._dims_sorted[self._current_step, 0] / mx
            ic = self._is_ic_sorted[self._current_step]
            pa = self._is_passive_sorted[self._current_step]
        else:
            w_n = h_n = ic = pa = 0.0

        return {
            "density_map": self._density_map[np.newaxis].copy(),
            "canvas_mask": self._valid_mask[np.newaxis].copy(),
            "boundary_dist": self._boundary_dist[np.newaxis].copy(),
            "connect_heat": self._compute_connect_heat()[np.newaxis].copy(),
            "component_features": np.array(
                [w_n, h_n, ic, pa, progress], dtype=np.float32),
            "node_positions": self._node_positions.copy(),
        }

    def _compute_connect_heat(self):
        """Generate heatmap of placed neighbors for current component."""
        G = self.grid_size
        heat = np.zeros((G, G), dtype=np.float32)

        if self._current_step >= self.num_components:
            return heat

        neighbors = self._sorted_neighbors[self._current_step]
        for nb_idx in neighbors:
            nb_name = self._names_sorted[nb_idx]
            if nb_name not in self._placements:
                continue
            nb_r, nb_c = self._placements[nb_name]
            nb_ch, nb_cw = self._gh[nb_idx], self._gw[nb_idx]

            # Create Gaussian-like spread around neighbor center
            center_r = nb_r + nb_ch / 2
            center_c = nb_c + nb_cw / 2

            dist = np.abs(self._grid_rows - center_r) + np.abs(self._grid_cols - center_c)
            heat += np.maximum(0.0, 1.0 - dist / (G * 0.3)).astype(np.float32)

        # Normalize to [0, 1]
        mx = heat.max()
        if mx > 0:
            heat /= mx
        return heat

    # ------------------------------------------------------------------ #
    #  Action Mask (vectorized)
    # ------------------------------------------------------------------ #
    def _compute_action_mask(self):
        G = self.grid_size
        ch, cw = self._gh[self._current_step], self._gw[self._current_step]
        if ch > G or cw > G:
            return np.zeros(G * G, dtype=np.int8)

        valid_int = self._valid_integral
        occ_int   = np.pad(self._density_map, ((1, 0), (1, 0))).cumsum(0).cumsum(1)

        def block_sums(integral):
            br = G - ch + 1
            bc = G - cw + 1
            r0, r1 = np.arange(br), np.arange(ch, G + 1)
            c0, c1 = np.arange(bc), np.arange(cw, G + 1)
            return (integral[np.ix_(r1, c1)]
                  - integral[np.ix_(r0, c1)]
                  - integral[np.ix_(r1, c0)]
                  + integral[np.ix_(r0, c0)])

        valid_sums = block_sums(valid_int)
        occ_sums   = block_sums(occ_int)

        legal = np.zeros((G, G), dtype=np.int8)
        br, bc = G - ch + 1, G - cw + 1
        legal[:br, :bc] = ((valid_sums == ch * cw) & (occ_sums == 0)).astype(np.int8)
        return legal.ravel()

    # ------------------------------------------------------------------ #
    #  HPWL
    # ------------------------------------------------------------------ #
    def _compute_hpwl(self):
        """Per-net HPWL (same logic as score_placements.py)."""
        if self.hpwl_mode == "pin":
            return self._compute_pin_hpwl()
        total = 0.0
        for pins in self._nets.values():
            seen = set()
            coords = []
            for p in pins:
                comp = p["component"]
                if comp in seen or comp not in self._placements:
                    continue
                seen.add(comp)
                r, c = self._placements[comp]
                coords.append((c * self._mm_per_cell, r * self._mm_per_cell))
            if len(coords) < 2:
                continue
            xs = [v[0] for v in coords]
            ys = [v[1] for v in coords]
            total += (max(xs) - min(xs)) + (max(ys) - min(ys))
        return total

    def _compute_pin_hpwl(self):
        """Per-net HPWL using parsed pad offsets from the unified design DB."""
        total = 0.0
        for pins in self._design_graph.pads_by_net.values():
            coords = []
            components_seen = set()
            for pin in pins:
                if pin.refdes not in self._placements:
                    continue
                sorted_idx = self._sorted_idx_by_name.get(pin.refdes)
                if sorted_idx is None:
                    continue
                r, c = self._placements[pin.refdes]
                center_x = (c + self._gw[sorted_idx] / 2.0) * self._mm_per_cell
                center_y = (r + self._gh[sorted_idx] / 2.0) * self._mm_per_cell
                coords.append((center_x + pin.local_dx_mm, center_y + pin.local_dy_mm))
                components_seen.add(pin.refdes)
            if len(coords) < 2 or len(components_seen) < 2:
                continue
            xs = [v[0] for v in coords]
            ys = [v[1] for v in coords]
            total += (max(xs) - min(xs)) + (max(ys) - min(ys))
        return total

    def render(self):
        if self.render_mode == "human":
            print(f"Placed {self._current_step}/{self.num_components}  "
                  f"Occupancy {self._density_map.sum():.0f}/{self.grid_size**2}")


if __name__ == "__main__":
    env = FPCPlacementEnv()
    obs, _ = env.reset(seed=42)
    print(f"Obs keys: {list(obs.keys())}")
    print(f"density_map: {obs['density_map'].shape}")
    print(f"canvas_mask valid cells: {obs['canvas_mask'].sum():.0f}")
    print(f"boundary_dist range: [{obs['boundary_dist'].min():.2f}, {obs['boundary_dist'].max():.2f}]")
    print(f"connect_heat range: [{obs['connect_heat'].min():.2f}, {obs['connect_heat'].max():.2f}]")
    print(f"action_masks valid: {env.action_masks().sum()}")

    done = False
    steps = 0
    total_reward = 0
    while not done:
        valid = np.where(env.action_masks())[0]
        if len(valid) == 0:
            break
        action = np.random.choice(valid)
        obs, reward, done, _, info = env.step(action)
        total_reward += reward
        steps += 1

    print(f"Episode done in {steps} steps, total_reward={total_reward:.4f}, info={info}")
