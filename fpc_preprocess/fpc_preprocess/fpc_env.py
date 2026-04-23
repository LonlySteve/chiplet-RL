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

import csv
import json
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pathlib import Path
from typing import Optional
from scipy.ndimage import distance_transform_edt, maximum_filter

from stress_pipeline_common import detect_component_type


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
                 hpwl_reward_weight: float = 1.0,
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
        self.hpwl_reward_weight = float(hpwl_reward_weight if hpwl_reward_weight is not None else 1.0)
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
        factor = meta["grid_size"][0] // self.grid_size
        self._mm_per_cell = factor / self._scale

        # Downsample: majority vote per block
        G = self.grid_size
        self._valid_mask = np.zeros((G, G), dtype=np.float32)
        for i in range(G):
            for j in range(G):
                block = mask_200[i*factor:(i+1)*factor, j*factor:(j+1)*factor]
                self._valid_mask[i, j] = 1.0 if block.mean() > 0.5 else 0.0

    def _sort_by_area(self):
        areas = self._raw_dims[:, 0] * self._raw_dims[:, 1]
        order = np.argsort(-areas)
        self._order = order
        self._names_sorted = [self._comp_names[i] for i in order]
        self._dims_sorted = self._raw_dims[order]
        self._is_ic_sorted = self._is_ic[order]
        self._is_passive_sorted = self._is_passive[order]

    def _precompute_grid_dims(self):
        self._gh = []
        self._gw = []
        for i in range(self.num_components):
            h = max(1, int(np.ceil(self._dims_sorted[i, 0] / self._mm_per_cell)))
            w = max(1, int(np.ceil(self._dims_sorted[i, 1] / self._mm_per_cell)))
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
        return self.data_dir / "stress_pipeline_v3_reliability" / "routability_dataset_v2_ruleaware" / "sample_index.csv"

    def _load_route_reference(self):
        path = Path(self.route_reference_csv) if self.route_reference_csv else self._default_route_reference_path()
        if not path.exists():
            return None
        fields = ("overflow_sum", "overflow_p95", "overflow_max", "escape_penalty")
        values = {field: [] for field in fields}
        with path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                for field in fields:
                    raw = row.get(field)
                    if raw in ("", None):
                        continue
                    try:
                        values[field].append(float(raw))
                    except ValueError:
                        continue
        if not any(values.values()):
            return None
        return {
            "path": str(path),
            "values": {
                field: np.sort(np.asarray(field_values, dtype=np.float32))
                for field, field_values in values.items()
                if field_values
            },
        }

    def _route_probe_active(self) -> bool:
        return self.enable_route_probe or self.route_reward_weight > 0.0

    def _empirical_percentile(self, field: str, value: float) -> float:
        if not self._route_reference:
            return 0.0
        arr = self._route_reference["values"].get(field)
        if arr is None or arr.size == 0:
            return 0.0
        idx = np.searchsorted(arr, float(value), side="right")
        denom = max(int(arr.size) - 1, 1)
        return float(np.clip(idx / denom, 0.0, 1.0))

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
                "hpwl_reward_adjustment": reward_final,
            }
            stress_info = self._compute_stress_probe_info(final_hpwl)
            reward += self._compute_stress_reward_adjustment(stress_info)
            info.update(stress_info)
            route_info = self._compute_route_probe_info(final_hpwl)
            reward += self._compute_route_reward_adjustment(route_info)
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

    def _compute_route_probe_info(self, final_hpwl: float) -> dict:
        """Compute direct routability proxy metrics at episode end."""
        if not self._route_probe_active():
            return {}
        try:
            G = self.grid_size
            valid_mask = self._valid_mask.astype(np.float32)
            occupancy = self._density_map.astype(np.float32)
            occupancy_shadow = maximum_filter(occupancy, size=3, mode="constant")
            boundary_factor = 0.35 + 0.65 * self._boundary_dist
            shadow_factor = np.where(occupancy_shadow > 0.5, 0.6, 1.0).astype(np.float32)
            occupancy_factor = np.where(occupancy > 0.5, 0.25, 1.0).astype(np.float32)
            capacity = valid_mask * boundary_factor * shadow_factor * occupancy_factor
            demand = np.zeros_like(capacity, dtype=np.float32)

            component_centers_idx = {}
            for sorted_idx, name in enumerate(self._names_sorted):
                if name not in self._placements:
                    continue
                row, col = self._placements[name]
                comp_h, comp_w = self._gh[sorted_idx], self._gw[sorted_idx]
                center_r = min(G - 1, max(0, int(round(row + comp_h / 2.0 - 0.5))))
                center_c = min(G - 1, max(0, int(round(col + comp_w / 2.0 - 0.5))))
                component_centers_idx[name] = (center_r, center_c)

            net_bbox_area_sum = 0.0
            net_bbox_hpwl_sum = 0.0
            routed_net_count = 0
            for pins in self._nets.values():
                comp_names = sorted(
                    {
                        pin.get("component", "")
                        for pin in pins
                        if pin.get("component", "") in component_centers_idx
                    }
                )
                if len(comp_names) < 2:
                    continue
                rows = [component_centers_idx[name][0] for name in comp_names]
                cols = [component_centers_idx[name][1] for name in comp_names]
                min_r, max_r = min(rows), max(rows)
                min_c, max_c = min(cols), max(cols)
                span_r = max_r - min_r + 1
                span_c = max_c - min_c + 1
                bbox_area = max(1, span_r * span_c)
                hpwl_cells = float(span_r + span_c)
                net_weight = float(max(1, len(comp_names) - 1))
                if any(self._component_types.get(name) == "Connector" for name in comp_names):
                    net_weight *= 1.15
                if any(self._component_types.get(name) == "IC" for name in comp_names):
                    net_weight *= 1.05
                demand_add = net_weight * hpwl_cells / float(bbox_area)
                demand[min_r:max_r + 1, min_c:max_c + 1] += demand_add
                net_bbox_area_sum += float(bbox_area)
                net_bbox_hpwl_sum += hpwl_cells
                routed_net_count += 1

            overflow = np.maximum(demand - capacity, 0.0)
            valid_overflow = overflow[valid_mask > 0.5]
            overflow_sum = float(valid_overflow.sum()) if valid_overflow.size else 0.0
            overflow_p95 = float(np.percentile(valid_overflow, 95.0)) if valid_overflow.size else 0.0
            overflow_max = float(valid_overflow.max()) if valid_overflow.size else 0.0

            escape_penalty = 0.0
            for name, (center_r, center_c) in component_centers_idx.items():
                degree = self._degree_counts.get(name, 0)
                comp_type = self._component_types.get(name, "Other")
                if degree < 4 and comp_type not in {"Connector", "IC"}:
                    continue
                r0 = max(0, center_r - 2)
                r1 = min(G, center_r + 3)
                c0 = max(0, center_c - 2)
                c1 = min(G, center_c + 3)
                local_demand = float(demand[r0:r1, c0:c1].sum())
                local_capacity = float(capacity[r0:r1, c0:c1].sum())
                local_excess = max(0.0, local_demand - local_capacity)
                type_bonus = 1.2 if comp_type == "Connector" else 1.0
                if comp_type == "IC":
                    type_bonus = 1.1
                degree_weight = 1.0 + 0.5 * float(degree) / float(self._max_degree)
                escape_penalty += local_excess * degree_weight * type_bonus

            overflow_sum_pct = self._empirical_percentile("overflow_sum", overflow_sum)
            overflow_p95_pct = self._empirical_percentile("overflow_p95", overflow_p95)
            overflow_max_pct = self._empirical_percentile("overflow_max", overflow_max)
            escape_penalty_pct = self._empirical_percentile("escape_penalty", escape_penalty)
            route_score = (
                0.35 * overflow_sum_pct
                + 0.25 * overflow_p95_pct
                + 0.20 * overflow_max_pct
                + 0.20 * escape_penalty_pct
            )

            util_valid = float((occupancy * valid_mask).sum())
            valid_cells = float(valid_mask.sum())
            utilization = util_valid / max(valid_cells, 1.0)
            return {
                "route_probe_enabled": True,
                "route_reference_csv": self._route_reference["path"] if self._route_reference else "",
                "route_score": float(route_score),
                "route_overflow_sum": float(overflow_sum),
                "route_overflow_p95": float(overflow_p95),
                "route_overflow_max": float(overflow_max),
                "route_escape_penalty": float(escape_penalty),
                "route_overflow_sum_percentile": float(overflow_sum_pct),
                "route_overflow_p95_percentile": float(overflow_p95_pct),
                "route_overflow_max_percentile": float(overflow_max_pct),
                "route_escape_penalty_percentile": float(escape_penalty_pct),
                "route_utilization": float(utilization),
                "route_routed_net_count": int(routed_net_count),
                "route_net_bbox_area_mean": float(net_bbox_area_sum / max(routed_net_count, 1)),
                "route_net_bbox_hpwl_mean": float(net_bbox_hpwl_sum / max(routed_net_count, 1)),
                "route_layout_hpwl_mm": float(final_hpwl),
                "route_reward_weight": self.route_reward_weight,
                "route_reward_reference": self.route_reward_reference,
                "route_reward_clip": self.route_reward_clip,
            }
        except Exception as exc:
            return {
                "route_probe_enabled": True,
                "route_probe_error": str(exc),
                "route_reference_csv": self._route_reference["path"] if self._route_reference else "",
                "route_reward_weight": self.route_reward_weight,
                "route_reward_reference": self.route_reward_reference,
                "route_reward_clip": self.route_reward_clip,
            }

    def _compute_route_reward_adjustment(self, route_info: dict) -> float:
        """Return optional terminal route penalty; disabled by default."""
        if "route_score" not in route_info:
            route_info["route_reward_adjustment"] = 0.0
            return 0.0
        if self.route_reward_weight <= 0.0:
            route_info["route_reward_adjustment"] = 0.0
            return 0.0
        normalized = float(route_info["route_score"]) / self.route_reward_reference
        if self.route_reward_clip > 0:
            normalized = float(np.clip(normalized, 0.0, self.route_reward_clip))
        adjustment = -self.route_reward_weight * normalized
        route_info["route_reward_adjustment"] = float(adjustment)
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

            for i in range(G):
                for j in range(G):
                    dist = abs(i - center_r) + abs(j - center_c)
                    heat[i, j] += max(0, 1.0 - dist / (G * 0.3))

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

        valid_int = np.pad(self._valid_mask, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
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
