"""
fpc_env.py - FlexChip FPC RL Placement Environment (Gymnasium + MaskablePPO)

Fixes applied:
- Bug1: HPWL computed per-net (matching score_placements.py)
- Bug2+3: action_masks() method for MaskablePPO
- Bug5: canvas=occupancy (starts 0), valid_mask=board outline (separate)
- Bug7: components sorted by area descending (fixed order)

Architecture:
- 40x40 grid (downsampled from 200x200, each cell ~1.84mm)
- 112 components placed sequentially, large-first
- Sparse HPWL reward at episode end (use gamma=1.0)
"""

import json
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pathlib import Path
from typing import Optional


class FPCPlacementEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, data_dir: str = None, grid_size: int = 40,
                 render_mode: str = None):
        super().__init__()
        self.grid_size = grid_size
        self.render_mode = render_mode

        if data_dir is None:
            data_dir = str(Path(__file__).parent)
        self.data_dir = Path(data_dir)

        # --- Load data ---
        self._load_components()
        self._load_netlist()
        self._load_canvas()

        # --- Sort by area descending (large first) ---
        self._sort_by_area()
        self._precompute_grid_dims()
        self._max_dim = float(max(self._dims_sorted[:, 0].max(),
                                  self._dims_sorted[:, 1].max()))

        N = self.num_components
        G = self.grid_size

        self.action_space = spaces.Discrete(G * G)
        self.observation_space = spaces.Dict({
            "density_map": spaces.Box(0, 1, shape=(1, G, G), dtype=np.float32),
            "canvas_mask": spaces.Box(0, 1, shape=(1, G, G), dtype=np.float32),
            "component_features": spaces.Box(0, 1, shape=(5,), dtype=np.float32),
            "node_positions": spaces.Box(0, 1, shape=(N, 2), dtype=np.float32),
        })

        # State
        self._density_map = None
        self._current_step = 0
        self._placements = {}
        self._node_positions = None
        self._action_mask_cache = None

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

    def _load_netlist(self):
        with open(self.data_dir / "netlist_graph.json", encoding="utf-8") as f:
            data = json.load(f)
        self._nets = data["nets"]
        self._comp_to_idx = {n: i for i, n in enumerate(self._comp_names)}

        # Build edge_index for GAT
        src, dst = [], []
        for pins in self._nets.values():
            idxs = list({self._comp_to_idx[p["component"]]
                         for p in pins if p["component"] in self._comp_to_idx})
            for i in range(len(idxs)):
                for j in range(i + 1, len(idxs)):
                    src += [idxs[i], idxs[j]]
                    dst += [idxs[j], idxs[i]]
        self.edge_index = np.array([src, dst], dtype=np.int64)

    def _load_canvas(self):
        mask_200 = np.load(self.data_dir / "canvas_mask.npy")
        with open(self.data_dir / "canvas_mask.json", encoding="utf-8") as f:
            meta = json.load(f)
        self._scale = meta["scale"]
        factor = meta["grid_size"][0] // self.grid_size
        self._mm_per_cell = factor / self._scale

        # Downsample: majority vote per 5x5 block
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

        self._current_step += 1

        if self._current_step >= self.num_components:
            hpwl = self._compute_hpwl()
            reward = -hpwl / 3000.0   # scale to ~[-1, -0.7] range
            self._action_mask_cache = np.zeros(G * G, dtype=np.int8)
            return self._get_obs(), reward, True, False, {"hpwl": hpwl}

        self._action_mask_cache = self._compute_action_mask()
        if not self._action_mask_cache.any():
            return self._get_obs(), -1.0, True, False, {"stuck": True,
                                                         "placed": self._current_step}
        return self._get_obs(), 0.0, False, False, {}

    def action_masks(self) -> np.ndarray:
        """Required by sb3-contrib MaskablePPO."""
        return self._action_mask_cache.copy()

    # ------------------------------------------------------------------ #
    #  Internals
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
            "component_features": np.array(
                [w_n, h_n, ic, pa, progress], dtype=np.float32),
            "node_positions": self._node_positions.copy(),
        }

    def _compute_action_mask(self):
        """
        Vectorized action mask using 2D integral images (cumsum).
        For each top-left corner (r,c), checks if all cells in the
        ch x cw block are valid AND free — O(G^2) instead of O(G^2*ch*cw).
        ~10-50x faster than the Python double-loop version.
        """
        G = self.grid_size
        ch, cw = self._gh[self._current_step], self._gw[self._current_step]

        # Build integral images for validity and occupancy
        # integral[i,j] = sum of block [0:i, 0:j]
        valid_int = np.pad(self._valid_mask, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        occ_int   = np.pad(self._density_map, ((1, 0), (1, 0))).cumsum(0).cumsum(1)

        # Block sum for top-left (r,c) to bottom-right (r+ch, c+cw):
        # sum = int[r+ch, c+cw] - int[r, c+cw] - int[r+ch, c] + int[r, c]
        def block_sums(integral):
            br = G - ch + 1
            bc = G - cw + 1
            r0, r1 = np.arange(br), np.arange(ch, G + 1)
            c0, c1 = np.arange(bc), np.arange(cw, G + 1)
            return (integral[np.ix_(r1, c1)]
                  - integral[np.ix_(r0, c1)]
                  - integral[np.ix_(r1, c0)]
                  + integral[np.ix_(r0, c0)])  # shape (br, bc)

        valid_sums = block_sums(valid_int)   # must equal ch*cw (all valid)
        occ_sums   = block_sums(occ_int)     # must equal 0 (no occupancy)

        # Legal placements: full block is valid AND fully free
        legal = np.zeros((G, G), dtype=np.int8)
        br, bc = G - ch + 1, G - cw + 1
        legal[:br, :bc] = ((valid_sums == ch * cw) & (occ_sums == 0)).astype(np.int8)
        return legal.ravel()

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
    print(f"action_masks valid: {env.action_masks().sum()}")

    done = False
    steps = 0
    while not done:
        valid = np.where(env.action_masks())[0]
        if len(valid) == 0:
            break
        action = np.random.choice(valid)
        obs, reward, done, _, info = env.step(action)
        steps += 1

    print(f"Episode done in {steps} steps, reward={reward:.4f}, info={info}")
