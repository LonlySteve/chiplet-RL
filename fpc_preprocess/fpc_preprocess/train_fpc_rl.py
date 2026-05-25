"""
train_fpc_rl.py v2 - PPO Training with staged GAT unfreezing + dense reward

Changes from v1:
- CNN: 4 input channels (density, canvas, boundary_dist, connect_heat)
- GAT: staged unfreezing via GATUnfreezeCallback
- GPU support (auto-detect CUDA)
- Hyperparameter optimization for dense reward
- Entropy coefficient decay callback
"""

import os
import sys
import json
import argparse
import csv
import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Distribution

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.callbacks import (
    CheckpointCallback, EvalCallback, BaseCallback, CallbackList
)
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

sys.path.insert(0, str(Path(__file__).parent))
from fpc_env import FPCPlacementEnv
from gnn_encoder import GNNEncoder, PhysicalHeteroGNNEncoder, RouteAwareGNNEncoder
from physical_hetero_graph import build_rl_physical_hetero_static
from rl_stress_probe import DEFAULT_RISK_LABEL_V2_BUNDLE, DEFAULT_RISK_LABEL_V2_LOADS
from routability_metrics import build_route_static_feature_table

try:
    from torch_geometric.data import HeteroData
except ImportError:  # pragma: no cover
    HeteroData = None


Distribution.set_default_validate_args(False)


# ================================================================== #
#  Custom Feature Extractor: 4-ch CNN + GAT + Component Features
# ================================================================== #
class FPCFeatureExtractor(BaseFeaturesExtractor):
    """
    Multi-branch feature extractor for FPC placement v2:
      CNN branch  -> 4 channels (density + canvas + boundary_dist + connect_heat)
      GAT branch  -> graph embedding (starts frozen, can be unfrozen)
      Comp branch -> current component features
    """

    def __init__(self, observation_space, features_dim=256,
                 gat_weights_path=None, data_dir=None):
        super().__init__(observation_space, features_dim)

        G = observation_space["density_map"].shape[1]  # 40

        # ---------- CNN branch (4 channels now) ----------
        self.cnn = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),
        )
        cnn_dim = 64 * 4 * 4

        # ---------- GAT branch (starts frozen, unfreezes later) ----------
        self.use_gat = gat_weights_path is not None and Path(gat_weights_path).exists()
        gat_dim = 0

        if self.use_gat:
            self.gat = GNNEncoder(input_dim=6, hidden_dim=64,
                                  embedding_dim=128, num_heads=4)
            state = torch.load(gat_weights_path, map_location="cpu",
                               weights_only=True)
            self.gat.load_state_dict(state)
            self.gat.eval()
            # Start frozen — will be unfrozen by GATUnfreezeCallback
            for p in self.gat.parameters():
                p.requires_grad = False
            gat_dim = 128
            self.gat_frozen = True

            self._init_graph_data(data_dir or str(Path(__file__).parent))
            print(f"[GAT] Loaded pretrained weights (frozen), edges={self.edge_index.shape[1]}")
        else:
            self.gat_frozen = True
            print("[GAT] Skipped - no weights file found")

        # ---------- Final FC ----------
        comp_dim = 5
        self.fc = nn.Sequential(
            nn.Linear(cnn_dim + gat_dim + comp_dim, 512), nn.ReLU(),
            nn.Linear(512, features_dim), nn.ReLU(),
        )

    def unfreeze_gat(self):
        """Unfreeze GAT parameters for end-to-end training."""
        if self.use_gat and self.gat_frozen:
            for p in self.gat.parameters():
                p.requires_grad = True
            self.gat.train()
            self.gat_frozen = False
            print("[GAT] Unfrozen - parameters now trainable")

    def _init_graph_data(self, data_dir):
        data_dir = Path(data_dir)
        with open(data_dir / "components_features.json", encoding="utf-8") as f:
            comp_data = json.load(f)
        with open(data_dir / "netlist_graph.json", encoding="utf-8") as f:
            netlist = json.load(f)

        names = list(comp_data.keys())
        n2i = {n: i for i, n in enumerate(names)}

        src, dst = [], []
        for pins in netlist["nets"].values():
            idxs = list({n2i[p["component"]] for p in pins if p["component"] in n2i})
            for i in range(len(idxs)):
                for j in range(i + 1, len(idxs)):
                    src += [idxs[i], idxs[j]]
                    dst += [idxs[j], idxs[i]]
        self.register_buffer("edge_index", torch.tensor([src, dst], dtype=torch.long))

        dims = np.array([[comp_data[n]["length_mm"], comp_data[n]["width_mm"]]
                         for n in names], dtype=np.float32)
        dims /= dims.max()
        is_ic = np.array([1.0 if n.startswith("U") else 0.0 for n in names])
        is_pa = np.array([1.0 if n[0] in "RCL" else 0.0 for n in names])
        static = np.column_stack([dims, is_ic, is_pa]).astype(np.float32)
        self.register_buffer("static_feats", torch.tensor(static))

    def forward(self, observations):
        density = observations["density_map"]          # (B,1,G,G)
        canvas = observations["canvas_mask"]            # (B,1,G,G)
        boundary = observations["boundary_dist"]        # (B,1,G,G)
        connect = observations["connect_heat"]          # (B,1,G,G)
        comp = observations["component_features"]       # (B,5)

        # CNN: 4 channel input
        x_cnn = self.cnn(torch.cat([density, canvas, boundary, connect], dim=1))

        parts = [x_cnn]

        # GAT
        if self.use_gat:
            positions = observations["node_positions"]  # (B,N,2)
            parts.append(self._gat_forward(positions))

        parts.append(comp)
        return self.fc(torch.cat(parts, dim=1))

    def _gat_forward(self, positions):
        """GAT forward - allows gradients when unfrozen."""
        B, N, _ = positions.shape
        device = positions.device

        static = self.static_feats.unsqueeze(0).expand(B, -1, -1)
        x = torch.cat([positions, static], dim=-1).reshape(B * N, 6)

        E = self.edge_index.shape[1]
        offsets = torch.arange(B, device=device).view(-1, 1, 1) * N
        ei = (self.edge_index.unsqueeze(0).expand(B, 2, E) + offsets).reshape(2, B * E)
        batch = torch.arange(B, device=device).repeat_interleave(N)

        if self.gat_frozen:
            with torch.no_grad():
                return self.gat.encode(x, ei, batch)
        else:
            return self.gat.encode(x, ei, batch)


class FPCFeatureExtractor(BaseFeaturesExtractor):
    """
    Route-aware override of the feature extractor.

    Keeps the existing 4-channel CNN branch and adds a configurable GAT branch
    that can run in three modes:
      - disabled
      - legacy HPWL-style encoder
      - route_v2 encoder transferred from the grouped-split routability model
      - physical_hetero encoder over component/pad/net/region/keepout graph
    """

    def __init__(self, observation_space, features_dim=256,
                 gat_weights_path=None, gat_variant="legacy",
                 gat_hidden_dim=64,
                 gat_hetero_layers=2,
                 gat_hetero_structural_pools=False,
                 enable_gat=True, data_dir=None):
        super().__init__(observation_space, features_dim)

        self.gat_variant = str(gat_variant or "legacy").strip().lower()
        self.is_physical_hetero = self.gat_variant in {"physical_hetero", "physical_hetero_v2"}
        self.gat_hetero_structural_pools = bool(
            gat_hetero_structural_pools or self.gat_variant == "physical_hetero_v2"
        )
        self.use_gat = bool(enable_gat)

        self.cnn = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),
        )
        cnn_dim = 64 * 4 * 4
        gat_dim = 0

        if self.use_gat:
            if self.gat_variant == "route_v2":
                self.gat = RouteAwareGNNEncoder(
                    input_dim=14,
                    hidden_dim=int(gat_hidden_dim),
                    num_heads=4,
                    dropout=0.15,
                )
            elif self.is_physical_hetero:
                if HeteroData is None:
                    raise ImportError("physical_hetero GAT requires torch_geometric.")
                self.gat = PhysicalHeteroGNNEncoder(
                    hidden_dim=int(gat_hidden_dim),
                    num_layers=int(gat_hetero_layers),
                    dropout=0.15,
                    include_structural_pools=self.gat_hetero_structural_pools,
                )
            else:
                self.gat = GNNEncoder(input_dim=6, hidden_dim=64, embedding_dim=128, num_heads=4)
            self._init_graph_data_v2(data_dir or str(Path(__file__).parent))
            if self.is_physical_hetero:
                self._initialize_physical_hetero_encoder()
            gat_dim = int(getattr(self.gat, "embedding_dim", 128))
            self.gat_frozen = False

            if gat_weights_path and Path(gat_weights_path).exists():
                state = torch.load(gat_weights_path, map_location="cpu", weights_only=True)
                strict = self.gat_variant not in {"route_v2", "physical_hetero", "physical_hetero_v2"}
                incompatible = self.gat.load_state_dict(state, strict=strict)
                self.gat.eval()
                for p in self.gat.parameters():
                    p.requires_grad = False
                self.gat_frozen = True
                if strict:
                    print(f"[GAT] Loaded pretrained {self.gat_variant} weights (frozen), edges={self.edge_index.shape[1]}")
                else:
                    print(
                        f"[GAT] Loaded {self.gat_variant} backbone (frozen), "
                        f"missing={len(incompatible.missing_keys)} unexpected={len(incompatible.unexpected_keys)}, "
                        f"graph={self._gat_graph_label()}"
                    )
            else:
                self.gat.train()
                print(f"[GAT] Using random-init {self.gat_variant} encoder, graph={self._gat_graph_label()}")
        else:
            self.gat_frozen = True
            print("[GAT] Disabled")

        self.fc = nn.Sequential(
            nn.Linear(cnn_dim + gat_dim + 5, 512), nn.ReLU(),
            nn.Linear(512, features_dim), nn.ReLU(),
        )

    def unfreeze_gat(self):
        if self.use_gat and self.gat_frozen:
            for p in self.gat.parameters():
                p.requires_grad = True
            self.gat.train()
            self.gat_frozen = False
            print("[GAT] Unfrozen - parameters now trainable")

    def _init_graph_data_v2(self, data_dir):
        data_dir = Path(data_dir)
        with open(data_dir / "components_features.json", encoding="utf-8") as f:
            comp_data = json.load(f)
        with open(data_dir / "netlist_graph.json", encoding="utf-8") as f:
            netlist = json.load(f)

        names = list(comp_data.keys())
        n2i = {n: i for i, n in enumerate(names)}

        if self.is_physical_hetero:
            self._init_physical_hetero_graph(names)
            return

        src, dst = [], []
        for pins in netlist["nets"].values():
            idxs = list({n2i[p["component"]] for p in pins if p["component"] in n2i})
            for i in range(len(idxs)):
                for j in range(i + 1, len(idxs)):
                    src += [idxs[i], idxs[j]]
                    dst += [idxs[j], idxs[i]]
        self.register_buffer("edge_index", torch.tensor([src, dst], dtype=torch.long))

        if self.gat_variant == "route_v2":
            route_table = build_route_static_feature_table()
            if route_table["component_names"] != names:
                raise ValueError("Route static feature order does not match components_features.json order.")
            static = route_table["static_features"].astype(np.float32)
        else:
            dims = np.array([[comp_data[n]["length_mm"], comp_data[n]["width_mm"]] for n in names], dtype=np.float32)
            dims /= max(float(dims.max()), 1e-6)
            is_ic = np.array([1.0 if n.startswith("U") else 0.0 for n in names], dtype=np.float32)
            is_pa = np.array([1.0 if n[0] in "RCL" else 0.0 for n in names], dtype=np.float32)
            static = np.column_stack([dims, is_ic, is_pa]).astype(np.float32)
        self.register_buffer("static_feats", torch.tensor(static, dtype=torch.float32))

    def _edge_buffer_name(self, edge_type):
        return "edge_" + "__".join(edge_type)

    def _gat_graph_label(self):
        if self.is_physical_hetero:
            return (
                f"components={self.num_components_static}, pads={self.num_pads_static}, "
                f"nets={self.num_nets_static}, regions={self.num_regions_static}, "
                f"structural_pools={self.gat_hetero_structural_pools}"
            )
        return f"edges={self.edge_index.shape[1]}"

    def _init_physical_hetero_graph(self, names):
        graph = build_rl_physical_hetero_static()
        if graph["component_names"] != names:
            raise ValueError("Physical hetero graph order does not match components_features.json order.")
        self.physical_region_grid = int(graph["region_grid"])
        self.physical_board_size_mm = tuple(float(v) for v in graph["board_size_mm"])
        self.num_components_static = len(graph["component_names"])
        self.num_pads_static = int(graph["pad_static_features"].shape[0])
        self.num_nets_static = int(graph["net_static_features"].shape[0])
        self.num_regions_static = int(self.physical_region_grid * self.physical_region_grid)
        self._node_batch_cache = {}
        self._expanded_edge_cache = {}
        self.register_buffer(
            "static_feats",
            torch.tensor(graph["component_static_features"], dtype=torch.float32),
        )
        self.register_buffer(
            "pad_component_idx",
            torch.tensor(graph["pad_component_idx"], dtype=torch.long),
        )
        self.register_buffer(
            "pad_static_feats",
            torch.tensor(graph["pad_static_features"], dtype=torch.float32),
        )
        self.register_buffer(
            "net_static_feats",
            torch.tensor(graph["net_static_features"], dtype=torch.float32),
        )
        self.register_buffer(
            "region_static_feats",
            torch.tensor(graph["region_static_features"], dtype=torch.float32),
        )
        self.register_buffer(
            "keepout_static_feats",
            torch.tensor(graph["keepout_features"], dtype=torch.float32),
        )
        board_x, board_y = self.physical_board_size_mm
        board_scale = max(float(board_x), float(board_y))
        pad_static = np.asarray(graph["pad_static_features"], dtype=np.float32)
        if pad_static.size:
            pad_offsets = np.stack(
                [
                    pad_static[:, 0] * board_scale / max(float(board_x), 1e-6),
                    pad_static[:, 1] * board_scale / max(float(board_y), 1e-6),
                ],
                axis=1,
            ).astype(np.float32)
        else:
            pad_offsets = np.zeros((0, 2), dtype=np.float32)
        self.register_buffer("pad_norm_offsets", torch.tensor(pad_offsets, dtype=torch.float32))
        region_ids = torch.arange(self.num_regions_static, dtype=torch.long)
        self.register_buffer("region_rows_flat", torch.div(region_ids, self.physical_region_grid, rounding_mode="floor"))
        self.register_buffer("region_cols_flat", region_ids % self.physical_region_grid)
        self.net_to_pad_indices = [
            torch.tensor(indices, dtype=torch.long)
            for indices in graph["net_to_pad_indices"]
        ]
        max_net_pads = max((int(indices.numel()) for indices in self.net_to_pad_indices), default=0)
        if max_net_pads > 0:
            net_pad_index = torch.zeros((self.num_nets_static, max_net_pads), dtype=torch.long)
            net_pad_mask = torch.zeros((self.num_nets_static, max_net_pads), dtype=torch.bool)
            for net_idx, indices in enumerate(self.net_to_pad_indices):
                count = int(indices.numel())
                if count > 0:
                    net_pad_index[net_idx, :count] = indices
                    net_pad_mask[net_idx, :count] = True
        else:
            net_pad_index = torch.zeros((self.num_nets_static, 0), dtype=torch.long)
            net_pad_mask = torch.zeros((self.num_nets_static, 0), dtype=torch.bool)
        self.register_buffer("net_pad_index", net_pad_index)
        self.register_buffer("net_pad_mask", net_pad_mask)
        self.hetero_static_edge_types = []
        for edge_type, pairs in graph["edge_index"].items():
            buffer_name = self._edge_buffer_name(edge_type)
            edge = torch.tensor(pairs, dtype=torch.long)
            if edge.numel() == 0:
                edge = torch.empty((2, 0), dtype=torch.long)
            else:
                edge = edge.t().contiguous()
            self.register_buffer(buffer_name, edge)
            self.hetero_static_edge_types.append(tuple(edge_type))

    def _sample_map_at_positions(self, map_tensor, positions):
        B, _, G, _ = map_tensor.shape
        x = positions[..., 0]
        y = positions[..., 1]
        col = torch.clamp(torch.round(x * G - 0.5).long(), 0, G - 1)
        row = torch.clamp(torch.round(y * G - 0.5).long(), 0, G - 1)
        batch = torch.arange(B, device=positions.device).view(B, 1).expand_as(row)
        sampled = map_tensor[batch, 0, row, col]
        placed_mask = self._placed_mask(positions).float()
        return sampled * placed_mask

    def _build_component_route_features(self, observations, positions):
        static = self.static_feats.unsqueeze(0).expand(positions.shape[0], -1, -1)
        placed = self._placed_mask(positions).unsqueeze(-1)
        masked_positions = torch.where(placed, positions, torch.zeros_like(positions))
        boundary_vals = self._sample_map_at_positions(observations["boundary_dist"], positions).unsqueeze(-1)
        density_max = F.max_pool2d(observations["density_map"], kernel_size=5, stride=1, padding=2)
        density_vals = self._sample_map_at_positions(density_max, positions).unsqueeze(-1)
        return torch.cat(
            [
                masked_positions,
                static[..., :4],
                boundary_vals,
                density_vals,
                static[..., 4:],
            ],
            dim=-1,
        )

    def _expand_edge_index(self, base_edge, src_count, dst_count, batch_size, device):
        if base_edge.numel() == 0 or src_count == 0 or dst_count == 0:
            return torch.empty((2, 0), dtype=torch.long, device=device)
        cache_key = (int(base_edge.data_ptr()), int(batch_size), str(device))
        cached = self._expanded_edge_cache.get(cache_key)
        if cached is not None:
            return cached
        base_edge = base_edge.to(device)
        src_offsets = torch.arange(batch_size, device=device).view(-1, 1) * int(src_count)
        dst_offsets = torch.arange(batch_size, device=device).view(-1, 1) * int(dst_count)
        src = base_edge[0].view(1, -1) + src_offsets
        dst = base_edge[1].view(1, -1) + dst_offsets
        expanded = torch.stack([src.reshape(-1), dst.reshape(-1)], dim=0)
        self._expanded_edge_cache[cache_key] = expanded
        return expanded

    def _node_batch(self, batch_size, node_count, device):
        cache_key = (int(batch_size), int(node_count), str(device))
        cached = self._node_batch_cache.get(cache_key)
        if cached is not None:
            return cached
        batch = torch.arange(batch_size, device=device).repeat_interleave(int(node_count))
        self._node_batch_cache[cache_key] = batch
        return batch

    @staticmethod
    def _placed_mask(positions):
        return positions.abs().sum(dim=-1) > 1e-8

    def _make_dynamic_pad_region_edges(self, pad_xy, pad_placed, region_grid):
        B, P, _ = pad_xy.shape
        device = pad_xy.device
        if P == 0 or not torch.any(pad_placed):
            return torch.empty((2, 0), dtype=torch.long, device=device)
        col = torch.clamp(torch.floor(pad_xy[..., 0] * region_grid).long(), 0, region_grid - 1)
        row = torch.clamp(torch.floor(pad_xy[..., 1] * region_grid).long(), 0, region_grid - 1)
        region_id = row * region_grid + col
        src = torch.arange(P, device=device).view(1, -1).expand(B, -1)
        src = src + torch.arange(B, device=device).view(-1, 1) * P
        dst = region_id + torch.arange(B, device=device).view(-1, 1) * (region_grid * region_grid)
        return torch.stack([src[pad_placed], dst[pad_placed]], dim=0)

    def _make_dynamic_component_region_edges(self, positions, region_grid):
        B, N, _ = positions.shape
        device = positions.device
        col = torch.clamp(torch.floor(positions[..., 0] * region_grid).long(), 0, region_grid - 1)
        row = torch.clamp(torch.floor(positions[..., 1] * region_grid).long(), 0, region_grid - 1)
        region_id = row * region_grid + col
        src = torch.arange(N, device=device).view(1, -1).expand(B, -1)
        src = src + torch.arange(B, device=device).view(-1, 1) * N
        dst = region_id + torch.arange(B, device=device).view(-1, 1) * (region_grid * region_grid)
        placed = self._placed_mask(positions)
        if not torch.any(placed):
            return torch.empty((2, 0), dtype=torch.long, device=device)
        return torch.stack([src[placed], dst[placed]], dim=0)

    def _make_dynamic_net_region_edges(self, pad_xy, pad_placed):
        B, _, _ = pad_xy.shape
        device = pad_xy.device
        R = int(self.physical_region_grid)
        if self.net_pad_index.shape[1] == 0:
            return torch.empty((2, 0), dtype=torch.long, device=device)
        net_pad_index = self.net_pad_index.to(device)
        net_pad_mask = self.net_pad_mask.to(device)
        net_pad_xy = pad_xy[:, net_pad_index, :]
        net_pad_valid = pad_placed[:, net_pad_index] & net_pad_mask.unsqueeze(0)
        valid_net = net_pad_valid.sum(dim=-1) >= 2
        if not torch.any(valid_net):
            return torch.empty((2, 0), dtype=torch.long, device=device)

        pad_cols = torch.clamp(torch.floor(net_pad_xy[..., 0] * R).long(), 0, R - 1)
        pad_rows = torch.clamp(torch.floor(net_pad_xy[..., 1] * R).long(), 0, R - 1)
        high = R
        low = -1
        row_min = torch.where(net_pad_valid, pad_rows, torch.full_like(pad_rows, high)).amin(dim=-1)
        row_max = torch.where(net_pad_valid, pad_rows, torch.full_like(pad_rows, low)).amax(dim=-1)
        col_min = torch.where(net_pad_valid, pad_cols, torch.full_like(pad_cols, high)).amin(dim=-1)
        col_max = torch.where(net_pad_valid, pad_cols, torch.full_like(pad_cols, low)).amax(dim=-1)

        region_rows = self.region_rows_flat.to(device).view(1, 1, -1)
        region_cols = self.region_cols_flat.to(device).view(1, 1, -1)
        inside = (
            valid_net.unsqueeze(-1)
            & (region_rows >= row_min.unsqueeze(-1))
            & (region_rows <= row_max.unsqueeze(-1))
            & (region_cols >= col_min.unsqueeze(-1))
            & (region_cols <= col_max.unsqueeze(-1))
        )
        batch_idx, net_idx, region_idx = inside.nonzero(as_tuple=True)
        src = batch_idx * int(self.num_nets_static) + net_idx
        dst = batch_idx * int(self.num_regions_static) + region_idx
        return torch.stack([src, dst], dim=0)

    def _update_net_dynamic_features(self, net_x, pad_xy, pad_placed):
        if self.net_pad_index.shape[1] == 0:
            return net_x
        device = pad_xy.device
        net_pad_index = self.net_pad_index.to(device)
        net_pad_mask = self.net_pad_mask.to(device)
        net_pad_xy = pad_xy[:, net_pad_index, :]
        net_pad_valid = pad_placed[:, net_pad_index] & net_pad_mask.unsqueeze(0)
        valid_net = net_pad_valid.sum(dim=-1) >= 2
        if not torch.any(valid_net):
            net_x[..., 2:4] = 0.0
            return net_x

        pos_inf = torch.full_like(net_pad_xy, float("inf"))
        neg_inf = torch.full_like(net_pad_xy, float("-inf"))
        valid_xy = net_pad_valid.unsqueeze(-1)
        xy_min = torch.where(valid_xy, net_pad_xy, pos_inf).amin(dim=2)
        xy_max = torch.where(valid_xy, net_pad_xy, neg_inf).amax(dim=2)
        span = torch.where(valid_net.unsqueeze(-1), xy_max - xy_min, torch.zeros_like(xy_max))
        net_x[..., 2] = span[..., 0] + span[..., 1]
        net_x[..., 3] = span[..., 0] * span[..., 1]
        return net_x

    def _make_physical_hetero_dicts(self, observations, positions):
        B, N, _ = positions.shape
        device = positions.device
        R = int(self.physical_region_grid)
        R2 = R * R
        P = int(self.num_pads_static)
        M = int(self.num_nets_static)

        x_dict = {}
        batch_dict = {}
        edge_index_dict = {}
        component_x = self._build_component_route_features(observations, positions)
        x_dict["component"] = component_x.reshape(B * N, -1)
        batch_dict["component"] = self._node_batch(B, N, device)
        component_placed = self._placed_mask(positions)

        if P > 0:
            pad_component_idx = self.pad_component_idx.to(device)
            pad_component_pos = positions[:, pad_component_idx, :]
            pad_placed = component_placed[:, pad_component_idx]
            pad_offsets = self.pad_norm_offsets.to(device).view(1, P, 2)
            placed_pad_xy = torch.clamp(pad_component_pos + pad_offsets, 0.0, 1.0)
            pad_xy = torch.where(pad_placed.unsqueeze(-1), placed_pad_xy, torch.zeros_like(placed_pad_xy))
            pad_static = self.pad_static_feats.to(device).unsqueeze(0).expand(B, -1, -1)
            x_dict["pad"] = torch.cat([pad_xy, pad_static], dim=-1).reshape(B * P, -1)
            batch_dict["pad"] = self._node_batch(B, P, device)
        else:
            pad_xy = positions.new_zeros((B, 0, 2))
            pad_placed = torch.zeros((B, 0), dtype=torch.bool, device=device)
            x_dict["pad"] = positions.new_zeros((0, 10))
            batch_dict["pad"] = torch.empty((0,), dtype=torch.long, device=device)

        net_x = self.net_static_feats.to(device).unsqueeze(0).expand(B, -1, -1).clone()
        net_x = self._update_net_dynamic_features(net_x, pad_xy, pad_placed)
        x_dict["net"] = net_x.reshape(B * M, -1)
        batch_dict["net"] = self._node_batch(B, M, device)

        valid = F.adaptive_avg_pool2d(observations["canvas_mask"], (R, R)).reshape(B, R2, 1)
        density = F.adaptive_avg_pool2d(observations["density_map"], (R, R)).reshape(B, R2, 1)
        boundary = F.adaptive_avg_pool2d(observations["boundary_dist"], (R, R)).reshape(B, R2, 1)
        demand = F.adaptive_avg_pool2d(observations["connect_heat"], (R, R)).reshape(B, R2, 1)
        capacity = valid * (0.15 + 0.85 * boundary) * (1.0 - 0.92 * density).clamp_min(0.05)
        overflow = torch.clamp(demand - capacity, min=0.0)
        region_static = self.region_static_feats.to(device).unsqueeze(0).expand(B, -1, -1)
        keepout = region_static[..., 2:3]
        x_dict["region"] = torch.cat(
            [
                region_static[..., 0:2],
                valid,
                keepout,
                density,
                capacity,
                demand,
                overflow,
                overflow,
                region_static[..., 3:4],
            ],
            dim=-1,
        ).reshape(B * R2, -1)
        batch_dict["region"] = self._node_batch(B, R2, device)

        keepout_x = self.keepout_static_feats.to(device).expand(B, -1)
        x_dict["keepout"] = keepout_x
        batch_dict["keepout"] = torch.arange(B, device=device)

        node_counts = {
            "component": N,
            "pad": P,
            "net": M,
            "region": R2,
            "keepout": 1,
        }
        for edge_type in self.hetero_static_edge_types:
            base = getattr(self, self._edge_buffer_name(edge_type))
            edge_index_dict[edge_type] = self._expand_edge_index(
                base,
                node_counts[edge_type[0]],
                node_counts[edge_type[2]],
                B,
                device,
            )

        pad_region = self._make_dynamic_pad_region_edges(pad_xy, pad_placed, R)
        edge_index_dict["pad", "located_in", "region"] = pad_region
        edge_index_dict["region", "rev_located_in", "pad"] = pad_region.flip(0)
        component_region = self._make_dynamic_component_region_edges(positions, R)
        edge_index_dict["component", "occupies", "region"] = component_region
        edge_index_dict["region", "rev_occupies", "component"] = component_region.flip(0)
        net_region = self._make_dynamic_net_region_edges(pad_xy, pad_placed)
        edge_index_dict["net", "projects_to", "region"] = net_region
        edge_index_dict["region", "rev_projects_to", "net"] = net_region.flip(0)
        return x_dict, edge_index_dict, batch_dict

    def _make_physical_hetero_batch(self, observations, positions):
        if HeteroData is None:
            raise ImportError("physical_hetero GAT requires torch_geometric.")
        x_dict, edge_index_dict, batch_dict = self._make_physical_hetero_dicts(observations, positions)
        data = HeteroData()
        for node_type, x in x_dict.items():
            data[node_type].x = x
            data[node_type].batch = batch_dict[node_type]
        for edge_type, edge_index in edge_index_dict.items():
            data[edge_type].edge_index = edge_index
        return data

    def _initialize_physical_hetero_encoder(self):
        B = 1
        N = int(self.num_components_static)
        R = int(self.physical_region_grid)
        device = self.static_feats.device
        obs = {
            "density_map": torch.zeros((B, 1, R, R), dtype=torch.float32, device=device),
            "canvas_mask": torch.ones((B, 1, R, R), dtype=torch.float32, device=device),
            "boundary_dist": torch.ones((B, 1, R, R), dtype=torch.float32, device=device),
            "connect_heat": torch.zeros((B, 1, R, R), dtype=torch.float32, device=device),
        }
        positions = torch.zeros((B, N, 2), dtype=torch.float32, device=device)
        with torch.no_grad():
            x_dict, edge_index_dict, batch_dict = self._make_physical_hetero_dicts(obs, positions)
            self.gat.encode_dict(x_dict, edge_index_dict, batch_dict)

    def _gat_forward_physical_hetero(self, observations, positions):
        x_dict, edge_index_dict, batch_dict = self._make_physical_hetero_dicts(observations, positions)
        if self.gat_frozen:
            with torch.inference_mode():
                return self.gat.encode_dict(x_dict, edge_index_dict, batch_dict)
        return self.gat.encode_dict(x_dict, edge_index_dict, batch_dict)

    def _gat_forward_v2(self, observations, positions):
        B, N, _ = positions.shape
        device = positions.device

        if self.is_physical_hetero:
            return self._gat_forward_physical_hetero(observations, positions)

        static = self.static_feats.unsqueeze(0).expand(B, -1, -1)
        if self.gat_variant == "route_v2":
            x = self._build_component_route_features(observations, positions)
        else:
            x = torch.cat([positions, static], dim=-1)
        x = x.reshape(B * N, -1)

        E = self.edge_index.shape[1]
        offsets = torch.arange(B, device=device).view(-1, 1, 1) * N
        ei = (self.edge_index.unsqueeze(0).expand(B, 2, E) + offsets).reshape(2, B * E)
        batch = torch.arange(B, device=device).repeat_interleave(N)

        if self.gat_frozen:
            with torch.no_grad():
                return self.gat.encode(x, ei, batch)
        return self.gat.encode(x, ei, batch)

    def forward(self, observations):
        density = observations["density_map"]
        canvas = observations["canvas_mask"]
        boundary = observations["boundary_dist"]
        connect = observations["connect_heat"]
        comp = observations["component_features"]

        x_cnn = self.cnn(torch.cat([density, canvas, boundary, connect], dim=1))
        parts = [x_cnn]
        if self.use_gat:
            positions = observations["node_positions"]
            parts.append(self._gat_forward_v2(observations, positions))
        parts.append(comp)
        return self.fc(torch.cat(parts, dim=1))


# ================================================================== #
#  Callbacks
# ================================================================== #
class GATUnfreezeCallback(BaseCallback):
    """Unfreeze GAT parameters after a warm-up phase."""

    def __init__(self, unfreeze_step=50000, gat_lr=1e-5, verbose=1):
        super().__init__(verbose)
        self.unfreeze_step = unfreeze_step
        self.gat_lr = float(gat_lr)
        self.unfrozen = False

    def _on_step(self):
        if not self.unfrozen and self.num_timesteps >= self.unfreeze_step:
            extractor = self.model.policy.features_extractor
            if getattr(extractor, "use_gat", False) and hasattr(extractor, 'unfreeze_gat'):
                extractor.unfreeze_gat()

                # Rebuild optimizer with differential learning rate
                gat_params = list(extractor.gat.parameters())
                gat_ids = set(id(p) for p in gat_params)
                other_params = [p for p in self.model.policy.parameters()
                               if id(p) not in gat_ids and p.requires_grad]

                new_optimizer = torch.optim.Adam([
                    {"params": other_params, "lr": self.model.learning_rate},
                    {"params": gat_params, "lr": self.gat_lr},
                ], eps=1e-5)
                self.model.policy.optimizer = new_optimizer

                if self.verbose:
                    print(f"[Callback] GAT unfrozen at step {self.num_timesteps}, "
                          f"GAT lr={self.gat_lr}, Policy lr={self.model.learning_rate}")

            self.unfrozen = True
        return True


class EntropyDecayCallback(BaseCallback):
    """Linearly decay entropy coefficient during training."""

    def __init__(self, initial_ent=0.05, final_ent=0.01, decay_steps=300000):
        super().__init__()
        self.initial_ent = initial_ent
        self.final_ent = final_ent
        self.decay_steps = decay_steps

    def _on_step(self):
        progress = min(1.0, self.num_timesteps / self.decay_steps)
        new_ent = self.initial_ent + (self.final_ent - self.initial_ent) * progress
        self.model.ent_coef = new_ent
        return True


class HpwlLoggerCallback(BaseCallback):
    """Log HPWL, placement quality, and optional stress probe metrics."""

    def __init__(self):
        super().__init__()
        self._hpwl_buffer = []
        self._placement_quality_buffer = []
        self._route_score_buffer = []
        self._route_bad_tail_buffer = []
        self._route_constraint_violation_buffer = []
        self._route_reward_adjustment_buffer = []
        self._route_error_count = 0
        self._risk_probe_pred_buffer = []
        self._risk_probe_adjustment_buffer = []
        self._risk_probe_error_count = 0
        self._stress_score_buffer = []
        self._stress_high_recall_buffer = []
        self._stress_filtered_count = 0
        self._stress_reward_adjustment_buffer = []
        self._stress_error_count = 0

    def _on_step(self):
        infos = self.locals.get("infos", [])
        for info in infos:
            if "hpwl" in info:
                self._hpwl_buffer.append(info["hpwl"])
            if "placement_quality" in info:
                self._placement_quality_buffer.append(info["placement_quality"])
            if "route_score" in info:
                self._route_score_buffer.append(info["route_score"])
            if "route_bad_tail_score" in info:
                self._route_bad_tail_buffer.append(info["route_bad_tail_score"])
            if "route_constraint_violation" in info:
                self._route_constraint_violation_buffer.append(info["route_constraint_violation"])
            if "route_reward_adjustment" in info:
                self._route_reward_adjustment_buffer.append(info["route_reward_adjustment"])
            if "route_probe_error" in info:
                self._route_error_count += 1
            if "risk_probe_bad_tail_pred_bounded" in info:
                self._risk_probe_pred_buffer.append(info["risk_probe_bad_tail_pred_bounded"])
            if "risk_probe_reward_adjustment" in info:
                self._risk_probe_adjustment_buffer.append(info["risk_probe_reward_adjustment"])
            if "risk_probe_error" in info:
                self._risk_probe_error_count += 1
            if "stress_score_v2" in info:
                self._stress_score_buffer.append(info["stress_score_v2"])
            if "stress_high_recall_score_v3hb" in info:
                self._stress_high_recall_buffer.append(info["stress_high_recall_score_v3hb"])
            if info.get("stress_high_recall_filtered_v3hb"):
                self._stress_filtered_count += 1
            if "stress_reward_adjustment" in info:
                self._stress_reward_adjustment_buffer.append(info["stress_reward_adjustment"])
            if "stress_probe_error" in info:
                self._stress_error_count += 1

        if len(self._hpwl_buffer) >= 10:
            mean_hpwl = np.mean(self._hpwl_buffer)
            self.logger.record("custom/mean_hpwl", mean_hpwl)
            self.logger.record("custom/min_hpwl", min(self._hpwl_buffer))
            if self._placement_quality_buffer:
                self.logger.record("custom/mean_placement_quality", np.mean(self._placement_quality_buffer))
                self.logger.record("custom/max_placement_quality", max(self._placement_quality_buffer))
            if self._route_score_buffer:
                self.logger.record("custom/mean_route_score", np.mean(self._route_score_buffer))
                self.logger.record("custom/min_route_score", min(self._route_score_buffer))
                self.logger.record("custom/max_route_score", max(self._route_score_buffer))
                pair_count = min(len(self._hpwl_buffer), len(self._route_score_buffer))
                if pair_count >= 2:
                    hpwl = np.asarray(self._hpwl_buffer[-pair_count:], dtype=np.float32)
                    route = np.asarray(self._route_score_buffer[-pair_count:], dtype=np.float32)
                    if hpwl.std() > 0 and route.std() > 0:
                        self.logger.record("custom/hpwl_route_score_corr", float(np.corrcoef(hpwl, route)[0, 1]))
            if self._route_reward_adjustment_buffer:
                self.logger.record("custom/mean_route_reward_adjustment", np.mean(self._route_reward_adjustment_buffer))
            if self._route_bad_tail_buffer:
                self.logger.record("custom/mean_route_bad_tail_score", np.mean(self._route_bad_tail_buffer))
                self.logger.record("custom/max_route_bad_tail_score", max(self._route_bad_tail_buffer))
            if self._route_constraint_violation_buffer:
                self.logger.record("custom/mean_route_constraint_violation", np.mean(self._route_constraint_violation_buffer))
            if self._route_error_count:
                self.logger.record("custom/route_probe_error_count", self._route_error_count)
            if self._risk_probe_pred_buffer:
                self.logger.record("custom/mean_risk_probe_bad_tail_pred", np.mean(self._risk_probe_pred_buffer))
                self.logger.record("custom/max_risk_probe_bad_tail_pred", max(self._risk_probe_pred_buffer))
            if self._risk_probe_adjustment_buffer:
                self.logger.record("custom/mean_risk_probe_reward_adjustment", np.mean(self._risk_probe_adjustment_buffer))
            if self._risk_probe_error_count:
                self.logger.record("custom/risk_probe_error_count", self._risk_probe_error_count)
            if self._stress_score_buffer:
                self.logger.record("custom/mean_stress_score_v2", np.mean(self._stress_score_buffer))
                self.logger.record("custom/min_stress_score_v2", min(self._stress_score_buffer))
                self.logger.record("custom/max_stress_score_v2", max(self._stress_score_buffer))
                pair_count = min(len(self._hpwl_buffer), len(self._stress_score_buffer))
                if pair_count >= 2:
                    hpwl = np.asarray(self._hpwl_buffer[-pair_count:], dtype=np.float32)
                    stress = np.asarray(self._stress_score_buffer[-pair_count:], dtype=np.float32)
                    if hpwl.std() > 0 and stress.std() > 0:
                        self.logger.record("custom/hpwl_stress_score_corr", float(np.corrcoef(hpwl, stress)[0, 1]))
            if self._stress_high_recall_buffer:
                self.logger.record("custom/mean_stress_high_recall_score_v3hb", np.mean(self._stress_high_recall_buffer))
                self.logger.record("custom/max_stress_high_recall_score_v3hb", max(self._stress_high_recall_buffer))
                self.logger.record("custom/stress_high_recall_filtered_count", self._stress_filtered_count)
            if self._stress_reward_adjustment_buffer:
                self.logger.record("custom/mean_stress_reward_adjustment", np.mean(self._stress_reward_adjustment_buffer))
            if self._stress_error_count:
                self.logger.record("custom/stress_probe_error_count", self._stress_error_count)
            self._hpwl_buffer.clear()
            self._placement_quality_buffer.clear()
            self._route_score_buffer.clear()
            self._route_bad_tail_buffer.clear()
            self._route_constraint_violation_buffer.clear()
            self._route_reward_adjustment_buffer.clear()
            self._route_error_count = 0
            self._risk_probe_pred_buffer.clear()
            self._risk_probe_adjustment_buffer.clear()
            self._risk_probe_error_count = 0
            self._stress_score_buffer.clear()
            self._stress_high_recall_buffer.clear()
            self._stress_filtered_count = 0
            self._stress_reward_adjustment_buffer.clear()
            self._stress_error_count = 0

        return True


class AuxBadTailCallback(BaseCallback):
    """Train a small auxiliary bad-tail head against terminal route_score_v3 labels."""

    def __init__(self, weight=0.0, lr=1e-4, batch_size=64, updates=2, max_buffer=512):
        super().__init__()
        self.weight = float(weight or 0.0)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.updates = int(updates)
        self.max_buffer = int(max_buffer)
        self._buffer = []
        self._head = None
        self._optimizer = None

    def _on_training_start(self) -> None:
        if self.weight <= 0.0:
            return
        extractor = self.model.policy.features_extractor
        features_dim = int(getattr(extractor, "features_dim", getattr(extractor, "_features_dim", 256)))
        self._head = nn.Sequential(
            nn.Linear(features_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        ).to(self.model.device)
        params = [p for p in extractor.parameters() if p.requires_grad] + list(self._head.parameters())
        self._optimizer = torch.optim.Adam(params, lr=self.lr, eps=1e-5)
        print(f"[AUX BAD TAIL] Enabled: weight={self.weight}, lr={self.lr}, updates={self.updates}")

    def _on_step(self):
        if self.weight <= 0.0:
            return True
        infos = self.locals.get("infos", [])
        for info in infos:
            target = info.get("route_bad_tail_score")
            obs = info.get("terminal_observation")
            if target in ("", None) or obs is None:
                continue
            self._buffer.append(
                {
                    "obs": {key: np.asarray(value).copy() for key, value in obs.items()},
                    "target": float(target),
                }
            )
        if len(self._buffer) > self.max_buffer:
            self._buffer = self._buffer[-self.max_buffer:]
        return True

    def _make_obs_batch(self, samples):
        keys = samples[0]["obs"].keys()
        return {
            key: torch.as_tensor(
                np.stack([sample["obs"][key] for sample in samples]).astype(np.float32),
                device=self.model.device,
            )
            for key in keys
        }

    def _on_rollout_end(self) -> None:
        if self.weight <= 0.0 or self._head is None or self._optimizer is None:
            return
        if not self._buffer:
            return
        extractor = self.model.policy.features_extractor
        extractor.train()
        self._head.train()
        last_loss = None
        for _ in range(max(self.updates, 1)):
            batch_size = min(max(self.batch_size, 1), len(self._buffer))
            idx = np.random.choice(len(self._buffer), size=batch_size, replace=False)
            samples = [self._buffer[int(i)] for i in idx]
            obs_batch = self._make_obs_batch(samples)
            targets = torch.as_tensor([sample["target"] for sample in samples], dtype=torch.float32, device=self.model.device)
            preds = self._head(extractor(obs_batch)).squeeze(-1)
            loss = F.mse_loss(preds, targets) * self.weight
            self._optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for group in self._optimizer.param_groups for p in group["params"]],
                max_norm=0.5,
            )
            self._optimizer.step()
            self._optimizer.zero_grad(set_to_none=True)
            last_loss = float(loss.detach().cpu().item())
        if last_loss is not None:
            self.logger.record("custom/aux_bad_tail_loss", last_loss)
            self.logger.record("custom/aux_bad_tail_buffer", len(self._buffer))


class AuxPlacementQualityCallback(BaseCallback):
    """Auxiliary HPWL/route/bad-tail supervision plus optional GAT anchor regularization."""

    def __init__(
        self,
        weight=0.0,
        lr=3e-5,
        batch_size=64,
        updates=1,
        max_buffer=1024,
        hpwl_scale=2000.0,
        encoder_anchor_weight=0.0,
    ):
        super().__init__()
        self.weight = float(weight or 0.0)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.updates = int(updates)
        self.max_buffer = int(max_buffer)
        self.hpwl_scale = max(float(hpwl_scale), 1e-6)
        self.encoder_anchor_weight = float(encoder_anchor_weight or 0.0)
        self._buffer = []
        self._head = None
        self._optimizer = None
        self._anchor_params = []

    def _on_training_start(self) -> None:
        if self.weight <= 0.0 and self.encoder_anchor_weight <= 0.0:
            return
        extractor = self.model.policy.features_extractor
        features_dim = int(getattr(extractor, "features_dim", getattr(extractor, "_features_dim", 256)))
        self._head = nn.Sequential(
            nn.Linear(features_dim, 96),
            nn.ReLU(),
            nn.Linear(96, 3),
        ).to(self.model.device)
        extractor_params = list(extractor.parameters())
        params = extractor_params + list(self._head.parameters())
        self._optimizer = torch.optim.Adam(params, lr=self.lr, eps=1e-5)
        gat = getattr(extractor, "gat", None)
        if gat is not None:
            self._anchor_params = [
                (p, p.detach().clone())
                for p in gat.parameters()
            ]
        print(
            "[AUX QUALITY] Enabled: "
            f"weight={self.weight}, lr={self.lr}, updates={self.updates}, "
            f"anchor_weight={self.encoder_anchor_weight}, anchor_params={len(self._anchor_params)}"
        )

    def _on_step(self):
        if self.weight <= 0.0 and self.encoder_anchor_weight <= 0.0:
            return True
        infos = self.locals.get("infos", [])
        for info in infos:
            obs = info.get("terminal_observation")
            hpwl = info.get("hpwl")
            route = info.get("route_score")
            bad_tail = info.get("route_bad_tail_score")
            if obs is None or hpwl in ("", None) or route in ("", None) or bad_tail in ("", None):
                continue
            self._buffer.append(
                {
                    "obs": {key: np.asarray(value).copy() for key, value in obs.items()},
                    "target": [
                        float(hpwl) / self.hpwl_scale,
                        float(route),
                        float(bad_tail),
                    ],
                }
            )
        if len(self._buffer) > self.max_buffer:
            self._buffer = self._buffer[-self.max_buffer:]
        return True

    def _make_obs_batch(self, samples):
        keys = samples[0]["obs"].keys()
        return {
            key: torch.as_tensor(
                np.stack([sample["obs"][key] for sample in samples]).astype(np.float32),
                device=self.model.device,
            )
            for key in keys
        }

    def _anchor_loss(self):
        if not self._anchor_params:
            return torch.zeros((), device=self.model.device)
        total = torch.zeros((), device=self.model.device)
        count = 0
        for param, anchor in self._anchor_params:
            diff = param - anchor.to(param.device)
            total = total + diff.pow(2).sum()
            count += diff.numel()
        return total / max(count, 1)

    def _on_rollout_end(self) -> None:
        if self._head is None or self._optimizer is None or not self._buffer:
            return
        extractor = self.model.policy.features_extractor
        extractor.train()
        self._head.train()
        last_aux = None
        last_anchor = None
        for _ in range(max(self.updates, 1)):
            batch_size = min(max(self.batch_size, 1), len(self._buffer))
            idx = np.random.choice(len(self._buffer), size=batch_size, replace=False)
            samples = [self._buffer[int(i)] for i in idx]
            obs_batch = self._make_obs_batch(samples)
            targets = torch.as_tensor(
                [sample["target"] for sample in samples],
                dtype=torch.float32,
                device=self.model.device,
            )
            preds = self._head(extractor(obs_batch))
            aux_loss = F.mse_loss(preds, targets)
            anchor_loss = self._anchor_loss()
            loss = self.weight * aux_loss + self.encoder_anchor_weight * anchor_loss
            self._optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for group in self._optimizer.param_groups for p in group["params"]],
                max_norm=0.5,
            )
            self._optimizer.step()
            self._optimizer.zero_grad(set_to_none=True)
            last_aux = float(aux_loss.detach().cpu().item())
            last_anchor = float(anchor_loss.detach().cpu().item())
        if last_aux is not None:
            self.logger.record("custom/aux_quality_loss", last_aux)
            self.logger.record("custom/aux_quality_anchor_mse", last_anchor or 0.0)
            self.logger.record("custom/aux_quality_buffer", len(self._buffer))


# ================================================================== #
#  Training
# ================================================================== #
def make_env(
    data_dir,
    grid_size,
    enable_route_probe=False,
    route_reference_csv="",
    route_reward_weight=0.0,
    route_reward_reference=0.5,
    route_reward_clip=2.0,
    route_reward_mode="constraint",
    route_constraint_threshold=0.60,
    route_tail_threshold=0.70,
    route_tail_weight=1.0,
    route_tail_lagrange_lr=0.05,
    route_tail_lagrange_max=6.0,
    route_tail_curriculum_start=None,
    route_tail_curriculum_episodes=2000,
    route_tail_cvar_quantile=0.80,
    route_tail_history_size=256,
    route_overflow_p99_threshold=0.0,
    route_overflow_max_threshold=0.0,
    route_overflow_weight=1.0,
    risk_probe_model="",
    risk_probe_weight=0.0,
    risk_probe_threshold=0.86,
    risk_probe_clip=3.0,
    risk_probe_device="cpu",
    stress_probe_bundle=None,
    stress_probe_loads=None,
    stress_probe_device="cpu",
    hpwl_reward_weight=1.0,
    hpwl_mode="legacy",
    stress_reward_weight=0.0,
    stress_reward_reference=3.5,
    stress_reward_clip=1.0,
    stress_balanced_std_lambda=-0.5,
    stress_high_recall_std_lambda=2.05,
    stress_high_recall_threshold=None,
    stress_high_recall_penalty_weight=0.0,
    stress_high_recall_reject=False,
):
    def _init():
        return FPCPlacementEnv(
            data_dir=data_dir,
            grid_size=grid_size,
            enable_route_probe=enable_route_probe,
            route_reference_csv=route_reference_csv,
            route_reward_weight=route_reward_weight,
            route_reward_reference=route_reward_reference,
            route_reward_clip=route_reward_clip,
            route_reward_mode=route_reward_mode,
            route_constraint_threshold=route_constraint_threshold,
            route_tail_threshold=route_tail_threshold,
            route_tail_weight=route_tail_weight,
            route_tail_lagrange_lr=route_tail_lagrange_lr,
            route_tail_lagrange_max=route_tail_lagrange_max,
            route_tail_curriculum_start=route_tail_curriculum_start,
            route_tail_curriculum_episodes=route_tail_curriculum_episodes,
            route_tail_cvar_quantile=route_tail_cvar_quantile,
            route_tail_history_size=route_tail_history_size,
            route_overflow_p99_threshold=route_overflow_p99_threshold,
            route_overflow_max_threshold=route_overflow_max_threshold,
            route_overflow_weight=route_overflow_weight,
            risk_probe_model=risk_probe_model,
            risk_probe_weight=risk_probe_weight,
            risk_probe_threshold=risk_probe_threshold,
            risk_probe_clip=risk_probe_clip,
            risk_probe_device=risk_probe_device,
            stress_probe_bundle=stress_probe_bundle,
            stress_probe_loads=stress_probe_loads,
            stress_probe_device=stress_probe_device,
            hpwl_reward_weight=hpwl_reward_weight,
            hpwl_mode=hpwl_mode,
            stress_reward_weight=stress_reward_weight,
            stress_reward_reference=stress_reward_reference,
            stress_reward_clip=stress_reward_clip,
            stress_balanced_std_lambda=stress_balanced_std_lambda,
            stress_high_recall_std_lambda=stress_high_recall_std_lambda,
            stress_high_recall_threshold=stress_high_recall_threshold,
            stress_high_recall_penalty_weight=stress_high_recall_penalty_weight,
            stress_high_recall_reject=stress_high_recall_reject,
        )
    return _init


def resolve_stress_probe_paths(args):
    """Resolve optional stress probe paths without enabling reward coupling."""
    if not getattr(args, "enable_stress_probe", False) and not getattr(args, "stress_probe_bundle", ""):
        return None, None
    bundle = args.stress_probe_bundle or str(DEFAULT_RISK_LABEL_V2_BUNDLE)
    loads = args.stress_probe_loads or str(DEFAULT_RISK_LABEL_V2_LOADS)
    return bundle, loads


def resolve_route_reference_path(args):
    """Resolve optional direct routability probe/reference paths."""
    if not getattr(args, "enable_route_probe", False) and getattr(args, "route_reward_weight", 0.0) <= 0.0 and not getattr(args, "route_reference_csv", ""):
        return ""
    default_path = Path(__file__).parent / "stress_pipeline_v3_reliability" / "routability_dataset_v6_legal_tail_hetero_trainref" / "sample_index.csv"
    return str(Path(args.route_reference_csv)) if getattr(args, "route_reference_csv", "") else str(default_path)


def get_device():
    """Auto-detect best device."""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"[Device] Using CUDA: {name}")
        return "cuda"
    else:
        print("[Device] Using CPU")
        return "cpu"


def load_common_policy_weights(model, init_path: str, device: str, skip_action_head: bool = False) -> None:
    """Partially initialize a policy from another PPO model by matching tensor shapes."""
    init_path = str(init_path or "").strip()
    if not init_path:
        return
    if not Path(init_path).exists():
        raise FileNotFoundError(f"--init-common-from not found: {init_path}")

    import torch.optim

    original_load = torch.optim.Optimizer.load_state_dict

    def safe_optimizer_load(self, state_dict, strict=True):
        try:
            original_load(self, state_dict)
        except (ValueError, RuntimeError):
            pass

    torch.optim.Optimizer.load_state_dict = safe_optimizer_load
    try:
        try:
            source = MaskablePPO.load(init_path, device=device)
            source_state = source.policy.state_dict()
        except ModuleNotFoundError as exc:
            if "pathlib._local" not in str(exc):
                raise
            import io
            import zipfile

            with zipfile.ZipFile(init_path) as archive:
                with archive.open("policy.pth") as f:
                    payload = io.BytesIO(f.read())
            try:
                source_state = torch.load(payload, map_location=device, weights_only=True)
            except TypeError:
                source_state = torch.load(payload, map_location=device)
            print("[INIT] Loaded policy.pth directly from zip after SB3 metadata fallback")
    finally:
        torch.optim.Optimizer.load_state_dict = original_load

    target_state = model.policy.state_dict()
    copied = []
    skipped_shape = []
    skipped_prefix = []
    for key, target_value in target_state.items():
        if skip_action_head and key.startswith("action_net."):
            skipped_prefix.append(key)
            continue
        source_value = source_state.get(key)
        if source_value is None:
            continue
        if tuple(source_value.shape) != tuple(target_value.shape):
            skipped_shape.append(key)
            continue
        target_state[key] = source_value.detach().clone()
        copied.append(key)
    model.policy.load_state_dict(target_state, strict=True)
    print(
        f"[INIT] Loaded common policy tensors from {init_path}: "
        f"copied={len(copied)}, skipped_shape={len(skipped_shape)}, skipped_prefix={len(skipped_prefix)}"
    )


def train(args):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    resume_tag = "resume" if args.resume else "new"
    log_dir = os.path.join(args.log_dir, f"fpc_v2_{ts}_{resume_tag}")
    save_dir = os.path.join(args.save_dir, f"fpc_v2_{ts}_{resume_tag}")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.join(log_dir, "MaskablePPO_1"), exist_ok=True)
    tensorboard_log = None if args.disable_tensorboard else log_dir

    data_dir = str(Path(__file__).parent)
    gat_path = str(args.gat_weights_path or "").strip()
    if not gat_path and args.gat_variant == "legacy":
        default_legacy_gat = Path(data_dir) / "gnn_encoder_pretrained.pth"
        if default_legacy_gat.exists():
            gat_path = str(default_legacy_gat)
    device = args.device if args.device else get_device()
    stress_probe_bundle, stress_probe_loads = resolve_stress_probe_paths(args)
    route_reference_csv = resolve_route_reference_path(args)
    if stress_probe_bundle:
        if args.stress_reward_weight > 0:
            print("[STRESS PROBE] Enabled with small terminal reward penalty")
        else:
            print("[STRESS PROBE] Enabled for logging only; reward weight remains 0.0")
        print(f"[STRESS PROBE] Bundle -> {stress_probe_bundle}")
        print(f"[STRESS PROBE] Loads  -> {stress_probe_loads}")
        print(f"[STRESS PROBE] HPWL weight -> {args.hpwl_reward_weight}")
        print(f"[STRESS PROBE] Stress weight/reference/clip -> {args.stress_reward_weight}/{args.stress_reward_reference}/{args.stress_reward_clip}")
        print(f"[STRESS PROBE] V3H-B lambdas balanced/high-recall -> {args.stress_balanced_std_lambda}/{args.stress_high_recall_std_lambda}")
        print(f"[STRESS PROBE] High-recall threshold/penalty/reject -> {args.stress_high_recall_threshold}/{args.stress_high_recall_penalty_weight}/{args.stress_high_recall_reject}")
        if args.n_envs > 1:
            print("[STRESS PROBE] Note: each subprocess env will load its own probe model.")
    risk_probe_enabled = bool(args.risk_probe_model or args.risk_probe_weight > 0.0)
    route_probe_enabled = bool(args.enable_route_probe or args.route_reward_weight > 0.0 or route_reference_csv or risk_probe_enabled)
    if route_probe_enabled:
        mode = "reward + logging" if args.route_reward_weight > 0 else "logging only"
        print(f"[ROUTE PROBE] Enabled ({mode})")
        print(f"[ROUTE PROBE] Reference -> {route_reference_csv}")
        print(f"[ROUTE PROBE] Weight/reference/clip -> {args.route_reward_weight}/{args.route_reward_reference}/{args.route_reward_clip}")
        print(
            f"[ROUTE PROBE] Reward mode -> {args.route_reward_mode}, "
            f"constraint/tail -> {args.route_constraint_threshold}/{args.route_tail_threshold}, "
            f"tail_weight -> {args.route_tail_weight}"
        )
        print(
            f"[ROUTE PROBE] Tail controls -> lagrange_lr/max "
            f"{args.route_tail_lagrange_lr}/{args.route_tail_lagrange_max}, "
            f"curriculum_start/episodes {args.route_tail_curriculum_start}/{args.route_tail_curriculum_episodes}, "
            f"cvar_q/history {args.route_tail_cvar_quantile}/{args.route_tail_history_size}"
        )
        print(
            f"[ROUTE PROBE] Overflow constraints -> "
            f"p99/max {args.route_overflow_p99_threshold}/{args.route_overflow_max_threshold}, "
            f"weight {args.route_overflow_weight}"
        )
    if risk_probe_enabled:
        mode = "reward + logging" if args.risk_probe_weight > 0 else "logging only"
        print(f"[RISK PROBE] Frozen bad-tail GNN enabled ({mode})")
        print(f"[RISK PROBE] Model -> {args.risk_probe_model}")
        print(f"[RISK PROBE] Weight/threshold/clip -> {args.risk_probe_weight}/{args.risk_probe_threshold}/{args.risk_probe_clip}")
        print(f"[RISK PROBE] Device -> {args.risk_probe_device}")
    if args.hpwl_mode != "legacy":
        print(f"[HPWL] Reward target -> {args.hpwl_mode}")

    # Vectorized env
    if args.n_envs > 1:
        env = SubprocVecEnv([
            make_env(
                data_dir,
                args.grid_size,
                enable_route_probe=route_probe_enabled,
                route_reference_csv=route_reference_csv,
                route_reward_weight=args.route_reward_weight,
                route_reward_reference=args.route_reward_reference,
                route_reward_clip=args.route_reward_clip,
                route_reward_mode=args.route_reward_mode,
                route_constraint_threshold=args.route_constraint_threshold,
                route_tail_threshold=args.route_tail_threshold,
                route_tail_weight=args.route_tail_weight,
                route_tail_lagrange_lr=args.route_tail_lagrange_lr,
                route_tail_lagrange_max=args.route_tail_lagrange_max,
                route_tail_curriculum_start=args.route_tail_curriculum_start,
                route_tail_curriculum_episodes=args.route_tail_curriculum_episodes,
                route_tail_cvar_quantile=args.route_tail_cvar_quantile,
                route_tail_history_size=args.route_tail_history_size,
                route_overflow_p99_threshold=args.route_overflow_p99_threshold,
                route_overflow_max_threshold=args.route_overflow_max_threshold,
                route_overflow_weight=args.route_overflow_weight,
                risk_probe_model=args.risk_probe_model,
                risk_probe_weight=args.risk_probe_weight,
                risk_probe_threshold=args.risk_probe_threshold,
                risk_probe_clip=args.risk_probe_clip,
                risk_probe_device=args.risk_probe_device,
                stress_probe_bundle=stress_probe_bundle,
                stress_probe_loads=stress_probe_loads,
                stress_probe_device=args.stress_probe_device,
                hpwl_reward_weight=args.hpwl_reward_weight,
                hpwl_mode=args.hpwl_mode,
                stress_reward_weight=args.stress_reward_weight,
                stress_reward_reference=args.stress_reward_reference,
                stress_reward_clip=args.stress_reward_clip,
                stress_balanced_std_lambda=args.stress_balanced_std_lambda,
                stress_high_recall_std_lambda=args.stress_high_recall_std_lambda,
                stress_high_recall_threshold=args.stress_high_recall_threshold,
                stress_high_recall_penalty_weight=args.stress_high_recall_penalty_weight,
                stress_high_recall_reject=args.stress_high_recall_reject,
            )
            for _ in range(args.n_envs)
        ])
    else:
        env = DummyVecEnv([
            make_env(
                data_dir,
                args.grid_size,
                enable_route_probe=route_probe_enabled,
                route_reference_csv=route_reference_csv,
                route_reward_weight=args.route_reward_weight,
                route_reward_reference=args.route_reward_reference,
                route_reward_clip=args.route_reward_clip,
                route_reward_mode=args.route_reward_mode,
                route_constraint_threshold=args.route_constraint_threshold,
                route_tail_threshold=args.route_tail_threshold,
                route_tail_weight=args.route_tail_weight,
                route_tail_lagrange_lr=args.route_tail_lagrange_lr,
                route_tail_lagrange_max=args.route_tail_lagrange_max,
                route_tail_curriculum_start=args.route_tail_curriculum_start,
                route_tail_curriculum_episodes=args.route_tail_curriculum_episodes,
                route_tail_cvar_quantile=args.route_tail_cvar_quantile,
                route_tail_history_size=args.route_tail_history_size,
                route_overflow_p99_threshold=args.route_overflow_p99_threshold,
                route_overflow_max_threshold=args.route_overflow_max_threshold,
                route_overflow_weight=args.route_overflow_weight,
                risk_probe_model=args.risk_probe_model,
                risk_probe_weight=args.risk_probe_weight,
                risk_probe_threshold=args.risk_probe_threshold,
                risk_probe_clip=args.risk_probe_clip,
                risk_probe_device=args.risk_probe_device,
                stress_probe_bundle=stress_probe_bundle,
                stress_probe_loads=stress_probe_loads,
                stress_probe_device=args.stress_probe_device,
                hpwl_reward_weight=args.hpwl_reward_weight,
                hpwl_mode=args.hpwl_mode,
                stress_reward_weight=args.stress_reward_weight,
                stress_reward_reference=args.stress_reward_reference,
                stress_reward_clip=args.stress_reward_clip,
                stress_balanced_std_lambda=args.stress_balanced_std_lambda,
                stress_high_recall_std_lambda=args.stress_high_recall_std_lambda,
                stress_high_recall_threshold=args.stress_high_recall_threshold,
                stress_high_recall_penalty_weight=args.stress_high_recall_penalty_weight,
                stress_high_recall_reject=args.stress_high_recall_reject,
            )
        ])
    eval_env = DummyVecEnv([
        make_env(
            data_dir,
            args.grid_size,
            enable_route_probe=route_probe_enabled,
            route_reference_csv=route_reference_csv,
            route_reward_weight=args.route_reward_weight,
            route_reward_reference=args.route_reward_reference,
            route_reward_clip=args.route_reward_clip,
            route_reward_mode=args.route_reward_mode,
            route_constraint_threshold=args.route_constraint_threshold,
            route_tail_threshold=args.route_tail_threshold,
            route_tail_weight=args.route_tail_weight,
            route_tail_lagrange_lr=args.route_tail_lagrange_lr,
            route_tail_lagrange_max=args.route_tail_lagrange_max,
            route_tail_curriculum_start=args.route_tail_curriculum_start,
            route_tail_curriculum_episodes=args.route_tail_curriculum_episodes,
            route_tail_cvar_quantile=args.route_tail_cvar_quantile,
            route_tail_history_size=args.route_tail_history_size,
            route_overflow_p99_threshold=args.route_overflow_p99_threshold,
            route_overflow_max_threshold=args.route_overflow_max_threshold,
            route_overflow_weight=args.route_overflow_weight,
            risk_probe_model=args.risk_probe_model,
            risk_probe_weight=args.risk_probe_weight,
            risk_probe_threshold=args.risk_probe_threshold,
            risk_probe_clip=args.risk_probe_clip,
            risk_probe_device=args.risk_probe_device,
            stress_probe_bundle=stress_probe_bundle,
            stress_probe_loads=stress_probe_loads,
            stress_probe_device=args.stress_probe_device,
            hpwl_reward_weight=args.hpwl_reward_weight,
            hpwl_mode=args.hpwl_mode,
            stress_reward_weight=args.stress_reward_weight,
            stress_reward_reference=args.stress_reward_reference,
            stress_reward_clip=args.stress_reward_clip,
            stress_balanced_std_lambda=args.stress_balanced_std_lambda,
            stress_high_recall_std_lambda=args.stress_high_recall_std_lambda,
            stress_high_recall_threshold=args.stress_high_recall_threshold,
            stress_high_recall_penalty_weight=args.stress_high_recall_penalty_weight,
            stress_high_recall_reject=args.stress_high_recall_reject,
        )
    ])

    policy_kwargs = dict(
        features_extractor_class=FPCFeatureExtractor,
        features_extractor_kwargs=dict(
            features_dim=256,
            gat_weights_path=gat_path,
            gat_variant=args.gat_variant,
            gat_hidden_dim=args.gat_hidden_dim,
            gat_hetero_layers=args.gat_hetero_layers,
            gat_hetero_structural_pools=args.gat_hetero_structural_pools,
            enable_gat=not args.disable_gat,
            data_dir=data_dir,
        ),
    )

    if args.resume:
        # --- Resume from checkpoint ---
        import torch.optim
        _orig_load = torch.optim.Optimizer.load_state_dict
        def _safe_load(self, state_dict, strict=True):
            try:
                _orig_load(self, state_dict)
            except (ValueError, RuntimeError):
                print("[RESUME] Optimizer state mismatch (expected from GAT unfreeze), skipping")
        torch.optim.Optimizer.load_state_dict = _safe_load

        model = MaskablePPO.load(
            args.resume, env=env,
            device=device,
            tensorboard_log=tensorboard_log,
            learning_rate=args.lr,
            custom_objects={"n_steps": args.n_steps, "batch_size": args.batch_size},
        )
        torch.optim.Optimizer.load_state_dict = _orig_load

        # Optionally unfreeze GAT and rebuild optimizer with differential lr.
        extractor = model.policy.features_extractor
        if not args.freeze_gat and hasattr(extractor, 'unfreeze_gat'):
            extractor.unfreeze_gat()
        gat_params = list(extractor.gat.parameters()) if extractor.use_gat else []
        gat_ids = set(id(p) for p in gat_params)
        other_params = [p for p in model.policy.parameters()
                       if id(p) not in gat_ids and p.requires_grad]
        optimizer_groups = [{"params": other_params, "lr": args.lr}]
        if gat_params and not args.freeze_gat:
            optimizer_groups.append({"params": gat_params, "lr": args.gat_lr})
        model.policy.optimizer = torch.optim.Adam(optimizer_groups, eps=1e-5)
        print(f"[RESUME] Loaded from {args.resume}")
        print(f"[RESUME] GAT freeze={args.freeze_gat}, policy lr={args.lr}, gat lr={args.gat_lr}")
    else:
        # --- Fresh training ---
        model = MaskablePPO(
            "MultiInputPolicy",
            env,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=10,
            gamma=0.995,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.05,
            vf_coef=0.5,
            max_grad_norm=0.5,
            tensorboard_log=tensorboard_log,
            verbose=1,
            seed=args.seed,
            device=device,
            policy_kwargs=policy_kwargs,
        )
        load_common_policy_weights(model, args.init_common_from, device, skip_action_head=args.init_skip_action_head)

    print(f"[TRAIN] Steps={args.total_timesteps}, Envs={args.n_envs}, Device={device}")
    print(f"[TRAIN] Logs -> {log_dir}")
    print(f"[TRAIN] Models -> {save_dir}")

    callback_list = [
        CheckpointCallback(
            save_freq=max(args.checkpoint_save_freq_steps // args.n_envs, 1),
            save_path=save_dir,
            name_prefix="fpc_v2"
        ),
        GATUnfreezeCallback(
            unfreeze_step=10**12 if args.freeze_gat else (0 if args.resume else args.gat_unfreeze_step),
            gat_lr=args.gat_lr,
        ),
        EntropyDecayCallback(
            initial_ent=0.05, final_ent=0.01,
            decay_steps=int(args.total_timesteps * 0.6)
        ),
        HpwlLoggerCallback(),
    ]
    if args.aux_bad_tail_weight > 0.0:
        callback_list.append(
            AuxBadTailCallback(
                weight=args.aux_bad_tail_weight,
                lr=args.aux_bad_tail_lr,
                batch_size=args.aux_bad_tail_batch_size,
                updates=args.aux_bad_tail_updates,
            )
        )
    if args.aux_quality_weight > 0.0 or args.encoder_anchor_weight > 0.0:
        callback_list.append(
            AuxPlacementQualityCallback(
                weight=args.aux_quality_weight,
                lr=args.aux_quality_lr,
                batch_size=args.aux_quality_batch_size,
                updates=args.aux_quality_updates,
                max_buffer=args.aux_quality_max_buffer,
                hpwl_scale=args.aux_quality_hpwl_scale,
                encoder_anchor_weight=args.encoder_anchor_weight,
            )
        )
    callbacks = CallbackList(callback_list)

    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=callbacks,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n[WARN] Interrupted")

    final = os.path.join(save_dir, "fpc_v2_final.zip")
    model.save(final)
    print(f"[DONE] Saved -> {final}")

    env.close()
    eval_env.close()


def evaluate(args):
    import torch.optim

    data_dir = str(Path(__file__).parent)
    device = args.device if args.device else get_device()
    stress_probe_bundle, stress_probe_loads = resolve_stress_probe_paths(args)
    route_reference_csv = resolve_route_reference_path(args)
    env = FPCPlacementEnv(
        data_dir=data_dir,
        grid_size=args.grid_size,
        enable_route_probe=bool(args.enable_route_probe or args.route_reward_weight > 0.0 or route_reference_csv or args.risk_probe_model or args.risk_probe_weight > 0.0),
        route_reference_csv=route_reference_csv,
        route_reward_weight=args.route_reward_weight,
        route_reward_reference=args.route_reward_reference,
        route_reward_clip=args.route_reward_clip,
        route_reward_mode=args.route_reward_mode,
        route_constraint_threshold=args.route_constraint_threshold,
        route_tail_threshold=args.route_tail_threshold,
        route_tail_weight=args.route_tail_weight,
        route_tail_lagrange_lr=args.route_tail_lagrange_lr,
        route_tail_lagrange_max=args.route_tail_lagrange_max,
        route_tail_curriculum_start=args.route_tail_curriculum_start,
        route_tail_curriculum_episodes=args.route_tail_curriculum_episodes,
        route_tail_cvar_quantile=args.route_tail_cvar_quantile,
        route_tail_history_size=args.route_tail_history_size,
        route_overflow_p99_threshold=args.route_overflow_p99_threshold,
        route_overflow_max_threshold=args.route_overflow_max_threshold,
        route_overflow_weight=args.route_overflow_weight,
        risk_probe_model=args.risk_probe_model,
        risk_probe_weight=args.risk_probe_weight,
        risk_probe_threshold=args.risk_probe_threshold,
        risk_probe_clip=args.risk_probe_clip,
        risk_probe_device=args.risk_probe_device,
        stress_probe_bundle=stress_probe_bundle,
        stress_probe_loads=stress_probe_loads,
        stress_probe_device=args.stress_probe_device,
        hpwl_reward_weight=args.hpwl_reward_weight,
        hpwl_mode=args.hpwl_mode,
        stress_reward_weight=args.stress_reward_weight,
        stress_reward_reference=args.stress_reward_reference,
        stress_reward_clip=args.stress_reward_clip,
        stress_balanced_std_lambda=args.stress_balanced_std_lambda,
        stress_high_recall_std_lambda=args.stress_high_recall_std_lambda,
        stress_high_recall_threshold=args.stress_high_recall_threshold,
        stress_high_recall_penalty_weight=args.stress_high_recall_penalty_weight,
        stress_high_recall_reject=args.stress_high_recall_reject,
    )
    _orig_load = torch.optim.Optimizer.load_state_dict
    def _safe_load(self, state_dict, strict=True):
        try:
            _orig_load(self, state_dict)
        except (ValueError, RuntimeError):
            print("[EVAL] Optimizer state mismatch, skipping optimizer restore")
    torch.optim.Optimizer.load_state_dict = _safe_load
    model = MaskablePPO.load(args.model_path, device=device)
    torch.optim.Optimizer.load_state_dict = _orig_load

    def _layout_hash() -> str:
        payload = sorted((name, int(pos[0]), int(pos[1])) for name, pos in env._placements.items())
        text = json.dumps(payload, separators=(",", ":"))
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]

    eval_modes = []
    if args.eval_mode in {"deterministic", "both"}:
        eval_modes.append(("deterministic", True, 1))
    if args.eval_mode in {"stochastic", "both"}:
        eval_modes.append(("stochastic", False, int(args.n_eval)))

    hpwls = []
    qualities = []
    route_scores = []
    route_bad_tails = []
    stress_scores = []
    eval_rows = []
    for eval_mode, deterministic_policy, eval_count in eval_modes:
        for ep in range(eval_count):
            eval_seed = int(args.eval_seed_base) + ep
            if not deterministic_policy:
                np.random.seed(eval_seed)
                torch.manual_seed(eval_seed)
            obs, _ = env.reset(seed=eval_seed)
            done = False
            while not done:
                masks = env.action_masks()
                action, _ = model.predict(obs, deterministic=deterministic_policy, action_masks=masks)
                obs, reward, done, _, info = env.step(action)
            if "hpwl" in info:
                layout_hash = _layout_hash()
                hpwls.append(info["hpwl"])
                qualities.append(info.get("placement_quality"))
                if "route_score" in info:
                    route_scores.append(info["route_score"])
                if "route_bad_tail_score" in info:
                    route_bad_tails.append(info["route_bad_tail_score"])
                if "stress_score_v2" in info:
                    stress_scores.append(info["stress_score_v2"])
                msg = (
                    f"{eval_mode} Ep {ep+1}: HPWL={info['hpwl']:.1f}, "
                    f"quality={info.get('placement_quality', float('nan')):.4f}, hash={layout_hash}"
                )
                if "route_score" in info:
                    msg += f", route_score={info['route_score']:.4f}"
                if "route_bad_tail_score" in info:
                    msg += f", bad_tail={info['route_bad_tail_score']:.4f}"
                if "risk_probe_bad_tail_pred_bounded" in info:
                    msg += f", risk_pred={info['risk_probe_bad_tail_pred_bounded']:.4f}"
                if "stress_score_v2" in info:
                    msg += f", stress_score_v2={info['stress_score_v2']:.4f}"
                if "stress_high_recall_score_v3hb" in info:
                    msg += f", high_recall={info['stress_high_recall_score_v3hb']:.4f}, filtered={info.get('stress_high_recall_filtered_v3hb')}"
                if "stress_probe_error" in info:
                    msg += f", stress_probe_error={info['stress_probe_error']}"
                print(msg)
                eval_rows.append(
                    {
                    "eval_mode": eval_mode,
                    "policy_deterministic": bool(deterministic_policy),
                    "eval_seed": eval_seed,
                    "layout_hash": layout_hash,
                    "episode": ep + 1,
                    "hpwl": info.get("hpwl", ""),
                    "hpwl_mode": info.get("hpwl_mode", ""),
                    "placement_quality": info.get("placement_quality", ""),
                    "hpwl_reward_proxy": info.get("hpwl_reward_proxy", ""),
                    "route_score": info.get("route_score", ""),
                    "route_score_version": info.get("route_score_version", ""),
                    "route_congestion_overflow": info.get("route_congestion_overflow", ""),
                    "route_capacity_deficit": info.get("route_capacity_deficit", ""),
                    "route_capacity_mean": info.get("route_capacity_mean", ""),
                    "route_capacity_p05": info.get("route_capacity_p05", ""),
                    "route_capacity_low_fraction": info.get("route_capacity_low_fraction", ""),
                    "route_bad_tail_score": info.get("route_bad_tail_score", ""),
                    "route_overflow_sum": info.get("route_overflow_sum", ""),
                    "route_overflow_p95": info.get("route_overflow_p95", ""),
                    "route_overflow_p99": info.get("route_overflow_p99", ""),
                    "route_overflow_max": info.get("route_overflow_max", ""),
                    "route_escape_penalty": info.get("route_escape_penalty", ""),
                    "route_escape_score": info.get("route_escape_score", ""),
                    "route_reward_mode": info.get("route_reward_mode", ""),
                    "route_constraint_threshold": info.get("route_constraint_threshold", ""),
                    "route_tail_threshold": info.get("route_tail_threshold", ""),
                    "route_tail_weight": info.get("route_tail_weight", ""),
                    "route_tail_effective_threshold": info.get("route_tail_effective_threshold", ""),
                    "route_tail_lagrange_multiplier": info.get("route_tail_lagrange_multiplier", ""),
                    "route_tail_history_count": info.get("route_tail_history_count", ""),
                    "route_tail_cvar_quantile": info.get("route_tail_cvar_quantile", ""),
                    "route_constraint_violation": info.get("route_constraint_violation", ""),
                    "route_bad_tail_violation": info.get("route_bad_tail_violation", ""),
                    "route_overflow_p99_threshold": info.get("route_overflow_p99_threshold", ""),
                    "route_overflow_max_threshold": info.get("route_overflow_max_threshold", ""),
                    "route_overflow_p99_violation": info.get("route_overflow_p99_violation", ""),
                    "route_overflow_max_violation": info.get("route_overflow_max_violation", ""),
                    "route_feasible": info.get("route_feasible", ""),
                    "route_reward_weight": info.get("route_reward_weight", ""),
                    "route_reward_adjustment": info.get("route_reward_adjustment", ""),
                    "route_probe_error": info.get("route_probe_error", ""),
                    "risk_probe_bad_tail_pred": info.get("risk_probe_bad_tail_pred", ""),
                    "risk_probe_bad_tail_pred_bounded": info.get("risk_probe_bad_tail_pred_bounded", ""),
                    "risk_probe_violation": info.get("risk_probe_violation", ""),
                    "risk_probe_weight": info.get("risk_probe_weight", ""),
                    "risk_probe_threshold": info.get("risk_probe_threshold", ""),
                    "risk_probe_reward_adjustment": info.get("risk_probe_reward_adjustment", ""),
                    "risk_probe_error": info.get("risk_probe_error", ""),
                    "stress_score_v2": info.get("stress_score_v2", ""),
                    "stress_risk_mean_v2": info.get("stress_risk_mean_v2", ""),
                    "stress_risk_cvar95_v2": info.get("stress_risk_cvar95_v2", ""),
                    "stress_risk_worst_v2": info.get("stress_risk_worst_v2", ""),
                    "stress_score_mean_v3hb": info.get("stress_score_mean_v3hb", ""),
                    "stress_score_std_v3hb": info.get("stress_score_std_v3hb", ""),
                    "stress_balanced_score_v3hb": info.get("stress_balanced_score_v3hb", ""),
                    "stress_high_recall_score_v3hb": info.get("stress_high_recall_score_v3hb", ""),
                    "stress_high_recall_threshold_v3hb": info.get("stress_high_recall_threshold_v3hb", ""),
                    "stress_high_recall_filtered_v3hb": info.get("stress_high_recall_filtered_v3hb", ""),
                    "stress_n_loads_evaluated": info.get("stress_n_loads_evaluated", ""),
                    "stress_inference_mode": info.get("stress_inference_mode", ""),
                    "stress_reward_weight": info.get("stress_reward_weight", ""),
                    "stress_reward_adjustment": info.get("stress_reward_adjustment", ""),
                    "stress_high_recall_reward_adjustment": info.get("stress_high_recall_reward_adjustment", ""),
                    "stress_probe_error": info.get("stress_probe_error", ""),
                    }
                )

    if hpwls:
        print(f"\nOverall Mean HPWL: {np.mean(hpwls):.1f} +/- {np.std(hpwls):.1f}")
        print(f"Overall Best HPWL: {np.min(hpwls):.1f}")
        valid_qualities = [value for value in qualities if value is not None]
        if valid_qualities:
            print(f"Mean placement_quality: {np.mean(valid_qualities):.4f} +/- {np.std(valid_qualities):.4f}")
        if route_scores:
            print(f"Mean route_score: {np.mean(route_scores):.4f} +/- {np.std(route_scores):.4f}")
            if len(route_scores) >= 2 and np.std(hpwls) > 0 and np.std(route_scores) > 0:
                print(f"HPWL/route_score corr: {np.corrcoef(hpwls[-len(route_scores):], route_scores)[0, 1]:.4f}")
        if route_bad_tails:
            print(f"Mean bad_tail_score: {np.mean(route_bad_tails):.4f} +/- {np.std(route_bad_tails):.4f}")
        if stress_scores:
            print(f"Mean stress_score_v2: {np.mean(stress_scores):.4f} +/- {np.std(stress_scores):.4f}")
            if len(stress_scores) >= 2 and np.std(hpwls) > 0 and np.std(stress_scores) > 0:
                print(f"HPWL/stress_score_v2 corr: {np.corrcoef(hpwls[-len(stress_scores):], stress_scores)[0, 1]:.4f}")
        for eval_mode in sorted({str(row.get("eval_mode", "")) for row in eval_rows}):
            rows = [row for row in eval_rows if row.get("eval_mode") == eval_mode]
            mode_hpwls = [float(row["hpwl"]) for row in rows if row.get("hpwl") not in ("", None)]
            mode_routes = [float(row["route_score"]) for row in rows if row.get("route_score") not in ("", None)]
            mode_tails = [float(row["route_bad_tail_score"]) for row in rows if row.get("route_bad_tail_score") not in ("", None)]
            hashes = {row.get("layout_hash", "") for row in rows if row.get("layout_hash", "")}
            if mode_hpwls:
                print(
                    f"[{eval_mode}] episodes={len(mode_hpwls)}, unique_layouts={len(hashes)}, "
                    f"mean_hpwl={np.mean(mode_hpwls):.1f}, best_hpwl={np.min(mode_hpwls):.1f}"
                )
            if mode_routes:
                print(f"[{eval_mode}] mean_route_score={np.mean(mode_routes):.4f}")
            if mode_tails:
                print(f"[{eval_mode}] mean_bad_tail_score={np.mean(mode_tails):.4f}")
        if args.eval_out:
            out_path = Path(args.eval_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "eval_mode",
                        "policy_deterministic",
                        "eval_seed",
                        "layout_hash",
                        "episode",
                        "hpwl",
                        "hpwl_mode",
                        "placement_quality",
                        "hpwl_reward_proxy",
                        "route_score",
                        "route_score_version",
                        "route_congestion_overflow",
                        "route_capacity_deficit",
                        "route_capacity_mean",
                        "route_capacity_p05",
                        "route_capacity_low_fraction",
                        "route_bad_tail_score",
                        "route_overflow_sum",
                        "route_overflow_p95",
                        "route_overflow_p99",
                        "route_overflow_max",
                        "route_escape_penalty",
                        "route_escape_score",
                        "route_reward_mode",
                        "route_constraint_threshold",
                        "route_tail_threshold",
                        "route_tail_weight",
                        "route_tail_effective_threshold",
                        "route_tail_lagrange_multiplier",
                        "route_tail_history_count",
                        "route_tail_cvar_quantile",
                        "route_constraint_violation",
                        "route_bad_tail_violation",
                        "route_overflow_p99_threshold",
                        "route_overflow_max_threshold",
                        "route_overflow_p99_violation",
                        "route_overflow_max_violation",
                        "route_feasible",
                        "route_reward_weight",
                        "route_reward_adjustment",
                        "route_probe_error",
                        "risk_probe_bad_tail_pred",
                        "risk_probe_bad_tail_pred_bounded",
                        "risk_probe_violation",
                        "risk_probe_weight",
                        "risk_probe_threshold",
                        "risk_probe_reward_adjustment",
                        "risk_probe_error",
                        "stress_score_v2",
                        "stress_risk_mean_v2",
                        "stress_risk_cvar95_v2",
                        "stress_risk_worst_v2",
                        "stress_score_mean_v3hb",
                        "stress_score_std_v3hb",
                        "stress_balanced_score_v3hb",
                        "stress_high_recall_score_v3hb",
                        "stress_high_recall_threshold_v3hb",
                        "stress_high_recall_filtered_v3hb",
                        "stress_n_loads_evaluated",
                        "stress_inference_mode",
                        "stress_reward_weight",
                        "stress_reward_adjustment",
                        "stress_high_recall_reward_adjustment",
                        "stress_probe_error",
                    ],
                )
                writer.writeheader()
                writer.writerows(eval_rows)
            print(f"Saved eval probe CSV: {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="FPC PPO Training v2")
    sub = p.add_subparsers(dest="cmd")

    t = sub.add_parser("train")
    t.add_argument("--total-timesteps", type=int, default=500000)
    t.add_argument("--grid-size", type=int, default=40)
    t.add_argument("--n-envs", type=int, default=4)
    t.add_argument("--n-steps", type=int, default=4096)
    t.add_argument("--batch-size", type=int, default=128)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--gat-unfreeze-step", type=int, default=50000)
    t.add_argument("--gat-lr", type=float, default=1e-5, help="Learning rate for trainable GAT parameters.")
    t.add_argument(
        "--gat-variant",
        type=str,
        default="legacy",
        choices=["legacy", "route_v2", "physical_hetero", "physical_hetero_v2"],
        help="Which pretrained encoder family to use.",
    )
    t.add_argument("--gat-hidden-dim", type=int, default=64, help="Hidden dimension for route_v2/physical_hetero GAT encoders.")
    t.add_argument("--gat-hetero-layers", type=int, default=2, help="Message-passing layers for physical_hetero GAT encoders.")
    t.add_argument(
        "--gat-hetero-structural-pools",
        action="store_true",
        help="For physical_hetero, append placed-component and region-risk pooled embeddings. Implied by physical_hetero_v2.",
    )
    t.add_argument("--gat-weights-path", type=str, default="", help="Optional pretrained GAT/route backbone weights. Empty uses random init unless legacy default exists.")
    t.add_argument("--disable-gat", action="store_true", help="Disable the GAT branch entirely.")
    t.add_argument("--freeze-gat", action="store_true", help="Keep a loaded GAT branch frozen for the entire run.")
    t.add_argument("--log-dir", type=str, default="./fpc_rl_logs")
    t.add_argument("--save-dir", type=str, default="./fpc_rl_models")
    t.add_argument("--device", type=str, default=None, help="cpu or cuda")
    t.add_argument("--resume", type=str, default=None, help="Path to checkpoint .zip to resume from")
    t.add_argument("--init-common-from", type=str, default="", help="Partially initialize matching policy tensors from another PPO .zip.")
    t.add_argument("--init-skip-action-head", action="store_true", help="Skip action_net tensors when using --init-common-from.")
    t.add_argument("--disable-tensorboard", action="store_true", help="Disable TensorBoard logging for path-sensitive smoke runs.")
    t.add_argument("--enable-stress-probe", action="store_true", help="Log stress_score_v2 at episode end without changing reward.")
    t.add_argument("--stress-probe-bundle", type=str, default="", help="Stress surrogate model/bundle directory for logging probe.")
    t.add_argument("--stress-probe-loads", type=str, default="", help="Load case CSV for stress probe.")
    t.add_argument("--stress-probe-device", type=str, default="cpu", help="Device for stress probe inference.")
    t.add_argument("--enable-route-probe", action="store_true", help="Log direct route_score at episode end without using a surrogate.")
    t.add_argument("--route-reference-csv", type=str, default="", help="Reference CSV used to percentile-normalize direct routability metrics.")
    t.add_argument("--route-reward-weight", type=float, default=0.0, help="Optional terminal direct-route penalty weight.")
    t.add_argument("--route-reward-reference", type=float, default=0.5, help="Reference score for normalizing route reward penalty.")
    t.add_argument("--route-reward-clip", type=float, default=2.0, help="Clip normalized route penalty before applying weight.")
    route_reward_modes = [
        "constraint",
        "constraint_gated",
        "weighted",
        "tail_hard",
        "tail_lagrangian",
        "tail_lagrangian_hard",
        "tail_curriculum",
        "tail_cvar",
    ]
    t.add_argument("--route-reward-mode", type=str, default="constraint", choices=route_reward_modes, help="Terminal direct-route reward mode.")
    t.add_argument("--route-constraint-threshold", type=float, default=0.60, help="Constraint threshold for route_score_v3.")
    t.add_argument("--route-tail-threshold", type=float, default=0.70, help="Constraint threshold for route bad_tail_score.")
    t.add_argument("--route-tail-weight", type=float, default=1.0, help="Multiplier for bad-tail constraint violation.")
    t.add_argument("--route-tail-lagrange-lr", type=float, default=0.05, help="Online multiplier learning rate for tail_lagrangian mode.")
    t.add_argument("--route-tail-lagrange-max", type=float, default=6.0, help="Maximum online multiplier for tail_lagrangian mode.")
    t.add_argument("--route-tail-curriculum-start", type=float, default=None, help="Initial relaxed bad-tail threshold for tail_curriculum mode.")
    t.add_argument("--route-tail-curriculum-episodes", type=int, default=2000, help="Episodes over which tail_curriculum reaches route-tail-threshold.")
    t.add_argument("--route-tail-cvar-quantile", type=float, default=0.80, help="Rolling quantile used by tail_cvar mode.")
    t.add_argument("--route-tail-history-size", type=int, default=256, help="Rolling tail-score history used by adaptive tail modes.")
    t.add_argument("--route-overflow-p99-threshold", type=float, default=0.0, help="Optional p99 overflow feasibility threshold; 0 disables.")
    t.add_argument("--route-overflow-max-threshold", type=float, default=0.0, help="Optional max overflow feasibility threshold; 0 disables.")
    t.add_argument("--route-overflow-weight", type=float, default=1.0, help="Multiplier for overflow constraint violations.")
    t.add_argument("--risk-probe-model", type=str, default="", help="Frozen bad-tail GNN checkpoint used as a terminal risk critic.")
    t.add_argument("--risk-probe-weight", type=float, default=0.0, help="Optional terminal penalty weight from the frozen risk critic.")
    t.add_argument("--risk-probe-threshold", type=float, default=0.86, help="Bad-tail prediction threshold for risk critic penalty.")
    t.add_argument("--risk-probe-clip", type=float, default=3.0, help="Clip normalized risk critic penalty before applying weight.")
    t.add_argument("--risk-probe-device", type=str, default="cpu", help="Device for frozen risk critic inference.")
    t.add_argument("--aux-bad-tail-weight", type=float, default=0.0, help="Auxiliary supervised bad-tail loss weight on terminal layouts.")
    t.add_argument("--aux-bad-tail-lr", type=float, default=1e-4, help="Learning rate for auxiliary bad-tail optimizer.")
    t.add_argument("--aux-bad-tail-batch-size", type=int, default=64, help="Batch size for auxiliary bad-tail updates.")
    t.add_argument("--aux-bad-tail-updates", type=int, default=2, help="Auxiliary bad-tail gradient updates per PPO rollout.")
    t.add_argument("--aux-quality-weight", type=float, default=0.0, help="Auxiliary HPWL/route/bad-tail supervised loss weight on terminal layouts.")
    t.add_argument("--aux-quality-lr", type=float, default=3e-5, help="Learning rate for auxiliary placement-quality optimizer.")
    t.add_argument("--aux-quality-batch-size", type=int, default=64, help="Batch size for auxiliary placement-quality updates.")
    t.add_argument("--aux-quality-updates", type=int, default=1, help="Auxiliary placement-quality gradient updates per PPO rollout.")
    t.add_argument("--aux-quality-max-buffer", type=int, default=1024, help="Terminal layout replay buffer size for auxiliary placement-quality updates.")
    t.add_argument("--aux-quality-hpwl-scale", type=float, default=2000.0, help="Scale used to normalize HPWL target in auxiliary placement-quality loss.")
    t.add_argument("--encoder-anchor-weight", type=float, default=0.0, help="L2 anchor regularization weight to keep the GAT encoder near its pretrained state.")
    t.add_argument("--hpwl-reward-weight", type=float, default=1.0, help="Weight for dense/final HPWL reward terms.")
    t.add_argument("--hpwl-mode", type=str, default="legacy", choices=["legacy", "pin"], help="HPWL target: legacy component-anchor or parsed pin-aware.")
    t.add_argument("--stress-reward-weight", type=float, default=0.0, help="Optional terminal stress penalty weight. Default 0 keeps reward unchanged.")
    t.add_argument("--stress-reward-reference", type=float, default=3.5, help="Reference score for normalizing stress reward penalty.")
    t.add_argument("--stress-reward-clip", type=float, default=1.0, help="Clip normalized stress penalty before applying weight.")
    t.add_argument("--stress-balanced-std-lambda", type=float, default=-0.5, help="V3H-B balanced scorer lambda: mean + lambda * std.")
    t.add_argument("--stress-high-recall-std-lambda", type=float, default=2.05, help="V3H-B high-recall scorer lambda: mean + lambda * std.")
    t.add_argument("--stress-high-recall-threshold", type=float, default=None, help="High-recall filter threshold for terminal penalty diagnostics.")
    t.add_argument("--stress-high-recall-penalty-weight", type=float, default=0.0, help="Extra terminal penalty when high-recall score crosses threshold.")
    t.add_argument("--stress-high-recall-reject", action="store_true", help="Mark high-recall filtered terminal layouts as rejected in info.")
    t.add_argument("--checkpoint-save-freq-steps", type=int, default=10000, help="Checkpoint save frequency in environment steps before dividing by n_envs.")

    e = sub.add_parser("eval")
    e.add_argument("--model-path", type=str, required=True)
    e.add_argument("--grid-size", type=int, default=40)
    e.add_argument("--n-eval", type=int, default=10)
    e.add_argument("--eval-mode", type=str, default="both", choices=["deterministic", "stochastic", "both"], help="Run one deterministic rollout, stochastic rollouts, or both.")
    e.add_argument("--eval-seed-base", type=int, default=10000, help="Base seed for eval rollouts and stochastic action sampling.")
    e.add_argument("--device", type=str, default=None, help="cpu or cuda")
    e.add_argument("--enable-stress-probe", action="store_true", help="Log stress_score_v2 at episode end without changing reward.")
    e.add_argument("--stress-probe-bundle", type=str, default="", help="Stress surrogate model/bundle directory for logging probe.")
    e.add_argument("--stress-probe-loads", type=str, default="", help="Load case CSV for stress probe.")
    e.add_argument("--stress-probe-device", type=str, default="cpu", help="Device for stress probe inference.")
    e.add_argument("--enable-route-probe", action="store_true", help="Log direct route_score at episode end without using a surrogate.")
    e.add_argument("--route-reference-csv", type=str, default="", help="Reference CSV used to percentile-normalize direct routability metrics.")
    e.add_argument("--route-reward-weight", type=float, default=0.0, help="Optional terminal direct-route penalty weight for diagnostics.")
    e.add_argument("--route-reward-reference", type=float, default=0.5, help="Reference score for normalizing route reward penalty.")
    e.add_argument("--route-reward-clip", type=float, default=2.0, help="Clip normalized route penalty before applying weight.")
    e.add_argument("--route-reward-mode", type=str, default="constraint", choices=route_reward_modes, help="Terminal direct-route reward mode.")
    e.add_argument("--route-constraint-threshold", type=float, default=0.60, help="Constraint threshold for route_score_v3.")
    e.add_argument("--route-tail-threshold", type=float, default=0.70, help="Constraint threshold for route bad_tail_score.")
    e.add_argument("--route-tail-weight", type=float, default=1.0, help="Multiplier for bad-tail constraint violation.")
    e.add_argument("--route-tail-lagrange-lr", type=float, default=0.05, help="Online multiplier learning rate for tail_lagrangian mode.")
    e.add_argument("--route-tail-lagrange-max", type=float, default=6.0, help="Maximum online multiplier for tail_lagrangian mode.")
    e.add_argument("--route-tail-curriculum-start", type=float, default=None, help="Initial relaxed bad-tail threshold for tail_curriculum mode.")
    e.add_argument("--route-tail-curriculum-episodes", type=int, default=2000, help="Episodes over which tail_curriculum reaches route-tail-threshold.")
    e.add_argument("--route-tail-cvar-quantile", type=float, default=0.80, help="Rolling quantile used by tail_cvar mode.")
    e.add_argument("--route-tail-history-size", type=int, default=256, help="Rolling tail-score history used by adaptive tail modes.")
    e.add_argument("--route-overflow-p99-threshold", type=float, default=0.0, help="Optional p99 overflow feasibility threshold; 0 disables.")
    e.add_argument("--route-overflow-max-threshold", type=float, default=0.0, help="Optional max overflow feasibility threshold; 0 disables.")
    e.add_argument("--route-overflow-weight", type=float, default=1.0, help="Multiplier for overflow constraint violations.")
    e.add_argument("--risk-probe-model", type=str, default="", help="Frozen bad-tail GNN checkpoint used as a terminal risk critic.")
    e.add_argument("--risk-probe-weight", type=float, default=0.0, help="Optional terminal penalty weight from the frozen risk critic.")
    e.add_argument("--risk-probe-threshold", type=float, default=0.86, help="Bad-tail prediction threshold for risk critic penalty.")
    e.add_argument("--risk-probe-clip", type=float, default=3.0, help="Clip normalized risk critic penalty before applying weight.")
    e.add_argument("--risk-probe-device", type=str, default="cpu", help="Device for frozen risk critic inference.")
    e.add_argument("--hpwl-reward-weight", type=float, default=1.0, help="Weight for dense/final HPWL reward terms.")
    e.add_argument("--hpwl-mode", type=str, default="legacy", choices=["legacy", "pin"], help="HPWL target: legacy component-anchor or parsed pin-aware.")
    e.add_argument("--stress-reward-weight", type=float, default=0.0, help="Optional terminal stress penalty weight for experiment diagnostics.")
    e.add_argument("--stress-reward-reference", type=float, default=3.5, help="Reference score for normalizing stress reward penalty.")
    e.add_argument("--stress-reward-clip", type=float, default=1.0, help="Clip normalized stress penalty before applying weight.")
    e.add_argument("--stress-balanced-std-lambda", type=float, default=-0.5, help="V3H-B balanced scorer lambda: mean + lambda * std.")
    e.add_argument("--stress-high-recall-std-lambda", type=float, default=2.05, help="V3H-B high-recall scorer lambda: mean + lambda * std.")
    e.add_argument("--stress-high-recall-threshold", type=float, default=None, help="High-recall filter threshold for diagnostics.")
    e.add_argument("--stress-high-recall-penalty-weight", type=float, default=0.0, help="Extra terminal penalty when high-recall score crosses threshold.")
    e.add_argument("--stress-high-recall-reject", action="store_true", help="Mark high-recall filtered terminal layouts as rejected in info.")
    e.add_argument("--eval-out", type=str, default="", help="Optional CSV output for HPWL/quality/stress probe metrics.")

    args = p.parse_args()
    if args.cmd == "train":
        train(args)
    elif args.cmd == "eval":
        evaluate(args)
    else:
        p.print_help()
