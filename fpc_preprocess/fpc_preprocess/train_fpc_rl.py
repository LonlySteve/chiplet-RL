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
from gnn_encoder import GNNEncoder, RouteAwareGNNEncoder
from rl_stress_probe import DEFAULT_RISK_LABEL_V2_BUNDLE, DEFAULT_RISK_LABEL_V2_LOADS
from routability_metrics import build_route_static_feature_table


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
    """

    def __init__(self, observation_space, features_dim=256,
                 gat_weights_path=None, gat_variant="legacy",
                 enable_gat=True, data_dir=None):
        super().__init__(observation_space, features_dim)

        self.gat_variant = str(gat_variant or "legacy").strip().lower()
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
                self.gat = RouteAwareGNNEncoder(input_dim=14, hidden_dim=64, num_heads=4, dropout=0.15)
            else:
                self.gat = GNNEncoder(input_dim=6, hidden_dim=64, embedding_dim=128, num_heads=4)
            self._init_graph_data_v2(data_dir or str(Path(__file__).parent))
            gat_dim = int(getattr(self.gat, "embedding_dim", 128))
            self.gat_frozen = False

            if gat_weights_path and Path(gat_weights_path).exists():
                state = torch.load(gat_weights_path, map_location="cpu", weights_only=True)
                strict = self.gat_variant != "route_v2"
                incompatible = self.gat.load_state_dict(state, strict=strict)
                self.gat.eval()
                for p in self.gat.parameters():
                    p.requires_grad = False
                self.gat_frozen = True
                if strict:
                    print(f"[GAT] Loaded pretrained {self.gat_variant} weights (frozen), edges={self.edge_index.shape[1]}")
                else:
                    print(
                        f"[GAT] Loaded route-aware backbone (frozen), "
                        f"missing={len(incompatible.missing_keys)} unexpected={len(incompatible.unexpected_keys)}, "
                        f"edges={self.edge_index.shape[1]}"
                    )
            else:
                self.gat.train()
                print(f"[GAT] Using random-init {self.gat_variant} encoder, edges={self.edge_index.shape[1]}")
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

    def _sample_map_at_positions(self, map_tensor, positions):
        B, _, G, _ = map_tensor.shape
        x = positions[..., 0]
        y = positions[..., 1]
        col = torch.clamp(torch.round(x * G - 0.5).long(), 0, G - 1)
        row = torch.clamp(torch.round(y * G - 0.5).long(), 0, G - 1)
        batch = torch.arange(B, device=positions.device).view(B, 1).expand_as(row)
        sampled = map_tensor[batch, 0, row, col]
        placed_mask = (positions.abs().sum(dim=-1) > 1e-8).float()
        return sampled * placed_mask

    def _gat_forward_v2(self, observations, positions):
        B, N, _ = positions.shape
        device = positions.device

        static = self.static_feats.unsqueeze(0).expand(B, -1, -1)
        if self.gat_variant == "route_v2":
            boundary_vals = self._sample_map_at_positions(observations["boundary_dist"], positions).unsqueeze(-1)
            density_max = F.max_pool2d(observations["density_map"], kernel_size=5, stride=1, padding=2)
            density_vals = self._sample_map_at_positions(density_max, positions).unsqueeze(-1)
            x = torch.cat(
                [
                    positions,
                    static[..., :4],
                    boundary_vals,
                    density_vals,
                    static[..., 4:],
                ],
                dim=-1,
            )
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

    def __init__(self, unfreeze_step=50000, verbose=1):
        super().__init__(verbose)
        self.unfreeze_step = unfreeze_step
        self.unfrozen = False

    def _on_step(self):
        if not self.unfrozen and self.num_timesteps >= self.unfreeze_step:
            extractor = self.model.policy.features_extractor
            if hasattr(extractor, 'unfreeze_gat'):
                extractor.unfreeze_gat()

                # Rebuild optimizer with differential learning rate
                gat_params = list(extractor.gat.parameters())
                gat_ids = set(id(p) for p in gat_params)
                other_params = [p for p in self.model.policy.parameters()
                               if id(p) not in gat_ids and p.requires_grad]

                new_optimizer = torch.optim.Adam([
                    {"params": other_params, "lr": self.model.learning_rate},
                    {"params": gat_params, "lr": 1e-5},  # GAT: 30x slower
                ], eps=1e-5)
                self.model.policy.optimizer = new_optimizer

                if self.verbose:
                    print(f"[Callback] GAT unfrozen at step {self.num_timesteps}, "
                          f"GAT lr=1e-5, Policy lr={self.model.learning_rate}")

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
        self._route_reward_adjustment_buffer = []
        self._route_error_count = 0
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
            if "route_reward_adjustment" in info:
                self._route_reward_adjustment_buffer.append(info["route_reward_adjustment"])
            if "route_probe_error" in info:
                self._route_error_count += 1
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
            if self._route_error_count:
                self.logger.record("custom/route_probe_error_count", self._route_error_count)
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
            self._route_reward_adjustment_buffer.clear()
            self._route_error_count = 0
            self._stress_score_buffer.clear()
            self._stress_high_recall_buffer.clear()
            self._stress_filtered_count = 0
            self._stress_reward_adjustment_buffer.clear()
            self._stress_error_count = 0

        return True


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
    stress_probe_bundle=None,
    stress_probe_loads=None,
    stress_probe_device="cpu",
    hpwl_reward_weight=1.0,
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
            stress_probe_bundle=stress_probe_bundle,
            stress_probe_loads=stress_probe_loads,
            stress_probe_device=stress_probe_device,
            hpwl_reward_weight=hpwl_reward_weight,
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
    default_path = Path(__file__).parent / "stress_pipeline_v3_reliability" / "routability_dataset_v2_ruleaware" / "sample_index.csv"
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
    route_probe_enabled = bool(args.enable_route_probe or args.route_reward_weight > 0.0 or route_reference_csv)
    if route_probe_enabled:
        mode = "reward + logging" if args.route_reward_weight > 0 else "logging only"
        print(f"[ROUTE PROBE] Enabled ({mode})")
        print(f"[ROUTE PROBE] Reference -> {route_reference_csv}")
        print(f"[ROUTE PROBE] Weight/reference/clip -> {args.route_reward_weight}/{args.route_reward_reference}/{args.route_reward_clip}")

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
                stress_probe_bundle=stress_probe_bundle,
                stress_probe_loads=stress_probe_loads,
                stress_probe_device=args.stress_probe_device,
                hpwl_reward_weight=args.hpwl_reward_weight,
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
                stress_probe_bundle=stress_probe_bundle,
                stress_probe_loads=stress_probe_loads,
                stress_probe_device=args.stress_probe_device,
                hpwl_reward_weight=args.hpwl_reward_weight,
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
            stress_probe_bundle=stress_probe_bundle,
            stress_probe_loads=stress_probe_loads,
            stress_probe_device=args.stress_probe_device,
            hpwl_reward_weight=args.hpwl_reward_weight,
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

        # Immediately unfreeze GAT and rebuild optimizer with differential lr
        extractor = model.policy.features_extractor
        if hasattr(extractor, 'unfreeze_gat'):
            extractor.unfreeze_gat()
        gat_params = list(extractor.gat.parameters()) if extractor.use_gat else []
        gat_ids = set(id(p) for p in gat_params)
        other_params = [p for p in model.policy.parameters()
                       if id(p) not in gat_ids and p.requires_grad]
        model.policy.optimizer = torch.optim.Adam([
            {"params": other_params, "lr": args.lr},
            {"params": gat_params, "lr": 1e-5},
        ], eps=1e-5)
        print(f"[RESUME] Loaded from {args.resume}")
        print(f"[RESUME] GAT unfrozen, differential lr: policy={args.lr}, GAT=1e-5")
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

    print(f"[TRAIN] Steps={args.total_timesteps}, Envs={args.n_envs}, Device={device}")
    print(f"[TRAIN] Logs -> {log_dir}")
    print(f"[TRAIN] Models -> {save_dir}")

    callbacks = CallbackList([
        CheckpointCallback(
            save_freq=max(args.checkpoint_save_freq_steps // args.n_envs, 1),
            save_path=save_dir,
            name_prefix="fpc_v2"
        ),
        GATUnfreezeCallback(unfreeze_step=0 if args.resume else args.gat_unfreeze_step),
        EntropyDecayCallback(
            initial_ent=0.05, final_ent=0.01,
            decay_steps=int(args.total_timesteps * 0.6)
        ),
        HpwlLoggerCallback(),
    ])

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
        enable_route_probe=bool(args.enable_route_probe or args.route_reward_weight > 0.0 or route_reference_csv),
        route_reference_csv=route_reference_csv,
        route_reward_weight=args.route_reward_weight,
        route_reward_reference=args.route_reward_reference,
        route_reward_clip=args.route_reward_clip,
        stress_probe_bundle=stress_probe_bundle,
        stress_probe_loads=stress_probe_loads,
        stress_probe_device=args.stress_probe_device,
        hpwl_reward_weight=args.hpwl_reward_weight,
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

    hpwls = []
    qualities = []
    route_scores = []
    stress_scores = []
    eval_rows = []
    for ep in range(args.n_eval):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            masks = env.action_masks()
            action, _ = model.predict(obs, deterministic=True, action_masks=masks)
            obs, reward, done, _, info = env.step(action)
        if "hpwl" in info:
            hpwls.append(info["hpwl"])
            qualities.append(info.get("placement_quality"))
            if "route_score" in info:
                route_scores.append(info["route_score"])
            if "stress_score_v2" in info:
                stress_scores.append(info["stress_score_v2"])
            msg = f"Ep {ep+1}: HPWL={info['hpwl']:.1f}, quality={info.get('placement_quality', float('nan')):.4f}"
            if "route_score" in info:
                msg += f", route_score={info['route_score']:.4f}"
            if "stress_score_v2" in info:
                msg += f", stress_score_v2={info['stress_score_v2']:.4f}"
            if "stress_high_recall_score_v3hb" in info:
                msg += f", high_recall={info['stress_high_recall_score_v3hb']:.4f}, filtered={info.get('stress_high_recall_filtered_v3hb')}"
            if "stress_probe_error" in info:
                msg += f", stress_probe_error={info['stress_probe_error']}"
            print(msg)
            eval_rows.append(
                {
                    "episode": ep + 1,
                    "hpwl": info.get("hpwl", ""),
                    "placement_quality": info.get("placement_quality", ""),
                    "hpwl_reward_proxy": info.get("hpwl_reward_proxy", ""),
                    "route_score": info.get("route_score", ""),
                    "route_overflow_sum": info.get("route_overflow_sum", ""),
                    "route_overflow_p95": info.get("route_overflow_p95", ""),
                    "route_overflow_max": info.get("route_overflow_max", ""),
                    "route_escape_penalty": info.get("route_escape_penalty", ""),
                    "route_reward_weight": info.get("route_reward_weight", ""),
                    "route_reward_adjustment": info.get("route_reward_adjustment", ""),
                    "route_probe_error": info.get("route_probe_error", ""),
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
        print(f"\nMean HPWL: {np.mean(hpwls):.1f} +/- {np.std(hpwls):.1f}")
        print(f"Best HPWL: {np.min(hpwls):.1f}")
        valid_qualities = [value for value in qualities if value is not None]
        if valid_qualities:
            print(f"Mean placement_quality: {np.mean(valid_qualities):.4f} +/- {np.std(valid_qualities):.4f}")
        if route_scores:
            print(f"Mean route_score: {np.mean(route_scores):.4f} +/- {np.std(route_scores):.4f}")
            if len(route_scores) >= 2 and np.std(hpwls) > 0 and np.std(route_scores) > 0:
                print(f"HPWL/route_score corr: {np.corrcoef(hpwls[-len(route_scores):], route_scores)[0, 1]:.4f}")
        if stress_scores:
            print(f"Mean stress_score_v2: {np.mean(stress_scores):.4f} +/- {np.std(stress_scores):.4f}")
            if len(stress_scores) >= 2 and np.std(hpwls) > 0 and np.std(stress_scores) > 0:
                print(f"HPWL/stress_score_v2 corr: {np.corrcoef(hpwls[-len(stress_scores):], stress_scores)[0, 1]:.4f}")
        if args.eval_out:
            out_path = Path(args.eval_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "episode",
                        "hpwl",
                        "placement_quality",
                        "hpwl_reward_proxy",
                        "route_score",
                        "route_overflow_sum",
                        "route_overflow_p95",
                        "route_overflow_max",
                        "route_escape_penalty",
                        "route_reward_weight",
                        "route_reward_adjustment",
                        "route_probe_error",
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
    t.add_argument("--gat-variant", type=str, default="legacy", choices=["legacy", "route_v2"], help="Which pretrained encoder family to use.")
    t.add_argument("--gat-weights-path", type=str, default="", help="Optional pretrained GAT/route backbone weights. Empty uses random init unless legacy default exists.")
    t.add_argument("--disable-gat", action="store_true", help="Disable the GAT branch entirely.")
    t.add_argument("--log-dir", type=str, default="./fpc_rl_logs")
    t.add_argument("--save-dir", type=str, default="./fpc_rl_models")
    t.add_argument("--device", type=str, default=None, help="cpu or cuda")
    t.add_argument("--resume", type=str, default=None, help="Path to checkpoint .zip to resume from")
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
    t.add_argument("--hpwl-reward-weight", type=float, default=1.0, help="Weight for dense/final HPWL reward terms.")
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
    e.add_argument("--hpwl-reward-weight", type=float, default=1.0, help="Weight for dense/final HPWL reward terms.")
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
