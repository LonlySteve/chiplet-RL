"""
train_fpc_rl.py - PPO Training with MaskablePPO + GAT Feature Extractor

Fixes applied:
- Bug2: Uses sb3-contrib MaskablePPO (not vanilla PPO)
- Bug4: gamma=1.0 (sparse reward requires no discounting)
- Bug6: Custom FPCFeatureExtractor with pretrained GAT encoder
"""

import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sb3_contrib import MaskablePPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))
from fpc_env import FPCPlacementEnv
from gnn_encoder import GNNEncoder


# ================================================================== #
#  Custom Feature Extractor: CNN + GAT + Component Features
# ================================================================== #
class FPCFeatureExtractor(BaseFeaturesExtractor):
    """
    Multi-branch feature extractor for FPC placement:
      CNN branch  → spatial features from density_map + canvas_mask
      GAT branch  → graph embedding from pretrained encoder (frozen)
      Comp branch → current component features
    """

    def __init__(self, observation_space, features_dim=256,
                 gat_weights_path=None, data_dir=None):
        super().__init__(observation_space, features_dim)

        G = observation_space["density_map"].shape[1]  # 40

        # ---------- CNN branch ----------
        self.cnn = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),  # G/2
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),  # G/4
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),                  # 1024
        )
        cnn_dim = 64 * 4 * 4

        # ---------- GAT branch (frozen) ----------
        self.use_gat = gat_weights_path is not None and Path(gat_weights_path).exists()
        gat_dim = 0

        if self.use_gat:
            self.gat = GNNEncoder(input_dim=6, hidden_dim=64,
                                  embedding_dim=128, num_heads=4)
            state = torch.load(gat_weights_path, map_location="cpu")
            self.gat.load_state_dict(state)
            self.gat.eval()
            for p in self.gat.parameters():
                p.requires_grad = False
            gat_dim = 128

            # Build edge_index + static features
            self._init_graph_data(data_dir or str(Path(__file__).parent))
            print(f"[GAT] Loaded pretrained weights, edges={self.edge_index.shape[1]}")
        else:
            print("[GAT] Skipped — no weights file found")

        # ---------- Final FC ----------
        comp_dim = 5
        self.fc = nn.Sequential(
            nn.Linear(cnn_dim + gat_dim + comp_dim, 512), nn.ReLU(),
            nn.Linear(512, features_dim), nn.ReLU(),
        )

    def _init_graph_data(self, data_dir):
        data_dir = Path(data_dir)
        with open(data_dir / "components_features.json", encoding="utf-8") as f:
            comp_data = json.load(f)
        with open(data_dir / "netlist_graph.json", encoding="utf-8") as f:
            netlist = json.load(f)

        names = list(comp_data.keys())
        n2i = {n: i for i, n in enumerate(names)}

        # Edge index
        src, dst = [], []
        for pins in netlist["nets"].values():
            idxs = list({n2i[p["component"]] for p in pins if p["component"] in n2i})
            for i in range(len(idxs)):
                for j in range(i + 1, len(idxs)):
                    src += [idxs[i], idxs[j]]
                    dst += [idxs[j], idxs[i]]
        self.register_buffer("edge_index", torch.tensor([src, dst], dtype=torch.long))

        # Static node features: [w_norm, h_norm, is_ic, is_passive]
        dims = np.array([[comp_data[n]["length_mm"], comp_data[n]["width_mm"]]
                         for n in names], dtype=np.float32)
        dims /= dims.max()
        is_ic = np.array([1.0 if n.startswith("U") else 0.0 for n in names])
        is_pa = np.array([1.0 if n[0] in "RCL" else 0.0 for n in names])
        static = np.column_stack([dims, is_ic, is_pa]).astype(np.float32)
        self.register_buffer("static_feats", torch.tensor(static))

    def forward(self, observations):
        density = observations["density_map"]       # (B,1,G,G)
        canvas = observations["canvas_mask"]         # (B,1,G,G)
        comp = observations["component_features"]    # (B,5)

        # CNN
        x_cnn = self.cnn(torch.cat([density, canvas], dim=1))

        parts = [x_cnn]

        # GAT
        if self.use_gat:
            positions = observations["node_positions"]  # (B,N,2)
            parts.append(self._gat_forward(positions))

        parts.append(comp)
        return self.fc(torch.cat(parts, dim=1))

    @torch.no_grad()
    def _gat_forward(self, positions):
        B, N, _ = positions.shape
        device = positions.device

        static = self.static_feats.unsqueeze(0).expand(B, -1, -1)
        x = torch.cat([positions, static], dim=-1).reshape(B * N, 6)

        E = self.edge_index.shape[1]
        offsets = torch.arange(B, device=device).view(-1, 1, 1) * N
        ei = (self.edge_index.unsqueeze(0).expand(B, 2, E) + offsets).reshape(2, B * E)
        batch = torch.arange(B, device=device).repeat_interleave(N)

        return self.gat.encode(x, ei, batch)


# ================================================================== #
#  Training
# ================================================================== #
def make_env(data_dir, grid_size):
    def _init():
        return FPCPlacementEnv(data_dir=data_dir, grid_size=grid_size)
    return _init


def train(args):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join(args.log_dir, f"fpc_{ts}")
    save_dir = os.path.join(args.save_dir, f"fpc_{ts}")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)

    data_dir = str(Path(__file__).parent)
    gat_path = str(Path(data_dir) / "gnn_encoder_pretrained.pth")

    # Vectorized env
    if args.n_envs > 1:
        env = SubprocVecEnv([make_env(data_dir, args.grid_size) for _ in range(args.n_envs)])
    else:
        env = DummyVecEnv([make_env(data_dir, args.grid_size)])
    eval_env = DummyVecEnv([make_env(data_dir, args.grid_size)])

    policy_kwargs = dict(
        features_extractor_class=FPCFeatureExtractor,
        features_extractor_kwargs=dict(
            features_dim=256,
            gat_weights_path=gat_path,
            data_dir=data_dir,
        ),
    )

    model = MaskablePPO(
        "MultiInputPolicy",
        env,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=10,
        gamma=1.0,           # Bug4 fix: sparse reward needs no discounting
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        tensorboard_log=log_dir,
        verbose=1,
        seed=args.seed,
        device="cpu",
        policy_kwargs=policy_kwargs,
    )

    print(f"[TRAIN] Steps={args.total_timesteps}, Envs={args.n_envs}")
    print(f"[TRAIN] Logs → {log_dir}")
    print(f"[TRAIN] Models → {save_dir}")

    callbacks = [
        CheckpointCallback(save_freq=max(5000 // args.n_envs, 1),
                           save_path=save_dir, name_prefix="fpc_ppo"),
    ]

    try:
        model.learn(total_timesteps=args.total_timesteps,
                    callback=callbacks, progress_bar=True)
    except KeyboardInterrupt:
        print("\n[WARN] Interrupted")

    final = os.path.join(save_dir, "fpc_ppo_final.zip")
    model.save(final)
    print(f"[DONE] Saved → {final}")

    env.close()
    eval_env.close()


def evaluate(args):
    data_dir = str(Path(__file__).parent)
    env = FPCPlacementEnv(data_dir=data_dir, grid_size=args.grid_size)
    model = MaskablePPO.load(args.model_path, device="cpu")

    hpwls = []
    for ep in range(args.n_eval):
        obs, _ = env.reset()
        done = False
        while not done:
            masks = env.action_masks()
            action, _ = model.predict(obs, deterministic=True, action_masks=masks)
            obs, reward, done, _, info = env.step(action)
        if "hpwl" in info:
            hpwls.append(info["hpwl"])
            print(f"Ep {ep+1}: HPWL={info['hpwl']:.1f}")

    if hpwls:
        print(f"\nMean HPWL: {np.mean(hpwls):.1f} +/- {np.std(hpwls):.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="FPC PPO Training")
    sub = p.add_subparsers(dest="cmd")

    t = sub.add_parser("train")
    t.add_argument("--total-timesteps", type=int, default=100000)
    t.add_argument("--grid-size", type=int, default=40)
    t.add_argument("--n-envs", type=int, default=4)
    t.add_argument("--n-steps", type=int, default=2048)
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--log-dir", type=str, default="./fpc_rl_logs")
    t.add_argument("--save-dir", type=str, default="./fpc_rl_models")

    e = sub.add_parser("eval")
    e.add_argument("--model-path", type=str, required=True)
    e.add_argument("--grid-size", type=int, default=40)
    e.add_argument("--n-eval", type=int, default=10)

    args = p.parse_args()
    if args.cmd == "train":
        train(args)
    elif args.cmd == "eval":
        evaluate(args)
    else:
        p.print_help()
