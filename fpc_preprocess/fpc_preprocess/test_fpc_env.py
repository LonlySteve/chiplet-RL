"""
test_fpc_env.py - Tests for the corrected FPCPlacementEnv
"""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fpc_env import FPCPlacementEnv


@pytest.fixture
def env():
    return FPCPlacementEnv(grid_size=40)


class TestInit:
    def test_components_loaded(self, env):
        assert env.num_components == 112

    def test_action_space(self, env):
        assert env.action_space.n == 1600

    def test_obs_space_keys(self, env):
        keys = set(env.observation_space.spaces.keys())
        assert keys == {"density_map", "canvas_mask", "component_features", "node_positions"}

    def test_obs_shapes(self, env):
        sp = env.observation_space
        assert sp["density_map"].shape == (1, 40, 40)
        assert sp["canvas_mask"].shape == (1, 40, 40)
        assert sp["component_features"].shape == (5,)
        assert sp["node_positions"].shape == (112, 2)


class TestReset:
    def test_reset_returns_obs_info(self, env):
        obs, info = env.reset(seed=42)
        assert isinstance(obs, dict)
        assert isinstance(info, dict)

    def test_density_starts_empty(self, env):
        obs, _ = env.reset(seed=42)
        assert obs["density_map"].sum() == 0.0, "Canvas should start all zeros"

    def test_canvas_mask_has_valid_cells(self, env):
        obs, _ = env.reset(seed=42)
        valid = obs["canvas_mask"].sum()
        assert valid > 0, "Board mask should have valid cells"

    def test_positions_start_zero(self, env):
        obs, _ = env.reset(seed=42)
        assert obs["node_positions"].sum() == 0.0


class TestActionMask:
    def test_action_mask_shape(self, env):
        env.reset(seed=42)
        mask = env.action_masks()
        assert mask.shape == (1600,)

    def test_action_mask_has_valid(self, env):
        env.reset(seed=42)
        mask = env.action_masks()
        assert mask.sum() > 0, "Should have at least one valid placement"

    def test_masked_action_is_legal(self, env):
        env.reset(seed=42)
        mask = env.action_masks()
        valid_actions = np.where(mask)[0]
        action = valid_actions[0]
        obs, reward, done, _, info = env.step(action)
        assert "illegal" not in info, "Masked action should be legal"
        assert reward >= -1.0


class TestStep:
    def test_legal_step_updates_density(self, env):
        env.reset(seed=42)
        valid = np.where(env.action_masks())[0]
        env.step(valid[0])
        assert env._density_map.sum() > 0

    def test_intermediate_reward_zero(self, env):
        env.reset(seed=42)
        valid = np.where(env.action_masks())[0]
        _, reward, done, _, _ = env.step(valid[0])
        assert reward == 0.0
        assert not done

    def test_placement_order_is_sorted(self, env):
        """Bug7 fix: components should be sorted by area descending."""
        env.reset(seed=42)
        areas = [env._dims_sorted[i, 0] * env._dims_sorted[i, 1]
                 for i in range(env.num_components)]
        for i in range(len(areas) - 1):
            assert areas[i] >= areas[i + 1], "Components must be area-descending"


class TestHPWL:
    def test_hpwl_nonnegative(self, env):
        env.reset(seed=42)
        # Manually place all components
        for step in range(env.num_components):
            mask = env.action_masks()
            valid = np.where(mask)[0]
            if len(valid) == 0:
                break
            obs, reward, done, _, info = env.step(valid[0])
            if done:
                break
        if "hpwl" in info:
            assert info["hpwl"] >= 0, "HPWL must be non-negative"
            assert reward < 0, "Reward should be negative (minimizing HPWL)"


class TestFullEpisode:
    def test_random_rollout_completes(self, env):
        """Full 112-step episode with random legal actions."""
        env.reset(seed=42)
        steps = 0
        done = False
        while not done:
            mask = env.action_masks()
            valid = np.where(mask)[0]
            if len(valid) == 0:
                break
            action = np.random.choice(valid)
            obs, reward, done, _, info = env.step(action)
            steps += 1
            assert steps <= 112, "Should not exceed 112 steps"

        print(f"Episode: {steps} steps, info={info}")

    def test_reset_clears_state(self, env):
        env.reset(seed=42)
        # Place a few
        for _ in range(5):
            valid = np.where(env.action_masks())[0]
            if len(valid) == 0:
                break
            env.step(valid[0])

        # Reset
        obs, _ = env.reset(seed=100)
        assert env._current_step == 0
        assert len(env._placements) == 0
        assert obs["density_map"].sum() == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
