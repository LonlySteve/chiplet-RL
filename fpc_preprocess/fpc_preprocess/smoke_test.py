"""
FlexChip Smoke Test - 快速验证整个训练管线
用途：在正式长时间训练前，用极小规模验证端到端流程

测试内容：
1. 环境创建
2. PPO 模型初始化
3. 快速训练 1000 步
4. 模型保存/加载
5. 推理测试
"""

import os
import sys
from datetime import datetime
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from fpc_env import FPCEnv


def smoke_test():
    """执行完整的烟雾测试"""
    print("=" * 60)
    print("FlexChip RL Training Pipeline - Smoke Test")
    print("=" * 60)

    # Step 1: 创建环境
    print("\n[1/5] Creating FPC environment...")
    try:
        env = FPCEnv(grid_size=40)
        obs, _ = env.reset(seed=42)
        print(f"    [OK] Environment created successfully")
        print(f"    - Num components: {env.num_components}")
        print(f"    - Canvas shape: {obs['canvas'].shape}")
        print(f"    - Action space: {env.action_space.n}")
    except Exception as e:
        print(f"    [FAIL] Failed to create environment: {e}")
        return False

    # Step 2: 初始化 PPO 模型
    print("\n[2/5] Initializing PPO model...")
    try:
        model = PPO(
            "MultiInputPolicy",
            env,
            learning_rate=3e-4,
            n_steps=128,
            batch_size=32,
            n_epochs=4,
            verbose=0,
            device="cpu",  # Smoke test 使用 CPU
        )
        print(f"    [OK] PPO model initialized")
        print(f"    - Policy: MultiInputPolicy")
        print(f"    - Device: {model.device}")
    except Exception as e:
        print(f"    [FAIL] Failed to initialize PPO: {e}")
        return False

    # Step 3: 快速训练
    print("\n[3/5] Running quick training (1000 steps)...")
    try:
        start_time = datetime.now()
        model.learn(total_timesteps=1000, progress_bar=False)
        elapsed = (datetime.now() - start_time).total_seconds()
        print(f"    [OK] Training completed")
        print(f"    - Steps: 1000")
        print(f"    - Time: {elapsed:.2f}s")
    except Exception as e:
        print(f"    [FAIL] Training failed: {e}")
        return False

    # Step 4: 保存和加载模型
    print("\n[4/5] Testing model save/load...")
    try:
        model_path = "./smoke_test_model.zip"
        model.save(model_path)
        print(f"    [OK] Model saved to: {model_path}")

        loaded_model = PPO.load(model_path, env=env)
        print(f"    [OK] Model loaded successfully")

        # 清理
        if os.path.exists(model_path):
            os.remove(model_path)
    except Exception as e:
        print(f"    [FAIL] Save/load failed: {e}")
        return False

    # Step 5: 推理测试
    print("\n[5/5] Testing inference...")
    try:
        obs, _ = env.reset(seed=100)
        total_reward = 0
        steps = 0
        done = False

        while not done and steps < 50:  # 最多测试50步
            action, _ = loaded_model.predict(obs, deterministic=True)
            obs, reward, done, _, info = env.step(action)
            total_reward += reward
            steps += 1

        print(f"    [OK] Inference test completed")
        print(f"    - Steps: {steps}")
        print(f"    - Total reward: {total_reward:.2f}")
        if "hpwl" in info:
            print(f"    - Final HPWL: {info['hpwl']:.2f}")
    except Exception as e:
        print(f"    [FAIL] Inference failed: {e}")
        return False

    # 总结
    print("\n" + "=" * 60)
    print("SMOKE TEST PASSED [OK]")
    print("=" * 60)
    print("\nAll pipeline components are working correctly:")
    print("  - Environment creation: OK")
    print("  - PPO initialization: OK")
    print("  - Training loop: OK")
    print("  - Model serialization: OK")
    print("  - Inference: OK")
    print("\nYou can now run full training with:")
    print("  python train_fpc_rl.py --mode train --total-timesteps 1000000")
    print("=" * 60)

    return True


if __name__ == "__main__":
    success = smoke_test()
    sys.exit(0 if success else 1)
