"""
FlexChip RL 环境搭建验证脚本
用途：确认所有必要文件和依赖都已正确安装
"""

import os
import sys
from pathlib import Path


def check_file_exists(filepath, description):
    """检查文件是否存在"""
    if Path(filepath).exists():
        print(f"  [OK] {description}: {filepath}")
        return True
    else:
        print(f"  [FAIL] {description}: {filepath} NOT FOUND")
        return False


def check_import(module_name, package_name=None):
    """检查 Python 包是否可导入"""
    try:
        __import__(module_name)
        print(f"  [OK] Python package: {package_name or module_name}")
        return True
    except ImportError:
        print(f"  [FAIL] Python package: {package_name or module_name} NOT INSTALLED")
        return False


def main():
    print("=" * 70)
    print("FlexChip RL Environment - Setup Verification")
    print("=" * 70)

    all_ok = True

    # 1. 检查核心文件
    print("\n[1] Core Files:")
    files_to_check = [
        ("fpc_env.py", "RL Environment"),
        ("train_fpc_rl.py", "Training Script"),
        ("test_fpc_env.py", "Unit Tests"),
        ("smoke_test.py", "Smoke Test"),
        ("RL_TRAINING_GUIDE.md", "Training Guide"),
        ("README_RL.md", "README"),
        ("quick_train.bat", "Quick Start Script"),
        ("components_features.json", "Component Features Data"),
        ("netlist_graph.json", "Netlist Graph Data"),
        ("canvas_mask.npy", "Canvas Mask Data"),
        ("canvas_mask.json", "Canvas Metadata"),
    ]

    for filepath, desc in files_to_check:
        if not check_file_exists(filepath, desc):
            all_ok = False

    # 2. 检查 Python 依赖
    print("\n[2] Python Dependencies:")
    packages_to_check = [
        ("numpy", "NumPy"),
        ("torch", "PyTorch"),
        ("gymnasium", "Gymnasium"),
        ("stable_baselines3", "Stable-Baselines3"),
        ("pytest", "Pytest"),
    ]

    for module, package in packages_to_check:
        if not check_import(module, package):
            all_ok = False

    # 3. 检查环境功能
    print("\n[3] Environment Functionality:")
    try:
        from fpc_env import FPCEnv
        env = FPCEnv(grid_size=40)
        obs, _ = env.reset(seed=42)

        print(f"  [OK] Environment can be created")
        print(f"  [OK] Observation space: {env.observation_space}")
        print(f"  [OK] Action space: {env.action_space.n}")
        print(f"  [OK] Num components: {env.num_components}")

        # 测试 step
        action = env.action_space.sample()
        obs, reward, done, _, info = env.step(action)
        print(f"  [OK] Step function works (reward={reward:.2f})")

    except Exception as e:
        print(f"  [FAIL] Environment test failed: {e}")
        all_ok = False

    # 4. 检查训练脚本
    print("\n[4] Training Script Check:")
    try:
        import train_fpc_rl
        print(f"  [OK] train_fpc_rl.py can be imported")
    except Exception as e:
        print(f"  [FAIL] train_fpc_rl.py import failed: {e}")
        all_ok = False

    # 5. 总结
    print("\n" + "=" * 70)
    if all_ok:
        print("VERIFICATION PASSED [OK]")
        print("=" * 70)
        print("\nAll checks passed! You can now:")
        print("  1. Run quick test:      python smoke_test.py")
        print("  2. Start training:     python train_fpc_rl.py --mode train --total-timesteps 10000")
        print("  3. View guide:         type RL_TRAINING_GUIDE.md")
        print("\n" + "=" * 70)
        return 0
    else:
        print("VERIFICATION FAILED [FAIL]")
        print("=" * 70)
        print("\nSome checks failed. Please review the errors above.")
        print("Install missing dependencies: pip install -r requirements.txt")
        print("\n" + "=" * 70)
        return 1


if __name__ == "__main__":
    sys.exit(main())
