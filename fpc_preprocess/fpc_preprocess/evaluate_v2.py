"""
evaluate_v2.py - Evaluate FlexChip RL v2 models (dense reward + GAT unfreeze)

Evaluates all checkpoints, compares with:
1. Random baseline
2. v1 best model (175K steps, HPWL=1940)

Outputs:
- HPWL evolution chart across checkpoints
- Training curves from TensorBoard logs
- Comparison table
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def find_checkpoints(model_dir):
    """Find all checkpoint .zip files and sort by step number."""
    zips = list(Path(model_dir).glob("fpc_v2_*_steps.zip"))
    result = []
    for z in zips:
        m = re.search(r"fpc_v2_(\d+)_steps", z.name)
        if m:
            result.append((int(m.group(1)), str(z)))
    result.sort(key=lambda x: x[0])
    return result


def evaluate_model(model_path, env, n_episodes=5, device="cpu"):
    """Evaluate a model checkpoint, handling optimizer state mismatches."""
    from sb3_contrib import MaskablePPO
    import zipfile, tempfile, shutil, torch

    # Try direct load first
    loaded = False
    try:
        model = MaskablePPO.load(model_path, device=device)
        loaded = True
    except (ValueError, RuntimeError):
        pass

    if not loaded:
        # Strip optimizer state from the zip and reload
        tmp_dir = tempfile.mkdtemp()
        try:
            with zipfile.ZipFile(model_path, 'r') as zf:
                zf.extractall(tmp_dir)

            # Remove optimizer state from the pytorch_variables
            pt_path = os.path.join(tmp_dir, "policy.optimizer.pth")
            if os.path.exists(pt_path):
                os.remove(pt_path)

            # Re-create zip without optimizer
            fixed_path = model_path.replace(".zip", "_fixed.zip")
            with zipfile.ZipFile(fixed_path, 'w') as zf:
                for root, dirs, files in os.walk(tmp_dir):
                    for f in files:
                        fp = os.path.join(root, f)
                        arcname = os.path.relpath(fp, tmp_dir)
                        zf.write(fp, arcname)

            model = MaskablePPO.load(fixed_path, device=device)
            os.remove(fixed_path)
        except Exception as e:
            print(f"  [WARN] Failed to load {model_path}: {e}")
            return float('inf'), 0, float('inf')
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    hpwls = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep + 100)
        done = False
        while not done:
            masks = env.action_masks()
            if not masks.any():
                break
            action, _ = model.predict(obs, deterministic=True, action_masks=masks)
            obs, reward, done, _, info = env.step(action)
        if "hpwl" in info:
            hpwls.append(info["hpwl"])

    if hpwls:
        return np.mean(hpwls), np.std(hpwls), np.min(hpwls)
    return float('inf'), 0, float('inf')


def evaluate_random(env, n_episodes=50):
    """Random baseline."""
    hpwls = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep + 1000)
        done = False
        while not done:
            masks = env.action_masks()
            valid = np.where(masks)[0]
            if len(valid) == 0:
                break
            action = np.random.choice(valid)
            obs, reward, done, _, info = env.step(action)
        if "hpwl" in info:
            hpwls.append(info["hpwl"])
    return np.mean(hpwls), np.std(hpwls), np.min(hpwls)


def plot_training_curves(log_dir, save_path):
    """Plot training curves from TensorBoard logs."""
    try:
        from tbparse import SummaryReader
    except ImportError:
        print("[WARN] tbparse not installed, skipping training curves")
        return

    tb_dirs = list(Path(log_dir).glob("MaskablePPO_*"))
    if not tb_dirs:
        print(f"[WARN] No TensorBoard logs found in {log_dir}")
        return

    reader = SummaryReader(str(tb_dirs[0]))
    df = reader.scalars

    if df.empty:
        print("[WARN] Empty TensorBoard data")
        return

    tags = df['tag'].unique()
    print(f"  Available tags: {list(tags)}")

    # Select key metrics
    plot_tags = []
    for t in ['train/value_loss', 'train/policy_gradient_loss',
              'train/entropy_loss', 'train/explained_variance',
              'train/approx_kl', 'train/clip_fraction',
              'custom/mean_hpwl', 'custom/min_hpwl']:
        if t in tags:
            plot_tags.append(t)

    if not plot_tags:
        print("[WARN] No recognized training metrics found")
        return

    n = len(plot_tags)
    cols = 2
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4 * rows))
    axes = axes.flatten() if n > 1 else [axes]

    for i, tag in enumerate(plot_tags):
        subset = df[df['tag'] == tag].sort_values('step')
        ax = axes[i]
        ax.plot(subset['step'], subset['value'], linewidth=0.8,
                color='#2196F3' if 'hpwl' not in tag else '#e74c3c')
        # Smoothed line
        if len(subset) > 10:
            window = max(3, len(subset) // 20)
            smooth = subset['value'].rolling(window, center=True).mean()
            ax.plot(subset['step'], smooth, linewidth=2,
                    color='#FF9800' if 'hpwl' not in tag else '#c0392b',
                    alpha=0.9)
        ax.set_title(tag.split('/')[-1], fontsize=10, fontweight='bold')
        ax.set_xlabel('Step')
        ax.grid(True, alpha=0.3)

        # Mark GAT unfreeze point at 50K
        ax.axvline(x=50000, color='green', linestyle='--', alpha=0.5, linewidth=1)
        if i == 0:
            ax.text(52000, ax.get_ylim()[1] * 0.9, 'GAT\nunfrozen',
                    fontsize=7, color='green')

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("FlexChip v2 Training Curves (500K Steps, Dense Reward + GAT Unfreeze)",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    from fpc_env import FPCPlacementEnv

    data_dir = str(Path(__file__).parent)
    env = FPCPlacementEnv(data_dir=data_dir, grid_size=40)

    # Find v2 model directory
    model_base = Path(data_dir) / "fpc_rl_models"
    v2_dirs = sorted(model_base.glob("fpc_v2_*"))
    if not v2_dirs:
        print("[ERROR] No v2 model directories found!")
        return
    model_dir = str(v2_dirs[-1])  # latest
    print(f"[OK] Model dir: {model_dir}")

    # Find log directory
    log_base = Path(data_dir) / "fpc_rl_logs"
    v2_logs = sorted(log_base.glob("fpc_v2_*"))
    log_dir = str(v2_logs[-1]) if v2_logs else None

    print("=" * 60)
    print("FlexChip v2 Training Evaluation")
    print("=" * 60)

    # 1. Random baseline
    print("\n[1/4] Evaluating random baseline (30 episodes)...")
    rand_mean, rand_std, rand_best = evaluate_random(env, n_episodes=30)
    print(f"  Random: HPWL = {rand_mean:.1f} ± {rand_std:.1f} (best: {rand_best:.1f})")

    # 2. v1 best model — use known result (incompatible obs space)
    # v1 model was trained with 2-channel obs, v2 env has 4 channels
    # Previous evaluation showed: v1 best (175K steps) HPWL = 1939.7 mm
    v1_hpwl = 1939.7
    print(f"\n[2/4] v1 Best (175K steps): HPWL = {v1_hpwl:.1f} (from previous eval)")

    # 3. Evaluate v2 checkpoints (sample every 30K to save time)
    print("\n[3/4] Evaluating v2 checkpoints...")
    checkpoints = find_checkpoints(model_dir)
    print(f"  Found {len(checkpoints)} checkpoints")

    # Sample: every ~30K steps
    sampled = []
    last_step = -30000
    for step, path in checkpoints:
        if step - last_step >= 28000 or step == checkpoints[-1][0]:
            sampled.append((step, path))
            last_step = step

    steps_list = []
    means_list = []
    stds_list = []
    bests_list = []

    for step, path in sampled:
        mean_h, std_h, best_h = evaluate_model(path, env, n_episodes=5)
        improvement = (rand_mean - mean_h) / rand_mean * 100
        marker = " ★" if mean_h == min(means_list + [mean_h]) else ""
        print(f"  {step:>7d} steps: HPWL = {mean_h:.1f} ± {std_h:.1f} "
              f"(best: {best_h:.1f}, vs random: {improvement:+.1f}%){marker}")
        steps_list.append(step)
        means_list.append(mean_h)
        stds_list.append(std_h)
        bests_list.append(best_h)

    # Find best v2 model
    best_idx = np.argmin(means_list)
    best_step = steps_list[best_idx]
    best_mean = means_list[best_idx]
    best_std = stds_list[best_idx]

    print(f"\n{'='*60}")
    print(f"BEST v2 MODEL: {best_step} steps")
    print(f"  HPWL = {best_mean:.1f} ± {best_std:.1f}")
    print(f"  vs Random: {(rand_mean - best_mean) / rand_mean * 100:.1f}% improvement")
    if v1_hpwl:
        print(f"  vs v1 Best: {(v1_hpwl - best_mean) / v1_hpwl * 100:.1f}% improvement")
    print(f"{'='*60}")

    # 4. Generate plots
    print("\n[4/4] Generating plots...")

    # HPWL evolution chart
    fig, ax = plt.subplots(figsize=(14, 7))

    ax.plot(steps_list, means_list, 'o-', color='#2196F3', linewidth=2,
            markersize=6, label='v2 Mean HPWL')
    ax.fill_between(steps_list,
                    [m - s for m, s in zip(means_list, stds_list)],
                    [m + s for m, s in zip(means_list, stds_list)],
                    alpha=0.2, color='#2196F3')

    # Random baseline
    ax.axhline(y=rand_mean, color='#e74c3c', linestyle='--', linewidth=2,
               label=f'Random Baseline ({rand_mean:.0f} mm)')
    ax.axhspan(rand_mean - rand_std, rand_mean + rand_std,
               alpha=0.1, color='#e74c3c')

    # v1 best
    if v1_hpwl:
        ax.axhline(y=v1_hpwl, color='#FF9800', linestyle='-.', linewidth=2,
                    label=f'v1 Best 175K ({v1_hpwl:.0f} mm)')

    # Mark best v2
    ax.plot(best_step, best_mean, '*', markersize=20, color='#4CAF50',
            zorder=5, label=f'v2 Best {best_step//1000}K ({best_mean:.0f} mm)')

    # Mark GAT unfreeze
    ax.axvline(x=50000, color='green', linestyle=':', alpha=0.6)
    ax.text(52000, ax.get_ylim()[0] + 50, 'GAT\nUnfrozen', fontsize=9,
            color='green', fontweight='bold')

    ax.set_xlabel('Training Steps', fontsize=12)
    ax.set_ylabel('HPWL (mm)', fontsize=12)
    ax.set_title('FlexChip v2 — HPWL Evolution Across Checkpoints\n'
                 'Dense Reward + GAT Staged Unfreeze + 4-ch CNN',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(steps_list) * 1.05)

    plt.tight_layout()
    hpwl_path = os.path.join(data_dir, "v2_hpwl_evolution.png")
    plt.savefig(hpwl_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {hpwl_path}")

    # Training curves
    if log_dir:
        print("  Plotting training curves...")
        curves_path = os.path.join(data_dir, "v2_training_curves.png")
        plot_training_curves(log_dir, curves_path)

    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()
