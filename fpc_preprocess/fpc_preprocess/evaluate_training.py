"""
evaluate_training.py - 评估 FlexChip RL 训练结果

功能:
1. 从 TensorBoard 日志读取训练曲线
2. 用多个检查点评估 HPWL 表现
3. 生成可视化图表
4. 与随机基线对比
"""

import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

# ============================================================
# Part 1: 读取 TensorBoard 日志
# ============================================================
def read_tensorboard_logs(log_dir):
    """从 TensorBoard 事件文件读取标量数据"""
    try:
        from tbparse import SummaryReader
        reader = SummaryReader(log_dir)
        df = reader.scalars
        if df is None or df.empty:
            print("  [WARN] No scalar data found in logs")
            return {}
        tags = df['tag'].unique()
        data = {}
        for tag in tags:
            sub = df[df['tag'] == tag].sort_values('step')
            data[tag] = {
                'steps': sub['step'].values,
                'values': sub['value'].values,
            }
        return data
    except Exception as e:
        print(f"  [WARN] tbparse failed: {e}")
        try:
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            ea = EventAccumulator(log_dir)
            ea.Reload()
            tags = ea.Tags().get('scalars', [])
            data = {}
            for tag in tags:
                events = ea.Scalars(tag)
                steps = [e.step for e in events]
                values = [e.value for e in events]
                data[tag] = {'steps': np.array(steps), 'values': np.array(values)}
            return data
        except Exception as e2:
            print(f"  [ERROR] tensorboard also failed: {e2}")
            return {}


def plot_training_curves(data, save_path):
    """绘制训练曲线"""
    key_metrics = {
        'rollout/ep_rew_mean': ('Episode Reward (Mean)', 'tab:blue'),
        'rollout/ep_len_mean': ('Episode Length (Mean)', 'tab:orange'),
        'train/value_loss': ('Value Loss', 'tab:red'),
        'train/policy_gradient_loss': ('Policy Gradient Loss', 'tab:green'),
        'train/entropy_loss': ('Entropy Loss', 'tab:purple'),
        'train/explained_variance': ('Explained Variance', 'tab:brown'),
        'train/approx_kl': ('Approx KL Divergence', 'tab:pink'),
        'train/clip_fraction': ('Clip Fraction', 'tab:gray'),
    }

    available = {}
    for tag in data.keys():
        if tag in key_metrics:
            available[tag] = key_metrics[tag]
        else:
            short_name = tag.split('/')[-1] if '/' in tag else tag
            available[tag] = (short_name, None)

    n = len(available)
    if n == 0:
        print("[ERROR] No data to plot")
        return

    cols = 2
    rows = max(1, (n + 1) // 2)
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4 * rows))
    if n == 1:
        axes = np.array([[axes, plt.subplot()]])
    axes = np.atleast_2d(axes).reshape(-1)

    for idx, (tag, (title, color)) in enumerate(available.items()):
        ax = axes[idx]
        steps = data[tag]['steps']
        values = data[tag]['values']

        kwargs = {'linewidth': 0.8, 'alpha': 0.7}
        if color:
            kwargs['color'] = color
        ax.plot(steps, values, **kwargs)

        if len(values) > 10:
            window = min(20, len(values) // 5)
            if window > 0:
                smoothed = np.convolve(values, np.ones(window)/window, mode='valid')
                smooth_steps = steps[:len(smoothed)]
                ax.plot(smooth_steps, smoothed, linewidth=2, color='black', alpha=0.8, label='Smoothed')
                ax.legend(fontsize=8)

        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('Training Steps')
        ax.grid(True, alpha=0.3)

    for idx in range(len(available), len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle('FlexChip PPO Training Curves (410K Steps)', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  [OK] Training curves saved to {save_path}")
    plt.close()


# ============================================================
# Part 2: 模型评估
# ============================================================
def evaluate_checkpoints(model_dir, data_dir, grid_size=40, n_eval=5,
                         sample_points=None):
    """评估多个检查点的 HPWL 表现"""
    sys.path.insert(0, str(Path(__file__).parent))

    from sb3_contrib import MaskablePPO
    from fpc_env import FPCPlacementEnv

    model_dir = Path(model_dir)
    checkpoints = sorted(model_dir.glob("fpc_ppo_*_steps.zip"),
                        key=lambda p: int(p.stem.split('_')[2]))

    if not checkpoints:
        print("  [ERROR] No checkpoints found")
        return []

    print(f"  Found {len(checkpoints)} checkpoints")
    print(f"  Range: {checkpoints[0].stem} -> {checkpoints[-1].stem}")

    if sample_points and len(checkpoints) > sample_points:
        indices = np.linspace(0, len(checkpoints)-1, sample_points, dtype=int)
        checkpoints = [checkpoints[i] for i in indices]
        print(f"  Sampled {len(checkpoints)} checkpoints for evaluation")

    env = FPCPlacementEnv(data_dir=data_dir, grid_size=grid_size)

    results = []
    for ckpt in checkpoints:
        step_num = int(ckpt.stem.split('_')[2])

        try:
            model = MaskablePPO.load(str(ckpt), device="cpu")
        except Exception as e:
            print(f"  [SKIP] {ckpt.stem}: {e}")
            continue

        hpwls = []
        stuck_count = 0
        illegal_count = 0
        placed_counts = []

        for ep in range(n_eval):
            obs, _ = env.reset(seed=ep * 1000 + step_num % 1000)
            done = False
            while not done:
                masks = env.action_masks()
                if not masks.any():
                    stuck_count += 1
                    break
                action, _ = model.predict(obs, deterministic=True, action_masks=masks)
                obs, reward, done, _, info = env.step(action)

            if "hpwl" in info:
                hpwls.append(info["hpwl"])
            elif "stuck" in info:
                stuck_count += 1
                placed_counts.append(info.get("placed", 0))
            elif "illegal" in info:
                illegal_count += 1

        result = {
            'step': step_num,
            'checkpoint': ckpt.stem,
            'mean_hpwl': float(np.mean(hpwls)) if hpwls else float('inf'),
            'std_hpwl': float(np.std(hpwls)) if hpwls else 0,
            'min_hpwl': float(np.min(hpwls)) if hpwls else float('inf'),
            'max_hpwl': float(np.max(hpwls)) if hpwls else float('inf'),
            'completion_rate': len(hpwls) / n_eval,
            'stuck_count': stuck_count,
            'illegal_count': illegal_count,
            'n_completed': len(hpwls),
            'avg_placed_when_stuck': float(np.mean(placed_counts)) if placed_counts else 0,
        }
        results.append(result)

        status = f"HPWL={result['mean_hpwl']:.1f}" if hpwls else f"stuck={stuck_count}"
        print(f"  Step {step_num:>7d}: {status}, completion={result['completion_rate']:.0%}")

    return results


def plot_evaluation_results(results, random_baseline, save_path):
    """绘制评估结果"""
    if not results:
        print("  [WARN] No results to plot")
        return

    steps = [r['step'] for r in results]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. HPWL vs Steps
    ax = axes[0, 0]
    mean_hpwls = [r['mean_hpwl'] for r in results]
    min_hpwls = [r['min_hpwl'] for r in results]

    valid_mask = [h != float('inf') for h in mean_hpwls]
    valid_steps = [s for s, v in zip(steps, valid_mask) if v]
    valid_means = [h for h, v in zip(mean_hpwls, valid_mask) if v]
    valid_mins = [h for h, v in zip(min_hpwls, valid_mask) if v]

    if valid_steps:
        ax.plot(valid_steps, valid_means, 'b-o', markersize=4, label='Mean HPWL', linewidth=1.5)
        ax.plot(valid_steps, valid_mins, 'g--s', markersize=3, label='Min HPWL', linewidth=1)
    ax.axhline(y=random_baseline['mean'], color='r', linestyle='--', linewidth=2,
               label=f'Random Baseline ({random_baseline["mean"]:.0f} mm)')
    ax.axhline(y=random_baseline['min'], color='orange', linestyle=':', linewidth=1.5,
               label=f'Best Random ({random_baseline["min"]:.0f} mm)')
    ax.set_title('HPWL vs Training Steps', fontsize=12, fontweight='bold')
    ax.set_xlabel('Training Steps')
    ax.set_ylabel('HPWL (mm)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 2. Completion Rate
    ax = axes[0, 1]
    completion_rates = [r['completion_rate'] for r in results]
    ax.plot(steps, completion_rates, 'g-o', markersize=4, linewidth=1.5)
    ax.set_title('Episode Completion Rate', fontsize=12, fontweight='bold')
    ax.set_xlabel('Training Steps')
    ax.set_ylabel('Completion Rate')
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)

    # 3. HPWL Comparison
    ax = axes[1, 0]
    if valid_means:
        best_idx = np.argmin(valid_means)
        best_step = valid_steps[best_idx]
        best_mean = valid_means[best_idx]

        categories = ['Random\nBaseline', 'Best Random\n(Lucky)', f'RL Agent\n(Step {best_step//1000}K)']
        values = [random_baseline['mean'], random_baseline['min'], best_mean]
        colors = ['#e74c3c', '#f39c12', '#2ecc71']

        bars = ax.bar(categories, values, color=colors, edgecolor='black', linewidth=0.5)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 30,
                   f'{val:.0f}', ha='center', fontsize=11, fontweight='bold')

        ax.set_title('HPWL Comparison', fontsize=12, fontweight='bold')
        ax.set_ylabel('HPWL (mm)')
        ax.grid(True, alpha=0.3, axis='y')
    else:
        ax.text(0.5, 0.5, 'No completed episodes', ha='center', va='center',
                fontsize=14, transform=ax.transAxes)
        ax.set_title('HPWL Comparison', fontsize=12, fontweight='bold')

    # 4. HPWL std / consistency
    ax = axes[1, 1]
    if valid_steps:
        valid_stds = [r['std_hpwl'] for r, v in zip(results, valid_mask) if v]
        ax.plot(valid_steps, valid_stds, 'purple', marker='o', markersize=4, linewidth=1.5)
        ax.set_title('HPWL Std Dev (Consistency)', fontsize=12, fontweight='bold')
        ax.set_xlabel('Training Steps')
        ax.set_ylabel('HPWL Std (mm)')
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                fontsize=14, transform=ax.transAxes)

    plt.suptitle('FlexChip RL Training Evaluation Report',
                 fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  [OK] Evaluation results saved to {save_path}")
    plt.close()


# ============================================================
# Part 3: 随机基线评估
# ============================================================
def random_baseline_eval(data_dir, grid_size=40, n_episodes=50):
    """随机策略基线评估"""
    sys.path.insert(0, str(Path(__file__).parent))
    from fpc_env import FPCPlacementEnv

    env = FPCPlacementEnv(data_dir=data_dir, grid_size=grid_size)

    hpwls = []
    stuck = 0
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            masks = env.action_masks()
            valid = np.where(masks)[0]
            if len(valid) == 0:
                stuck += 1
                break
            action = np.random.choice(valid)
            obs, reward, done, _, info = env.step(action)

        if "hpwl" in info:
            hpwls.append(info["hpwl"])

    result = {
        'mean': float(np.mean(hpwls)) if hpwls else float('inf'),
        'std': float(np.std(hpwls)) if hpwls else 0,
        'min': float(np.min(hpwls)) if hpwls else float('inf'),
        'max': float(np.max(hpwls)) if hpwls else float('inf'),
        'completion_rate': len(hpwls) / n_episodes,
        'stuck': stuck,
        'n_completed': len(hpwls),
    }
    return result


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    data_dir = str(Path(__file__).parent)
    log_dir = os.path.join(data_dir, "fpc_rl_logs", "fpc_20260330_224054")
    model_dir = os.path.join(data_dir, "fpc_rl_models", "fpc_20260330_224054")
    output_dir = data_dir

    print("=" * 60)
    print("FlexChip RL Training Evaluation")
    print("=" * 60)

    # --- Step 1: Random Baseline ---
    print("\n[1/3] Evaluating random baseline (50 episodes)...")
    random_bl = random_baseline_eval(data_dir, n_episodes=50)
    print(f"  Random Baseline: HPWL = {random_bl['mean']:.1f} +/- {random_bl['std']:.1f}")
    print(f"  Best Random:     HPWL = {random_bl['min']:.1f}")
    print(f"  Worst Random:    HPWL = {random_bl['max']:.1f}")
    print(f"  Completion Rate: {random_bl['completion_rate']:.0%} ({random_bl['n_completed']}/50)")

    # --- Step 2: Read TensorBoard Logs ---
    print("\n[2/3] Reading TensorBoard logs...")
    tb_data = read_tensorboard_logs(log_dir)
    if tb_data:
        print(f"  Found {len(tb_data)} metrics:")
        for tag in sorted(tb_data.keys()):
            n_points = len(tb_data[tag]['steps'])
            last_val = tb_data[tag]['values'][-1]
            print(f"    {tag}: {n_points} pts, last={last_val:.4f}")
        plot_training_curves(tb_data, os.path.join(output_dir, "training_curves_410k.png"))
    else:
        print("  [WARN] Could not read TensorBoard logs")

    # --- Step 3: Evaluate Checkpoints ---
    print("\n[3/3] Evaluating model checkpoints (5 episodes each)...")
    eval_results = evaluate_checkpoints(
        model_dir=model_dir,
        data_dir=data_dir,
        grid_size=40,
        n_eval=5,
        sample_points=15,
    )

    best = None
    if eval_results:
        plot_evaluation_results(eval_results, random_bl,
                               os.path.join(output_dir, "eval_results_410k.png"))

        completed = [r for r in eval_results if r['n_completed'] > 0]
        if completed:
            best = min(completed, key=lambda r: r['mean_hpwl'])
            improvement = (random_bl['mean'] - best['mean_hpwl']) / random_bl['mean'] * 100
            print(f"\n{'=' * 60}")
            print(f"BEST MODEL: {best['checkpoint']}")
            print(f"  Mean HPWL: {best['mean_hpwl']:.1f} mm")
            print(f"  Min  HPWL: {best['min_hpwl']:.1f} mm")
            print(f"  Std  HPWL: {best['std_hpwl']:.1f} mm")
            print(f"  vs Random Baseline: {improvement:+.1f}% {'improvement' if improvement > 0 else 'worse'}")
            print(f"  Completion Rate: {best['completion_rate']:.0%}")
            print(f"{'=' * 60}")
        else:
            print("\n[WARN] No checkpoint completed any episode!")

    # --- Summary JSON ---
    summary = {
        'evaluation_time': datetime.now().isoformat(),
        'random_baseline': random_bl,
        'best_model': best,
        'all_results': eval_results,
        'total_checkpoints_evaluated': len(eval_results),
        'training_steps': 410000,
    }

    summary_path = os.path.join(output_dir, "eval_summary_410k.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n[OK] Summary saved to {summary_path}")
    print("\nDone!")
