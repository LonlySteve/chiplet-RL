"""Simple layout visualization - no imports that produce warnings at top level"""
import sys
import os
import warnings
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# Suppress gym deprecation warning
import logging
logging.disable(logging.WARNING)

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    from fpc_env import FPCPlacementEnv
    from sb3_contrib import MaskablePPO

    data_dir = os.path.dirname(os.path.abspath(__file__))
    env = FPCPlacementEnv(data_dir=data_dir, grid_size=40)
    
    model_path = os.path.join(data_dir, "fpc_rl_models", "fpc_20260330_224054",
                              "fpc_ppo_175000_steps.zip")
    model = MaskablePPO.load(model_path, device="cpu")
    
    G = env.grid_size
    mm = env._mm_per_cell
    colors = {'IC': '#e74c3c', 'Passive': '#3498db', 'Connector': '#2ecc71', 'Other': '#f39c12'}

    def run_ep(env, use_model, seed=42):
        obs, _ = env.reset(seed=seed)
        placements = []
        done = False
        step = 0
        while not done:
            masks = env.action_masks()
            valid = np.where(masks)[0]
            if len(valid) == 0:
                break
            if use_model:
                action, _ = model.predict(obs, deterministic=True, action_masks=masks)
            else:
                action = np.random.choice(valid)
            action = int(action)
            r, c = action // G, action % G
            name = env._names_sorted[step]
            ch, cw = env._gh[step], env._gw[step]
            if name.startswith('U'):
                ct = 'IC'
            elif name[0] in 'RCL':
                ct = 'Passive'
            elif name[0] in 'JP':
                ct = 'Connector'
            else:
                ct = 'Other'
            placements.append((name, ct, r, c, ch, cw))
            obs, reward, done, _, info = env.step(action)
            step += 1
        return placements, info
    
    def draw(ax, placements, title):
        bg = np.ones((G, G, 3)) * 0.92
        for i in range(G):
            for j in range(G):
                if env._valid_mask[i, j] == 0:
                    bg[i, j] = [0.75, 0.75, 0.78]
        ax.imshow(bg, origin='upper', extent=[0, G*mm, G*mm, 0])
        
        for name, ct, r, c, ch, cw in placements:
            rect = plt.Rectangle(
                (c*mm, r*mm), cw*mm, ch*mm,
                facecolor=colors.get(ct, 'gray'),
                edgecolor='black', linewidth=0.4, alpha=0.75
            )
            ax.add_patch(rect)
            if ch >= 2 or cw >= 2:
                ax.text(c*mm + cw*mm/2, r*mm + ch*mm/2, name,
                       ha='center', va='center', fontsize=4,
                       color='white', fontweight='bold')
        
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('X (mm)')
        ax.set_ylabel('Y (mm)')
        ax.set_xlim(-1, G*mm + 1)
        ax.set_ylim(G*mm + 1, -1)
        
        import matplotlib.patches as mp
        patches = [mp.Patch(color=c, label=t, alpha=0.75) for t, c in colors.items()]
        patches.append(mp.Patch(color=[0.75, 0.75, 0.78], label='Invalid'))
        ax.legend(handles=patches, loc='upper right', fontsize=7)
    
    # Run both
    print("Running RL agent...")
    rl_pl, rl_info = run_ep(env, True, seed=42)
    rl_hpwl = rl_info.get('hpwl', 0)
    print(f"  RL: {len(rl_pl)} comps, HPWL = {rl_hpwl:.1f} mm")
    
    print("Running random agent...")
    rand_pl, rand_info = run_ep(env, False, seed=42)
    rand_hpwl = rand_info.get('hpwl', 0)
    print(f"  Random: {len(rand_pl)} comps, HPWL = {rand_hpwl:.1f} mm")
    
    # Comparison plot
    print("Drawing comparison...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))
    draw(ax1, rl_pl, f"RL Agent (175K Steps)\nHPWL = {rl_hpwl:.0f} mm")
    draw(ax2, rand_pl, f"Random Baseline\nHPWL = {rand_hpwl:.0f} mm")
    
    imp = (rand_hpwl - rl_hpwl) / rand_hpwl * 100
    fig.suptitle(f"FlexChip Layout Comparison | Improvement: {imp:.1f}%",
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    
    path1 = os.path.join(data_dir, "layout_comparison.png")
    fig.savefig(path1, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path1} ({os.path.getsize(path1)} bytes)")
    
    # RL-only detailed
    print("Drawing RL detail...")
    fig2, ax2 = plt.subplots(1, 1, figsize=(12, 10))
    draw(ax2, rl_pl, f"FlexChip RL Best Placement (175K Steps)\n"
         f"HPWL = {rl_hpwl:.0f} mm | 112 Components | 40x40 Grid")
    plt.tight_layout()
    
    path2 = os.path.join(data_dir, "layout_rl_best.png")
    fig2.savefig(path2, dpi=200, bbox_inches='tight')
    plt.close(fig2)
    print(f"Saved: {path2} ({os.path.getsize(path2)} bytes)")
    
    print("All done!")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print(f"ERROR: {e}")
        traceback.print_exc()
        sys.exit(1)
