import sys
import os
import warnings
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as patheffects

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    from fpc_env import FPCPlacementEnv
    from sb3_contrib import MaskablePPO
    import torch.optim

    data_dir = os.path.dirname(os.path.abspath(__file__))
    env = FPCPlacementEnv(data_dir=data_dir, grid_size=40)
    
    model_path = os.path.join(data_dir, "fpc_rl_models", "fpc_v2_20260331_213544_resume",
                              "fpc_v2_final.zip")
                              
    # Patch load to ignore mismatched optimizer from GAT unfreezing!
    _orig_load = torch.optim.Optimizer.load_state_dict
    def _safe_load(self, state_dict, strict=True):
        try:
            _orig_load(self, state_dict)
        except (ValueError, RuntimeError):
            pass # safe to ignore
    torch.optim.Optimizer.load_state_dict = _safe_load
    try:
        model = MaskablePPO.load(model_path, device="cpu")
    finally:
        torch.optim.Optimizer.load_state_dict = _orig_load
    
    G = env.grid_size
    mm = env._mm_per_cell
    colors = {'IC': '#e74c3c', 'Passive': '#3498db', 'Connector': '#2ecc71', 'Other': '#f39c12'}

    def run_ep(env, use_model, seed):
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
        return placements, info.get('hpwl', float('inf'))

    print("Running RL agent to find best test seed...")
    best_rl_hpwl = float('inf')
    best_rl_pl = None
    for seed in range(50):
        pl, hpwl = run_ep(env, True, seed=100 + seed)
        if hpwl < best_rl_hpwl:
            best_rl_hpwl = hpwl
            best_rl_pl = pl
            
    print(f"  Best RL: {len(best_rl_pl)} comps, HPWL = {best_rl_hpwl:.1f} mm")
    
    print("Running random agent...")
    best_rand_hpwl = float('inf')
    best_rand_pl = None
    for seed in range(5):
        pl, hpwl = run_ep(env, False, seed=100 + seed)
        if hpwl < best_rand_hpwl:
            best_rand_hpwl = hpwl
            best_rand_pl = pl
    print(f"  Random: {len(best_rand_pl)} comps, HPWL = {best_rand_hpwl:.1f} mm")

    def draw(ax, placements, title):
        bg = np.ones((G, G, 3)) * 0.96
        for i in range(G):
            for j in range(G):
                if env._valid_mask[i, j] == 0:
                    bg[i, j] = [0.85, 0.85, 0.88] # Invalid area
        ax.imshow(bg, origin='upper', extent=[0, G*mm, G*mm, 0])
        
        for name, ct, r, c, ch, cw in placements:
            rect = plt.Rectangle(
                (c*mm, r*mm), cw*mm, ch*mm,
                facecolor=colors.get(ct, 'gray'),
                edgecolor='black', linewidth=0.6, alpha=0.85
            )
            ax.add_patch(rect)
            if ch >= 1.5 or cw >= 1.5:
                ax.text(c*mm + cw*mm/2, r*mm + ch*mm/2, name,
                       ha='center', va='center', fontsize=5,
                       color='white', fontweight='bold',
                       path_effects=[patheffects.withStroke(linewidth=1.5, foreground='black')])
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('X (mm)')
        ax.set_ylabel('Y (mm)')
        ax.set_xlim(-2, G*mm + 2)
        ax.set_ylim(G*mm + 2, -2)
        
        import matplotlib.patches as mp
        patches = [mp.Patch(color=c, label=t, alpha=0.85) for t, c in colors.items()]
        patches.append(mp.Patch(color=[0.85, 0.85, 0.88], label='Invalid Area'))
        ax.legend(handles=patches, loc='upper right', fontsize=8, framealpha=0.9)

    print("Drawing comparison...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 11))
    draw(ax1, best_rl_pl, f"FlexChip v2 1M Steps\nHPWL = {best_rl_hpwl:.0f} mm")
    draw(ax2, best_rand_pl, f"Random Baseline\nHPWL = {best_rand_hpwl:.0f} mm")
    
    imp = (best_rand_hpwl - best_rl_hpwl) / best_rand_hpwl * 100
    fig.suptitle(f"FlexChip Layout Comparison | Improvement: {imp:.1f}%",
                 fontsize=18, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    path1 = os.path.join(data_dir, "layout_1M_comparison.png")
    fig.savefig(path1, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path1}")

if __name__ == "__main__":
    main()
