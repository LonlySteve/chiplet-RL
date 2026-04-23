import os
import glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from tbparse import SummaryReader

def get_scalars(log_dir):
    tb_dirs = glob.glob(os.path.join(log_dir, "MaskablePPO_*"))
    if not tb_dirs:
        return pd.DataFrame()
    reader = SummaryReader(tb_dirs[0])
    return reader.scalars

def main():
    log_base = r"C:\Users\钱成城\Desktop\1\fpc_preprocess\fpc_preprocess\fpc_rl_logs"
    dir1 = os.path.join(log_base, "fpc_v2_20260331_195018")
    dir2 = os.path.join(log_base, "fpc_v2_20260331_213544_resume")
    dir3 = os.path.join(log_base, "fpc_v2_20260401_215309_resume")
    
    df1 = get_scalars(dir1)
    df2 = get_scalars(dir2)
    df3 = get_scalars(dir3)
    
    if df3.empty:
        print("Run 3 logs not found.")
        return
        
    df2['step'] += 500000
    df3['step'] += 1000000 
    
    df = pd.concat([df1, df2, df3], ignore_index=True)
    
    print("=== Training Metrics (2M Steps) ===")
    hpwl = df[df['tag'] == 'custom/mean_hpwl'].sort_values('step')
    for _, row in hpwl[hpwl['step'] >= 1000000][::5].iterrows():
        print(f"{int(row['step']):>7d} steps: HPWL = {row['value']:.1f}")
        
    best_idx = hpwl['value'].idxmin()
    best_step = hpwl.loc[best_idx, 'step']
    best_val = hpwl.loc[best_idx, 'value']
    print(f"\n🏆 Overall Best HPWL: {best_val:.1f} at {int(best_step)} steps")
    
    # Plot complete training curves
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(hpwl['step'], hpwl['value'], alpha=0.3, color='#2196F3', label='Raw Mean HPWL')
    
    # Smoothed
    window = max(5, len(hpwl) // 30)
    smooth = hpwl['value'].rolling(window, center=True).mean()
    ax.plot(hpwl['step'], smooth, linewidth=2.5, color='#e74c3c', label='Smoothed HPWL')
    
    # Annotations
    ax.axvline(x=50000, color='green', linestyle=':', alpha=0.5, label='GAT Unfrozen')
    ax.axvline(x=500000, color='purple', linestyle='--', alpha=0.5, label='Resume (lr=1e-4)')
    ax.axvline(x=1000000, color='orange', linestyle='dashdot', alpha=0.8, label='Resume (lr=5e-5)')
    
    ax.plot(best_step, best_val, '*', markersize=18, color='#4CAF50', 
             label=f'Global Best: {best_val:.0f}mm ({int(best_step//1000)}K)')
             
    ax.set_title('FlexChip v2 Pipeline: HPWL Evolution (2 Million Steps)', fontsize=15, fontweight='bold')
    ax.set_xlabel('Training Steps', fontsize=12)
    ax.set_ylabel('HPWL (mm)', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, max(hpwl['step']) * 1.05)
    ax.legend(loc='upper right', framealpha=0.9)
    
    out_path = "v2_hpwl_2M_steps.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved to: {out_path}")

if __name__ == "__main__":
    main()
