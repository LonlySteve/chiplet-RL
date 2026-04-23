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
    
    df1 = get_scalars(dir1)
    df2 = get_scalars(dir2)
    
    if df2.empty:
        print("Run 2 logs not found.")
        return
        
    # Offset the steps for Phase 2
    df2['step'] += 500000
    
    df = pd.concat([df1, df2], ignore_index=True)
    
    print("=== Training Metrics ===")
    hpwl = df[df['tag'] == 'custom/mean_hpwl'].sort_values('step')
    for _, row in hpwl[hpwl['step'] >= 500000][::5].iterrows():  # print every 5th log for brevity
        print(f"{int(row['step']):>7d} steps: HPWL = {row['value']:.1f}")
        
    best_idx = hpwl['value'].idxmin()
    best_step = hpwl.loc[best_idx, 'step']
    best_val = hpwl.loc[best_idx, 'value']
    print(f"\n🏆 Overall Best HPWL: {best_val:.1f} at {int(best_step)} steps")
    
    # Plot complete training curves
    plt.figure(figsize=(12, 6))
    plt.plot(hpwl['step'], hpwl['value'], alpha=0.4, color='#2196F3', label='Raw Mean HPWL')
    
    # Smoothed
    window = max(3, len(hpwl) // 20)
    smooth = hpwl['value'].rolling(window, center=True).mean()
    plt.plot(hpwl['step'], smooth, linewidth=2, color='#e74c3c', label='Smoothed HPWL')
    
    # Annotations
    plt.axvline(x=500000, color='purple', linestyle='--', alpha=0.5, label='Resume (lr=1e-4)')
    plt.axvline(x=50000, color='green', linestyle=':', alpha=0.5, label='GAT Unfrozen')
    
    plt.plot(best_step, best_val, '*', markersize=15, color='#4CAF50', 
             label=f'Global Best: {best_val:.0f}mm ({int(best_step//1000)}K)')
             
    plt.title('FlexChip v2 Pipeline: HPWL Evolution (1 Million Steps)', fontsize=14)
    plt.xlabel('Training Steps', fontsize=12)
    plt.ylabel('HPWL (mm)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right')
    
    out_path = "v2_hpwl_1M_steps.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved to: {out_path}")

if __name__ == "__main__":
    main()
