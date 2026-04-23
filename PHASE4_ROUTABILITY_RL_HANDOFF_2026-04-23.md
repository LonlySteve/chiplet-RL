# Phase 4 Routability/RL Handoff - 2026-04-23

这份文档用于交接给下一个 conversation。它整理了本轮对话的出发点、方法转向、参考文献、代码与实验成果、Abaqus stress 暂停原因、当前结论和下一步建议。

## 1. 总体背景

本项目是 FlexChip/FPC 光电可穿戴微系统的自动布局研究。早期主线继承了 AlphaChip/Circuit-Training 风格的强化学习布局思想：把元件布局看作 sequential placement，先用 HPWL 作为主要 reward，使 PPO 学会降低互连长度。

本轮对话中，我们重新审视了论文主线：原先想写成 `HPWL + Abaqus stress` 的多物理场可靠性布局优化，但后来发现当前 Abaqus stress 仿真可信度还没有完全想清楚，尤其是真实异形板几何和 Abaqus 求解域之间还有差距。因此，我们暂时把 Abaqus stress 从当前主线中降级为后续扩展，把更稳、更工程化、也更容易形成闭环的主线改成：

**AlphaChip-style RL placement -> HPWL-only -> HPWL + rule-aware routability -> 后续再扩展 stress/reliability。**

当前核心目标不是让 surrogate 成为最终裁判，而是让模型学会布局结构和 routability 表征，并把这种能力接入 PPO，使强化学习能产生更好的布局。

## 2. 参考文献和支撑逻辑

### 2.1 RL / AlphaChip 风格布局

- Mirhoseini et al., 2021, *A graph placement methodology for fast chip design*, Nature.  
  https://www.nature.com/articles/s41586-021-03544-w  
  支撑点：使用图神经网络和强化学习处理芯片 floorplanning/placement，说明 pretraining + RL policy 是合理的布局优化框架来源。

- Google Research Circuit Training / AlphaChip repository.  
  https://github.com/google-research/circuit_training  
  支撑点：开源框架强调预训练对 placement agent 的重要性，也对应我们当前“encoder 学会布局表征后迁移到 PPO”的路线。

### 2.2 为什么 HPWL 不够，需要 routability

- Zhao et al., 2026, *An analytical approach and fine-tuning strategy for PCB placement optimization*, Integration, the VLSI Journal.  
  https://doi.org/10.1016/j.vlsi.2025.102567  
  支撑点：PCB placement 结果影响 wirelength 和 overall routability；该论文使用 open-source router，并关注 routing completion rate。

- Wei et al., 2025, *An analytical placement algorithm with looking-ahead routing topology optimization*, Integration, the VLSI Journal.  
  https://doi.org/10.1016/j.vlsi.2024.102264  
  支撑点：指出 HPWL 和真实 routing wirelength/拓扑可能不一致，routability 需要独立建模。

- Cheng, Ho, Holtz, 2022, *Net Separation-Oriented Printed Circuit Board Placement via Margin Maximization* / NS-Place.  
  https://arxiv.org/abs/2210.14259  
  支撑点：PCB placement 可以用 routed wirelength、via count、DRV/DRC 等指标量化 routability，而不只是 HPWL。

### 2.3 Abaqus / mechanical reliability 后续扩展依据

- Saleh et al., 2021, *Bending Setups for Reliability Investigation of Flexible Electronics*, Micromachines.  
  https://doi.org/10.3390/mi12010078  
  支撑点：柔性电子可靠性需要关注弯折测试、应变、静态/动态 bending。

- Zhang, Shan, Su, 2021, *Impact reliability analysis of a rigid-flex PCB system under acceleration loads*, Microelectronics Reliability.  
  https://doi.org/10.1016/j.microrel.2021.114374  
  支撑点：rigid-flex PCB microsystem 的应力分布与刚度分布、布局有关，可用 FEM/Abaqus 研究。

- Salahouelhadj et al., 2014, *Reliability of thermally stressed rigid-flex printed circuit boards for High Density Interconnect applications*, Microelectronics Reliability.  
  https://doi.org/10.1016/j.microrel.2013.08.005  
  支撑点：rigid-flex PCB 在热载荷下存在可靠性问题，材料 CTE mismatch、铜结构应力/应变是关键。

## 3. 为什么暂停 Abaqus stress 主线

我们没有否定 Abaqus stress 方向，而是把它暂时从主线中降级，原因如下：

1. 当前 v3 Abaqus pipeline 已经能跑 mesh20、mesh15、region score、surrogate、RL/off-policy、Abaqus sanity check 等闭环，但它更适合作为 ranking-oriented engineering proxy，而不是直接作为“高保真异形 FPC 机械可靠性”的最终真值。

2. 在可视化和代码检查中发现，当前 Abaqus shell 求解域更接近 square-envelope shell proxy，不是完整的 true irregular-board geometry。也就是说，它可以支持候选筛选和趋势判断，但用于论文强 claim 时需要更谨慎。

3. 用户希望先把更稳、更可解释的 PCB/FPC 布局指标打磨好。因此本轮转向 rule-aware routability，把 stress/reliability 作为未来 mechanical extension。

当前建议的论文叙事口径：

**主线：AlphaChip-inspired RL for HPWL + rule-aware routability placement。**  
**扩展：Abaqus-backed stress/reliability is under development and currently paused pending true irregular-board FEA validation。**

后续若恢复 Abaqus stress，建议先做：

- true irregular-board shell/solid geometry；
- actual ODB stress contour 导出；
- mesh20 vs mesh15 vs geometry sensitivity；
- hotspot 稳定性；
- 与真实板边、keepout、局部封装刚度坐标统一。

## 4. AD 文件和 rule-aware routability 输入

用户提供了 Altium Designer 相关文件，位于本地：

- `hwrul/HW_V2.4.pcbdoc`
- `hwrul/HW_V2.4.PcbLib`
- `hwrul/HW_V2.4.RUL`
- `wandai_data/wandai_data/Netlist_HW_V2.4_2026-03-27.net`
- `wandai_data/wandai_data/BOM_HW_V2.4_HW_V2.4_2026-03-27.xlsx`
- `wandai_data/wandai_data/DXF_HW_V2.4_2026-03-27_AutoCAD2007.dxf`

这些原始设计文件已经被 `.gitignore` 排除，没有进 Git。

### RUL 规则解析

新增脚本：

- `fpc_preprocess/fpc_preprocess/parse_altium_rul_rules.py`

生成过的结果目录：

- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/hw_v24_routing_rules/`

解析出的关键规则包括：

- 线宽：主规则大致 `min 5 mil / preferred 10 mil / max 100 mil`，另有 `min 8 mil` 规则；
- 间距：主规则包括 `3.1 mil`、`6 mil`；
- via：约 `15.748 mil` 外径 / `7.874 mil` 孔径；
- 板边/cutout clearance：约 `10 mil`；
- 差分对 gap：约 `6 mil`；
- routing topology：`Shortest`。

### PcbDoc 几何解析

新增脚本：

- `fpc_preprocess/fpc_preprocess/parse_altium_pcbdoc_geometry.py`

生成过的结果目录：

- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/hw_v24_pcb_geometry/`

第一版抽取到：

- `112` components
- `350` pads
- `400` vias
- `52` keepouts

示例信息：

- `U7 / PHY6222(HW)`：约 `52` pads，footprint 包络约 `5.07 x 5.00 mm`；
- `U4 / DFN-4`：`5` pads；
- `C0201`：`2` pads。

注意：这版主要吃 `PcbDoc` 中放置后的几何，`PcbLib` 还没有完整解析。后续如果要更高精度封装几何，可进一步解析/导出 PcbLib 或 ODB++/IPC-2581。

## 5. Routability score 的定义

参考文献中的“硬真值” routability 指标通常包括：

- routing completion rate；
- routed wirelength；
- via count；
- DRC/DRV violations。

但当前还没有接真实 router，所以本轮先建立了一个 **rule-aware proxy**，目标是比原来的粗 proxy 更贴近真实 PCB 规则。

当前 `route_score` 越低越好，核心由四项组成：

- `overflow_sum`：整体拥塞总量；
- `overflow_p95`：高拥塞区域的典型严重程度；
- `overflow_max`：最堵位置的严重程度；
- `escape_penalty`：连接器/大芯片/密集 pad 周边逃线难度。

聚合公式：

```text
route_score =
  0.35 * overflow_sum_pct
+ 0.25 * overflow_p95_pct
+ 0.20 * overflow_max_pct
+ 0.20 * escape_penalty_pct
```

`*_pct` 是基于参考数据集的 percentile 归一化。  
现在 v2 rule-aware 版本已经使用：

- Altium RUL 中的线宽、线距、via、板边 clearance；
- PcbDoc 解析出的 footprint 包络、pad_count、pad_density、min pad pitch、local keepout；
- netlist graph；
- board/canvas occupancy。

核心代码：

- `fpc_preprocess/fpc_preprocess/routability_metrics.py`
- `fpc_preprocess/fpc_preprocess/build_routability_dataset.py`

## 6. Routability 数据集和 GNN surrogate

### v1 baseline

先用当前 v3 layout 库做了第一版 routability dataset：

- `569` unique layouts；
- `551` grouped families；
- GNN baseline 能跑通，但较弱；
- test Spearman 约 `0.327`，pairwise 约 `0.611`。

结论：证明路线可行，但模型不够强。

### 8602 pretrain 数据桥接

用户提醒之前已有 `8602` 个 layout。于是将：

- `placements_dataset.json`

桥接成 layout_v1 风格，新增脚本：

- `fpc_preprocess/fpc_preprocess/bridge_pretrain_placements_to_layout_v1.py`

结果：

- `8602` 预训练数据提供弱先验；
- pretrain -> finetune 改善 MAE 和 top-k 一部分，但全局排序未必更强；
- 结论是：大数据有价值，但有 domain gap，不能简单全混。

### rule-aware v2 全量数据集

使用真实 AD 规则和 PcbDoc 几何后，重建了 v2 rule-aware dataset：

- 数据目录：`stress_pipeline_v3_reliability/routability_dataset_v2_ruleaware/`
- `9171` samples；
- `9153` grouped families；
- 节点特征升级到 `14` 维；
- 关键特征包括位置、尺寸、面积、pin_degree、boundary_dist、local_density、component type、pad_count、pad_density。

### GNN surrogate

训练脚本：

- `fpc_preprocess/fpc_preprocess/train_routability_surrogate.py`

模型结构：

- GATConv x 3；
- global_mean_pool + global_max_pool；
- MLP 输出标量 `route_score`；
- loss 以 SmoothL1 为主；
- best model 选择用 `val_spearman + 0.5 * val_top10_overlap`。

单 seed 结果：

- val Spearman: `0.736`
- test Spearman: `0.716`
- test pairwise accuracy: `0.763`
- test low-risk top-10 overlap: `0.50`
- test low-risk top-20 overlap: `0.40`

对比 HPWL-only proxy：

- HPWL 作为 routability proxy 的 test Spearman 约 `0.192`
- pairwise 约 `0.563`
- top-10 overlap `0.00`

这说明 rule-aware routability 不是 HPWL 的换皮。

### grouped split 多 seed 稳定性

运行脚本：

- `fpc_preprocess/fpc_preprocess/run_routability_grouped_split_sweep.py`

结果大致：

- test Spearman mean `0.703`, std `0.018`
- test pairwise mean `0.757`, std `0.007`
- test MAE mean `0.088`, std `0.003`
- test top-10 overlap mean `0.36`, std `0.16`

解释：

- 全局排序和 pairwise 能力稳定；
- top-10 最优候选命中波动较大；
- 但本阶段目标不是让 surrogate 成为最终 ranker，而是让 encoder 学到布局/routability 表征，后续迁移给 PPO。

## 7. PPO 中接入 direct route_score

核心修改：

- `fpc_preprocess/fpc_preprocess/fpc_env.py`
- `fpc_preprocess/fpc_preprocess/train_fpc_rl.py`
- `fpc_preprocess/fpc_preprocess/probe_rl_routability_scores.py`
- `fpc_preprocess/fpc_preprocess/run_online_ppo_routability_reward_smoke.py`
- `fpc_preprocess/fpc_preprocess/run_online_ppo_routability_reward_30k_probe.py`

当前 reward 结构：

HPWL：

- dense step reward: `-delta_hpwl / 200 * hpwl_reward_weight`
- final reward: `-final_hpwl / 3000 * hpwl_reward_weight`
- 当前 `hpwl_reward_weight = 1.0`

Routability：

- terminal penalty: `-route_reward_weight * clip(route_score / route_reward_reference)`
- 当前常用 `route_reward_weight = 0.05`
- `route_reward_reference = 0.5`
- `route_reward_clip = 2.0`

解释：当前 reward 仍然明显偏 HPWL，routability 是轻量纠偏项。

### direct route_score smoke

4096 step smoke：

- deterministic route_score 有小幅改善；
- HPWL 有轻微代价；
- stochastic probe 中 best candidate 改善，但整体分布不稳。

30k x 3 seeds：

- base mean route_score: `0.62853`
- treated pooled mean route_score: `0.62363`
- 改善约 `0.78%`
- base best route_score: `0.55810`
- treated best route_score: `0.54428`
- mean HPWL 变差约 `3.97%`

解释：`HPWL + routability` 已经开始移动策略分布，但幅度 modest，且 tradeoff 明显。

## 8. Encoder transfer 到 PPO

用户明确指出：目标不是只做精确 surrogate ranking，而是让 GNN encoder 学会 routability 表征，再迁移到 PPO。

新增/修改：

- `fpc_preprocess/fpc_preprocess/gnn_encoder.py`
  - 增加 `RouteAwareGNNEncoder`
- `fpc_preprocess/fpc_preprocess/train_fpc_rl.py`
  - 支持 `--gat-variant legacy|route_v2`
  - 支持加载 route-aware backbone
- `fpc_preprocess/fpc_preprocess/routability_metrics.py`
  - 增加构建 PPO 静态 route-aware node features 的 helper
- `fpc_preprocess/fpc_preprocess/run_online_ppo_routability_transfer_smoke.py`

smoke / 50k / 100k 结论：

- route_v2 encoder 能接入 PPO；
- 短程里 transfer 有时 route_score 略好，但不稳定；
- 50k、100k 仍不清晰优于 scratch；
- 关键原因是这些实验从新 PPO 开始，不是从旧强 HPWL policy 继续；与旧 `900` HPWL 结果不是同口径比较。

## 9. 2M 复原性实验：pure HPWL vs HPWL + routability

用户提出公平复现实验：

> 同样训练预算、同样起点，一个 pure HPWL，一个 HPWL + routability，都是 2M steps，检查能不能复现之前 900 左右效果。

新增 runner：

- `fpc_preprocess/fpc_preprocess/run_repro_hpwl_vs_routability_2m.py`

训练设定：

- seed: `42`
- device: CUDA
- n_envs: `4`
- n_steps: `4096`
- batch_size: `128`
- legacy GAT 起点
- 三段 schedule:
  - 500k @ `3e-4`
  - 500k @ `1e-4`
  - 1M @ `5e-5`
- pure HPWL: `route_reward_weight = 0.0`
- HPWL + routability: `route_reward_weight = 0.05`

中途 C 盘空间满过一次。后来：

- 删除中间 checkpoint；
- 清理老训练目录；
- 将 checkpoint save frequency 从 `10k` 调到 `50k`；
- 从 `hpwl_plus_routability` 的 stage1 final 继续跑完。

最终结果目录：

- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_repro_hpwl_vs_routability_2m_seed42/`

最终结果：

| arm | deterministic HPWL | deterministic route_score | stochastic mean HPWL | stochastic mean route_score |
|---|---:|---:|---:|---:|
| pure_hpwl | `908.16` | `0.42642` | `1002.91` | `0.70833` |
| hpwl_plus_routability | `867.63` | `0.42167` | `954.90` | `0.78779` |

旧参考：

- old HPWL 2M reference: `989.52`

结论：

1. `pure_hpwl` 成功复现了旧主线 900 左右结果，而且 deterministic 主解更低。
2. `HPWL + routability` 在 deterministic 主解上同时改善了 HPWL 和 route_score。
3. 但 `HPWL + routability` 的 stochastic candidate pool 平均 route_score 变差，说明当前 reward 还没有稳定改善整个候选分布，可能放大了坏尾部。

最准确的解释：

**当前 `route_reward_weight=0.05` 不会破坏主解，甚至让 greedy/deterministic 主解更强；但它还没有把 stochastic layout distribution 的 routability 一起推好。**

## 10. Git 仓库状态

本轮最后建立了本地 Git 仓库，方便后续分支和回溯。

仓库根目录：

```text
C:\Users\钱成城\Desktop\1
```

当前分支：

```text
main
```

首个提交：

```text
73effdf Initial import of FlexChip code and research docs
```

本地 Git 用户配置：

```text
user.name = Codex Local
user.email = codex-local@example.com
```

远端 remote：

```text
未配置
```

`.gitignore` 已排除：

- raw AD files: `hwrul/`, `wandai_data/`
- training models/logs
- Abaqus outputs
- generated datasets
- figures/images
- large binary artifacts

注意：

- 目前 Git 只记录代码、脚本、文档、小配置；
- 大模型、Abaqus 数据、routability dataset 等仍在本地但不进 Git；
- 后续如需上传 GitHub/GitLab，需要手动添加 remote。

常用命令：

```powershell
git status
git checkout -b idea/new-reward
git add .
git commit -m "Try new routability reward"
git log --oneline --graph
```

## 11. 重要代码文件清单

### RL / PPO

- `fpc_preprocess/fpc_preprocess/fpc_env.py`
- `fpc_preprocess/fpc_preprocess/train_fpc_rl.py`
- `fpc_preprocess/fpc_preprocess/gnn_encoder.py`
- `fpc_preprocess/fpc_preprocess/layout_source_utils.py`

### Routability

- `fpc_preprocess/fpc_preprocess/routability_metrics.py`
- `fpc_preprocess/fpc_preprocess/build_routability_dataset.py`
- `fpc_preprocess/fpc_preprocess/train_routability_surrogate.py`
- `fpc_preprocess/fpc_preprocess/run_routability_grouped_split_sweep.py`
- `fpc_preprocess/fpc_preprocess/probe_rl_routability_scores.py`

### AD/PCB 解析

- `fpc_preprocess/fpc_preprocess/parse_altium_rul_rules.py`
- `fpc_preprocess/fpc_preprocess/parse_altium_pcbdoc_geometry.py`
- `fpc_preprocess/fpc_preprocess/parse_netlist.py`
- `fpc_preprocess/fpc_preprocess/parse_bom.py`
- `fpc_preprocess/fpc_preprocess/parse_dxf_mask.py`

### 关键实验 runner

- `fpc_preprocess/fpc_preprocess/run_online_ppo_routability_reward_30k_probe.py`
- `fpc_preprocess/fpc_preprocess/run_online_ppo_routability_transfer_smoke.py`
- `fpc_preprocess/fpc_preprocess/run_repro_hpwl_vs_routability_2m.py`

### Abaqus / stress 暂存但保留

- `fpc_preprocess/fpc_preprocess/run_abaqus_batch.py`
- `fpc_preprocess/fpc_preprocess/stress_surrogate_preprocess.py`
- `fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/scripts/*.ps1`
- `PHASE4_V3_RELIABILITY_HANDOFF.md`
- `PHASE4_V3K_LONGER_PPO_STRESS_BASIN_PLAN.md`

## 12. 当前科研结论

### 已经比较稳的结论

1. HPWL-only PPO 在 2M steps 下能稳定复现 900 左右甚至更低的主解。
2. HPWL 不能替代 routability；rule-aware route_score 学到的是 HPWL 之外的信息。
3. rule-aware GNN surrogate 有稳定的全局排序能力，说明 encoder 确实学到了布局/routing 结构。
4. `HPWL + direct route_score` reward 可以影响 PPO 策略，但当前权重和归一化还没有让 stochastic candidate pool 全面变好。
5. Deterministic 主解和 stochastic candidate distribution 必须分开评估。

### 还不能过度宣称的内容

1. 不能说当前 route_score 等价于真实 router routability。它还是 proxy。
2. 不能说当前 `HPWL + routability` 已经全面优于 `pure HPWL`。它主解更好，但候选池 route tail 更差。
3. 不能把当前 Abaqus v3 stress 直接称为完整高保真异形板 FEA。应力主线需要几何和 mesh sanity 进一步补强。
4. 不能把 GNN surrogate 的 top-10 overlap 当成唯一成功指标，因为当前目的更多是 encoder 表征迁移。

## 13. 下一步建议

### Step 1: 后处理分析 2M 结果

重点看：

- 为什么 `hpwl_plus_routability` deterministic 更好；
- 为什么 stochastic route_score mean 更差；
- 是否存在少数极差 route_score 样本拉高均值；
- route_score 的四个 raw metrics 中，到底是 `overflow` 变差还是 `escape_penalty` 变差；
- stochastic top-k best 是否其实不差，只是 tail 坏。

建议输出：

- route_score histogram；
- HPWL-route_score scatter；
- top/bottom layout 可视化；
- raw metric decomposition。

### Step 2: reward 设计微调

不要盲目加训练时长，先调 reward：

- `route_reward_weight`: `0.05 -> 0.10 -> 0.15`
- 尝试 route tail penalty：只惩罚 route_score 超过某阈值的 bad tail；
- 尝试降低 HPWL weight 或增加 routability shaping；
- 尝试把 terminal route penalty 改成 percentile threshold penalty，避免平均分被某些分布形态误导。

### Step 3: 真实 router sanity / calibration

如果想把 routability 写进论文更硬，后面需要至少一个小规模真实 router 校准集：

- 固定层数、线宽线距、via、keepout、connector escape 规则；
- 对 `50-200` 个 layout 计算：
  - routing completion rate；
  - routed wirelength；
  - via count；
  - DRC/DRV；
- 看 rule-aware route_score 与这些真实指标是否相关。

### Step 4: 论文主线建议

当前更稳的 paper story：

**An AlphaChip-inspired RL placement framework for FPC/chiplet microsystems, extended from HPWL-only optimization to rule-aware routability-aware placement using AD-rule-derived proxy labels and GNN/PPO learning.**

Abaqus stress/reliability 可放在 discussion/future work 或作为 preliminary extension，而不是当前主 claim。

### Step 5: Git workflow

下一个 conversation 开始前建议先：

```powershell
git status
git checkout -b analysis/routability-2m-postprocess
```

然后所有后处理脚本和分析文档都在 branch 上做，避免污染 `main`。

