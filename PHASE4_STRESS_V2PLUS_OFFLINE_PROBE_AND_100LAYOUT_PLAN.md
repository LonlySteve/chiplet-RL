# FlexChip Phase 4 Stress V2+ Offline Probe 与 100-Layout 扩样计划

最后更新：2026-04-12

## 1. 本轮 offline probe 结论

本轮使用 `30 layouts x 4 loads` layered-shell v2+ pilot 训练出的两个候选 surrogate：

| 候选模型 | 定位 | 路径 |
|---|---|---|
| `train123_split17` | best by validation RMSE | `fpc_preprocess/fpc_preprocess/stress_pipeline_layered_v2plus_pilot_30layouts_4loads/analysis/surrogate_retrain_v2plus_pilot30/models/train123_split17` |
| `train123_split23` | best balanced by Spearman | `fpc_preprocess/fpc_preprocess/stress_pipeline_layered_v2plus_pilot_30layouts_4loads/analysis/surrogate_retrain_v2plus_pilot30/models/train123_split23` |

为了避免模型间对比混入采样噪声，本轮新增了 paired probe：

```text
先固定采样同一批 random 50 + rl_2m stochastic 50 layouts
再用 train123_split17 / train123_split23 同时打分
```

输出目录：

```text
fpc_preprocess/fpc_preprocess/stress_pipeline_layered_v2plus_pilot_30layouts_4loads/analysis/offline_probe_v2plus_paired/
```

核心结果：

| 指标 | `train123_split17` | `train123_split23` | 解释 |
|---|---:|---:|---|
| `rl_2m` vs `random` HPWL mean delta | `-65.80%` | `-65.80%` | RL 布局显著降低 HPWL |
| `rl_2m` vs `random` placement quality delta | `+47.86%` | `+47.86%` | RL 布局质量显著更好 |
| `rl_2m` vs `random` stress score delta | `-7.12%` | `-17.22%` | 两个 surrogate 都认为 RL 布局 stress 风险更低 |
| random stress span | `0.0786` | `0.1057` | 没有塌成常数 |
| rl_2m stress span | `0.0338` | `0.0915` | 没有塌成常数，但 split17 的 rl span 偏窄 |
| random 模型间 score corr | `0.5617` | - | 中等一致 |
| rl_2m 模型间 score corr | `0.7232` | - | 较好一致 |

判定：

```text
Stable enough for small-weight reward smoke: True
Direct reward integration recommended: False
```

我的解释是：可以设计小权重 reward smoke，但还不建议把 stress reward 作为主线正式项。更稳妥的下一步，是先做 `100 layouts x 4-6 loads` 扩样，把 surrogate 的泛化性再往前推一档。

## 2. 新增脚本

已新增：

```text
fpc_preprocess/fpc_preprocess/run_stress_v2plus_offline_probe.py
```

用途：

```text
同一批布局，多模型 paired 打分
输出 hpwl_mm / placement_quality / stress_score_v2plus
输出 random vs rl_2m 趋势
输出模型间一致性
```

本轮执行配置：

| 参数 | 值 |
|---|---|
| `--sources` | `random,rl_2m` |
| `--num-layouts` | `50` |
| `--rl-policy-mode` | `stochastic` |
| `--model-labels` | `train123_split17,train123_split23` |
| `--stress-probe-loads` | `load_cases_layered_v2plus_pilot4.csv` |
| `--stress-probe-device` | `cpu` |

## 3. 100-layout 扩样目标

新一轮扩样的目标不是直接上 RL reward，而是回答三个问题：

1. 当 layout 数从 `30` 提到 `100` 后，risk label v2+ 的 top/bottom ranking 是否更稳。
2. surrogate 的 repeated grouped split 是否继续保持非塌缩预测 span。
3. stress_score_v2plus 与 HPWL / placement quality 的关系是否保持“相关但不等价”。

推荐目录：

```text
fpc_preprocess/fpc_preprocess/stress_pipeline_layered_v2plus_pilot_100layouts_6loads/
  inputs/
    layouts/
    load_cases/
    job_manifest/
  runs_layered_v2plus_100layouts/
  aggregated_layered_v2plus_100layouts/
  risk_labels_v2plus_100layouts/
  surrogate_dataset_risk_label_v2plus_100layouts/
  analysis/
```

该目录骨架已经创建。

## 4. Layout 设计

推荐主集：

| source | 数量 | 说明 |
|---|---:|---|
| `random` | `50` | 覆盖广泛几何空间，保留坏布局、高应力候选 |
| `rl_2m stochastic` | `50` | 覆盖优化器真实会访问的高质量布局区域 |
| 合计 | `100` | 主实验 layout set |

推荐 spare：

| source | 数量 | 用途 |
|---|---:|---|
| `random` | `5` | solver fail 或区域集异常时补位 |
| `rl_2m stochastic` | `5` | solver fail 或区域集异常时补位 |

如果时间允许，更理想的选择策略是先导出候选池：

```text
random 200 candidates
rl_2m stochastic 200 candidates
```

然后按 HPWL quantile、connector/IC 区域覆盖、layout compactness、offline stress disagreement 做分层抽样。这样比直接取前 50 个更有信息量。

## 5. Load 设计

推荐采用 staged load plan：

| 阶段 | loads | jobs | 目的 |
|---|---:|---:|---|
| Stage A | `4` | `100 x 4 = 400` | 与 30-layout pilot 对齐，优先扩大 layout diversity |
| Stage B | `+2` | `100 x 2 = 200` | 如果 Stage A 稳定，再补 load diversity |
| 合计 | `6` | `600` | 下一轮正式 surrogate 数据基础 |

Stage A 直接沿用当前 4 loads：

| load_id | 类型 | 说明 |
|---|---|---|
| `load_typ_001` | typical | 单轴 typical bending |
| `load_typ_002` | typical | 弱双轴 typical bending |
| `load_per_001` | perturb | 四角支撑 + 材料扰动 |
| `load_ext_001` | extreme | 单边夹持 + 中等双轴挑战 |

Stage B 建议新增：

| load_id | `k_x_1_per_mm` | `k_y_1_per_mm` | `bc_type` | `t_sub_scale` | `E_sub_scale` | `E_pkg_scale` | 用途 |
|---|---:|---:|---|---:|---:|---:|---|
| `load_per_002` | `0.0700` | `0.0150` | `four_corner_support` | `1.030` | `1.050` | `0.950` | 低曲率 + 材料扰动，检查非极端泛化 |
| `load_ext_002` | `0.1500` | `-0.0150` | `one_edge_clamped` | `0.920` | `1.000` | `1.150` | 更强极端挑战，检查 high-risk ranking |

## 6. Abaqus 参数表

| 参数 | 推荐值 | 说明 |
|---|---|---|
| `builder_mode` | `built_in_layered_shell` | 延续当前 v2+ 主线 |
| `material_version` | `02` | 延续当前材料参数 |
| `mesh_version` | `03_layered_v2plus_100layout` | 与 30-layout pilot 区分 |
| `mesh_size_mm` | `5.0` | 先保持可控求解成本 |
| `base_substrate_thickness_mm` | `0.10` | 延续当前层合壳等效厚度 |
| `bend_scale` | `0.02` | 延续当前已跑通配置 |
| `step_initial_inc` | `0.02` | 当前稳定 |
| `step_total_time` | `1.0` | 当前稳定 |
| `step_min_inc` | `1e-7` | 当前稳定 |
| `step_max_inc` | `0.05` | 当前稳定 |
| `step_stabilize_dissipation` | `5e-4` | 当前稳定 |
| `solver_timeout_s` | `1200` | 每 job 20 分钟上限 |
| `post_timeout_s` | `600` | ODB 后处理 10 分钟上限 |
| `cpus` | `1` | 先保持可复现和许可证压力可控 |

## 7. 推荐执行顺序

### Step 0. Smoke before full run

先抽：

```text
5 layouts x 6 loads = 30 jobs
```

通过条件：

```text
solver success >= 95%
missing metric count = 0
ODB audit: S and strain fields present
region labels: ic / connector / interface 非空
```

### Step 1. Stage A full run

```text
100 layouts x 4 loads = 400 jobs
```

目的：

```text
优先确认 layout 扩样是否显著提高 ranking/surrogate stability
```

### Step 2. Stage A analysis

执行：

```text
build_stress_dataset.py
stress_risk_labels.py
analyze_risk_label_v2_ranking_stability.py
build_stress_surrogate_dataset.py
evaluate_risk_label_v2_surrogate_split_stability.py
```

门槛：

| 指标 | 建议门槛 |
|---|---:|
| shared-load Spearman mean | `>= 0.95` |
| independent bootstrap Spearman mean | `>= 0.75` |
| surrogate val/test Spearman mean | `>= 0.55 / 0.50` |
| pred score span collapse count | `0` |
| val/test top3 overlap mean | `>= 2.0 / 2.0` |
| val/test bottom3 overlap mean | `>= 2.0 / 2.0` |

### Step 3. Stage B load expansion

如果 Stage A 通过，再补：

```text
100 layouts x 2 new loads = 200 jobs
```

然后重新生成：

```text
100 layouts x 6 loads = 600 response rows
```

### Step 4. RL stress reward smoke

只有在 Stage A/B surrogate 继续稳定后，再做：

```text
stress_reward_weight = 0.005
stress_reward_weight = 0.01
stress_reward_weight = 0.02
```

决策门槛：

```text
stress mean 稳定下降
HPWL mean 退化 <= 1%
placement_quality 不显著下降
rollout stress_score_v2plus span 不塌缩
```

## 8. 当前建议

基于 paired offline probe，本项目现在可以进入 `100 layouts x 4 loads` 的 Stage A 扩样准备。

我建议下一步先做：

```text
导出 50 random + 50 rl_2m stochastic + 10 spare layouts
生成 6-load CSV
先做 5 layouts x 6 loads smoke
```

不要立刻开 600 jobs。我们先用 30 jobs smoke 检查新增 load case，确认 deck/ODB/field audit 没问题后，再跑 400-job Stage A。
