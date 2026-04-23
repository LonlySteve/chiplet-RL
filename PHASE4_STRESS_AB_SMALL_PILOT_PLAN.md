# FlexChip Phase 4 A/B 小型真实 Pilot 方案

最后更新：2026-04-09

## 1. 这轮 Pilot 要回答什么问题

这轮 A/B 小 pilot 的目标不是继续盲目扩数据量，而是回答一个更关键的问题：

在当前可脚本化的 Abaqus 壳模型框架下，仅通过提高网格分辨率，是否能够让应力标签对布局差异更敏感，从而提升 surrogate 的排序稳定性？

如果答案是：

- 是：下一轮中型真实 pilot 就优先采用更细网格配置
- 否：说明瓶颈不主要在当前网格粗细，而在建模保真度本身，需要优先推进分层壳 / 层间建模，而不是继续堆样本

这轮 pilot 仍然只考虑机械应力，不接 RL reward。

---

## 2. 设计原则

为了让 A/B 结论可信，这轮实验只改变一个核心变量：

- A 组：当前基线仿真配置
- B 组：仅提升网格分辨率的 refined 配置

以下内容必须保持一致：

- 同一批 layout
- 同一批 load case
- 同一风险聚合公式
- 同一后处理阈值
- 同一 surrogate 训练配置

这样最后看到的差异，才能主要归因于仿真分辨率，而不是别的因素。

---

## 3. 推荐实验矩阵

### 3.1 Layout 集

推荐使用 `10` 个布局：

- `5` 个 `random`
- `5` 个 `rl_2m` stochastic

原因：

- `random` 提供布局多样性
- `rl_2m stochastic` 更接近后续优化器真正会访问的高价值区域
- `10` 个 layout 足够看出排序差异，同时总 Abaqus 预算仍然可控

### 3.2 Load 集

推荐使用 `4` 个载荷：

- `2` 个 `typical`
- `1` 个 `extreme`
- `1` 个 `perturb`

原因：

- 仍然覆盖典型/极限/扰动三层
- 单 layout 的工况数不宜过少，否则 robust score 太不稳定
- `4` 个 load 在小 pilot 里已经足够看出 layout-level risk 差异

### 3.3 总预算

- 单臂：`10 layouts x 4 loads = 40 jobs`
- A/B 合计：`80 jobs`

这轮规模适合作为“是否值得升级默认仿真配置”的决策实验。

---

## 4. A/B 两组配置

### 4.1 当前约束

基于当前代码，`run_abaqus_batch.py` 已经稳定支持的是：

- built-in shell builder
- `S4R` 壳单元
- 单层等效壳建模
- 网格尺寸、等效厚度、bend scale 的参数化

因此这轮 A/B 的“改进组”应当定义为：

- 不改 builder family
- 不改 load family
- 只改 mesh refinement

### 4.2 A/B 参数表

| 维度 | A 组 Baseline | B 组 Refined | 说明 |
|---|---|---|---|
| `builder_mode` | `built_in_shell` | `built_in_shell` | 保持一致 |
| `element family` | `S4R` | `S4R` | 当前内置 deck 约束 |
| `material_version` | `01` | `01` | 先不混入材料变量 |
| `mesh_version` | `01` | `02_refined` | 仅作标签区分 |
| `mesh_size_mm` | `5.0` | `2.0` | 这轮核心 A/B 变量 |
| `base_substrate_thickness_mm` | `0.10` | `0.10` | 保持一致 |
| `bend_scale` | `0.02` | `0.02` | 保持一致 |
| `cpus` | `1` | `1` | 避免把运行差异混到并行设置里 |
| `postprocess` | 开启 | 开启 | 两臂一致 |
| `risk_config` | 默认 `risk_config_v1` | 默认 `risk_config_v1` | 两臂一致 |

### 4.3 为什么 B 组先选 `2.0 mm`

不建议一上来从 `5.0 mm` 直接跳到 `1.0 mm` 或更细，原因是：

- 这轮目标是做决策，不是追求最终最细模型
- `2.0 mm` 已经能显著提高器件覆盖分辨率
- 计算量增长仍有希望控制在可接受范围

如果 B 组结果明显优于 A，再考虑后续补一个更小规模的 `1.5 mm` spot-check。

---

## 5. 目录建议

推荐新建一套独立目录，避免和上一轮 `pilot_real` 混淆：

```text
fpc_preprocess/fpc_preprocess/stress_pipeline_ab_pilot_v1/
  inputs/
    layouts/
      layouts_ab_random.jsonl
      layouts_ab_rl2m.jsonl
      layouts_ab_mix.jsonl
    load_cases/
      load_cases_ab.csv
    job_manifest/
      jobs_A.csv
      jobs_B.csv
  runs_A_baseline/
  runs_B_refined/
  aggregated_A/
  aggregated_B/
  surrogate_dataset_A/
  surrogate_dataset_B/
  models/
    stress_surrogate_ab_A_seed42/
    stress_surrogate_ab_A_seed123/
    stress_surrogate_ab_B_seed42/
    stress_surrogate_ab_B_seed123/
  bundles/
  analysis/
```

---

## 6. 脚本参数表

### 6.1 布局导出

| 脚本 | 用途 | 关键参数 | 推荐值 |
|---|---|---|---|
| `export_layouts_for_abaqus.py` | 导出随机布局 | `--source` | `random` |
| `export_layouts_for_abaqus.py` | 导出 RL 布局 | `--source` | `rl_2m` |
| `export_layouts_for_abaqus.py` | 布局数量 | `--num-layouts` | `5` |
| `export_layouts_for_abaqus.py` | RL rollout 模式 | `--policy-mode` | `stochastic` |
| `export_layouts_for_abaqus.py` | 去重 | `--allow-duplicates` | 默认不启用 |
| `export_layouts_for_abaqus.py` | 输出路径 | `--out` | 指向 `layouts_ab_random.jsonl` / `layouts_ab_rl2m.jsonl` |

### 6.2 载荷生成

| 脚本 | 用途 | 关键参数 | 推荐值 |
|---|---|---|---|
| `generate_load_cases.py` | 生成 A/B 共同载荷集 | `--num-typical` | `2` |
| `generate_load_cases.py` | 生成 A/B 共同载荷集 | `--num-extreme` | `1` |
| `generate_load_cases.py` | 生成 A/B 共同载荷集 | `--num-perturb` | `1` |
| `generate_load_cases.py` | profile 标签 | `--profile` | `ab_bending_v1` |
| `generate_load_cases.py` | 输出路径 | `--out` | `load_cases_ab.csv` |

### 6.3 Abaqus 批量运行

| 脚本 | 分组 | 关键参数 | 推荐值 |
|---|---|---|---|
| `run_abaqus_batch.py` | A | `--job-manifest` | `jobs_A.csv` |
| `run_abaqus_batch.py` | A | `--out-root` | `runs_A_baseline` |
| `run_abaqus_batch.py` | A | `--material-version` | `01` |
| `run_abaqus_batch.py` | A | `--mesh-version` | `01` |
| `run_abaqus_batch.py` | A | `--mesh-size-mm` | `5.0` |
| `run_abaqus_batch.py` | A | `--base-substrate-thickness-mm` | `0.10` |
| `run_abaqus_batch.py` | A | `--bend-scale` | `0.02` |
| `run_abaqus_batch.py` | A | `--solver-work-root` | `C:/flexchip_abaqus_work/ab_pilot_A` |
| `run_abaqus_batch.py` | B | `--job-manifest` | `jobs_B.csv` |
| `run_abaqus_batch.py` | B | `--out-root` | `runs_B_refined` |
| `run_abaqus_batch.py` | B | `--material-version` | `01` |
| `run_abaqus_batch.py` | B | `--mesh-version` | `02_refined` |
| `run_abaqus_batch.py` | B | `--mesh-size-mm` | `2.0` |
| `run_abaqus_batch.py` | B | `--base-substrate-thickness-mm` | `0.10` |
| `run_abaqus_batch.py` | B | `--bend-scale` | `0.02` |
| `run_abaqus_batch.py` | B | `--solver-work-root` | `C:/flexchip_abaqus_work/ab_pilot_B` |

补充建议：

- `--cpus 1`
- `--solver-timeout-s 1800`
- `--post-timeout-s 300`
- `--builder-mode built_in_shell`

### 6.4 数据聚合

| 脚本 | 分组 | 关键参数 | 推荐值 |
|---|---|---|---|
| `build_stress_dataset.py` | A | `--runs-root` | `runs_A_baseline` |
| `build_stress_dataset.py` | A | `--out-dir` | `aggregated_A` |
| `build_stress_dataset.py` | B | `--runs-root` | `runs_B_refined` |
| `build_stress_dataset.py` | B | `--out-dir` | `aggregated_B` |

### 6.5 surrogate 数据集构建

| 脚本 | 分组 | 关键参数 | 推荐值 |
|---|---|---|---|
| `build_stress_surrogate_dataset.py` | A | `--layouts` | `layouts_ab_mix.jsonl` |
| `build_stress_surrogate_dataset.py` | A | `--loads` | `load_cases_ab.csv` |
| `build_stress_surrogate_dataset.py` | A | `--responses` | `aggregated_A/responses.csv` |
| `build_stress_surrogate_dataset.py` | A | `--raster-size` | `64` |
| `build_stress_surrogate_dataset.py` | A | `--split-seed` | `42` |
| `build_stress_surrogate_dataset.py` | A | `--out-dir` | `surrogate_dataset_A` |
| `build_stress_surrogate_dataset.py` | B | `--responses` | `aggregated_B/responses.csv` |
| `build_stress_surrogate_dataset.py` | B | 其余参数 | 与 A 完全一致 |

### 6.6 联合训练

| 脚本 | 分组 | 关键参数 | 推荐值 |
|---|---|---|---|
| `train_stress_surrogate.py` | A/B | `--epochs` | `120` |
| `train_stress_surrogate.py` | A/B | `--batch-size` | `16` |
| `train_stress_surrogate.py` | A/B | `--split-mode` | `auto` |
| `train_stress_surrogate.py` | A/B | `--ranking-loss-weight` | `1.0` |
| `train_stress_surrogate.py` | A/B | `--regression-loss-weight` | `1.0` |
| `train_stress_surrogate.py` | A/B | `--hotspot-loss-weight` | `0.15` |
| `train_stress_surrogate.py` | A/B | `--ranking-gap-floor` | `5e-4` |
| `train_stress_surrogate.py` | A/B | `--seed` | `42` 和 `123` 各跑一遍 |

备注：

- 由于当前 Windows/PyTorch 环境里出现过 OpenMP 冲突，训练前建议在当前终端先设置：
  `KMP_DUPLICATE_LIB_OK=TRUE`

---

## 7. 推荐执行顺序

### Step 1. 导出 10 个布局

```powershell
python .\fpc_preprocess\fpc_preprocess\export_layouts_for_abaqus.py `
  --source random `
  --num-layouts 5 `
  --seed-base 5100 `
  --out .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\inputs\layouts\layouts_ab_random.jsonl

python .\fpc_preprocess\fpc_preprocess\export_layouts_for_abaqus.py `
  --source rl_2m `
  --num-layouts 5 `
  --seed-base 6100 `
  --policy-mode stochastic `
  --out .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\inputs\layouts\layouts_ab_rl2m.jsonl

Get-Content `
  .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\inputs\layouts\layouts_ab_random.jsonl, `
  .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\inputs\layouts\layouts_ab_rl2m.jsonl `
  | Set-Content .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\inputs\layouts\layouts_ab_mix.jsonl
```

### Step 2. 生成 4 个 load

```powershell
python .\fpc_preprocess\fpc_preprocess\generate_load_cases.py `
  --profile ab_bending_v1 `
  --num-typical 2 `
  --num-extreme 1 `
  --num-perturb 1 `
  --out .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\inputs\load_cases\load_cases_ab.csv
```

### Step 3. 跑 A 组

```powershell
python .\fpc_preprocess\fpc_preprocess\run_abaqus_batch.py `
  --job-manifest .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\inputs\job_manifest\jobs_A.csv `
  --layouts .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\inputs\layouts\layouts_ab_mix.jsonl `
  --loads .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\inputs\load_cases\load_cases_ab.csv `
  --out-root .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\runs_A_baseline `
  --material-version 01 `
  --mesh-version 01 `
  --mesh-size-mm 5.0 `
  --base-substrate-thickness-mm 0.10 `
  --bend-scale 0.02 `
  --builder-mode built_in_shell `
  --cpus 1 `
  --solver-timeout-s 1800 `
  --post-timeout-s 300 `
  --solver-work-root C:/flexchip_abaqus_work/ab_pilot_A
```

### Step 4. 跑 B 组

```powershell
python .\fpc_preprocess\fpc_preprocess\run_abaqus_batch.py `
  --job-manifest .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\inputs\job_manifest\jobs_B.csv `
  --layouts .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\inputs\layouts\layouts_ab_mix.jsonl `
  --loads .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\inputs\load_cases\load_cases_ab.csv `
  --out-root .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\runs_B_refined `
  --material-version 01 `
  --mesh-version 02_refined `
  --mesh-size-mm 2.0 `
  --base-substrate-thickness-mm 0.10 `
  --bend-scale 0.02 `
  --builder-mode built_in_shell `
  --cpus 1 `
  --solver-timeout-s 1800 `
  --post-timeout-s 300 `
  --solver-work-root C:/flexchip_abaqus_work/ab_pilot_B
```

### Step 5. 聚合 A/B

```powershell
python .\fpc_preprocess\fpc_preprocess\build_stress_dataset.py `
  --runs-root .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\runs_A_baseline `
  --out-dir .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\aggregated_A

python .\fpc_preprocess\fpc_preprocess\build_stress_dataset.py `
  --runs-root .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\runs_B_refined `
  --out-dir .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\aggregated_B
```

### Step 6. 构建 surrogate 数据集

```powershell
python .\fpc_preprocess\fpc_preprocess\build_stress_surrogate_dataset.py `
  --layouts .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\inputs\layouts\layouts_ab_mix.jsonl `
  --loads .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\inputs\load_cases\load_cases_ab.csv `
  --responses .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\aggregated_A\responses.csv `
  --raster-size 64 `
  --split-seed 42 `
  --out-dir .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\surrogate_dataset_A

python .\fpc_preprocess\fpc_preprocess\build_stress_surrogate_dataset.py `
  --layouts .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\inputs\layouts\layouts_ab_mix.jsonl `
  --loads .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\inputs\load_cases\load_cases_ab.csv `
  --responses .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\aggregated_B\responses.csv `
  --raster-size 64 `
  --split-seed 42 `
  --out-dir .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\surrogate_dataset_B
```

### Step 7. 用同一训练配置分别训练 A/B

```powershell
$env:KMP_DUPLICATE_LIB_OK='TRUE'

python .\fpc_preprocess\fpc_preprocess\train_stress_surrogate.py `
  --dataset-dir .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\surrogate_dataset_A `
  --epochs 120 `
  --batch-size 16 `
  --split-mode auto `
  --ranking-loss-weight 1.0 `
  --regression-loss-weight 1.0 `
  --hotspot-loss-weight 0.15 `
  --seed 42 `
  --out-dir .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\models\stress_surrogate_ab_A_seed42

python .\fpc_preprocess\fpc_preprocess\train_stress_surrogate.py `
  --dataset-dir .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\surrogate_dataset_B `
  --epochs 120 `
  --batch-size 16 `
  --split-mode auto `
  --ranking-loss-weight 1.0 `
  --regression-loss-weight 1.0 `
  --hotspot-loss-weight 0.15 `
  --seed 42 `
  --out-dir .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v1\models\stress_surrogate_ab_B_seed42
```

如果 A/B 两边都值得继续，再补 `seed=123` 作为稳定性对照。

---

## 8. 这轮 Pilot 结束后重点看什么

### 8.1 仿真侧

- A/B 成功率是否都在 `95%+`
- B 组运行时间是否仍可接受
- B 组是否让 `sigma_vm_max` / `score_total` 的跨布局跨度明显变大
- hotspot 是否不再过度集中在板角

### 8.2 surrogate 侧

- B 组训练出来的 `pred_score_span` 是否高于 A 组
- B 组 seed 间 Spearman 是否高于 A 组
- B 组对 Abaqus 真值排序的 Spearman 是否提升

### 8.3 决策规则

如果 B 组同时满足：

- 成功率可接受
- 运行时间没有爆炸
- 响应跨度更大
- surrogate 排序稳定性更好

那么下一轮中型真实 pilot 应优先采用 B 组配置。

如果 B 组没有明显收益，则不要继续靠加密网格扩样本，而应转去做：

- 分层壳 builder
- 层间 / 界面指标
- 更高保真的局部子模型

---

## 9. 我对这轮 A/B 的判断

这轮 A/B 不是最终仿真升级方案，它只是一个很务实的判断点：

- 如果 mesh refinement 已经足以改善排序信号，我们就继续沿现有流水线推进
- 如果 mesh refinement 几乎不改善排序信号，就说明当前 built-in 单层壳模型的天花板已经到了

因此，这轮实验的价值不在于“得到更多数据”，而在于“判断下一单位时间应该投给网格，还是投给建模”。

