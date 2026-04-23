# FlexChip Phase 4 A/B 扩样版 Pilot 方案

最后更新：2026-04-10

## 1. 这轮扩样版 Pilot 要回答什么

这轮扩样版 pilot 的目标，不是立刻把 stress surrogate 接进 RL，而是把我们已经得到的“小 pilot 判断”进一步坐实：

1. 在 layout 数从 `10` 扩到 `30` 后，A 组 baseline mesh 是否仍然比 B 组 refined mesh 更稳定。
2. 当前的 surrogate 排序能力，究竟是受限于样本太少，还是受限于 refined mesh 本身不稳定。
3. repeated grouped split 评估下，A/B 哪一组更值得继续扩样或进入下一轮高保真建模。

这轮依然只考虑机械应力，不接 RL reward。

## 2. 推荐实验矩阵

### 2.1 Layout 集

推荐主实验使用 `30` 个布局：

- `15` 个 `random`
- `15` 个 `rl_2m` stochastic

推荐额外导出 `4` 个备用布局，但不放进第一版 job manifest：

- `2` 个 `random_spare`
- `2` 个 `rl_2m_spare`

这样做的好处：

- `random` 负责保持布局空间的覆盖度。
- `rl_2m stochastic` 更接近后续优化器真正会访问的高价值区域。
- 备用布局可以在某些 layout 持续 solver fail 时，快速补位，不打乱主实验节奏。

### 2.2 Load 集

推荐保持 `4` 个 load，不在这一轮扩 load 数：

- `2` 个 `typical`
- `1` 个 `extreme`
- `1` 个 `perturb`

原因：

- 这轮想优先隔离“layout 扩样”带来的影响。
- 如果同时再扩 load 数，A/B 差异会更难归因。
- `30 layouts x 4 loads x 2 arms = 240 jobs`，预算和信息量比较平衡。

### 2.3 总预算

- 单臂：`30 layouts x 4 loads = 120 jobs`
- A/B 合计：`240 jobs`

如果加上备用布局后真的要补跑，最多再多 `32 jobs`，仍然可控。

## 3. A/B 两组配置

这轮继续保持“只改网格，不改别的”：

| 维度 | A 组 Baseline | B 组 Refined | 说明 |
|---|---|---|---|
| `builder_mode` | `built_in_shell` | `built_in_shell` | 保持一致 |
| `element family` | `S4R` | `S4R` | 保持一致 |
| `material_version` | `01` | `01` | 保持一致 |
| `mesh_version` | `01` | `02_refined` | 用于区分标签 |
| `mesh_size_mm` | `5.0` | `2.0` | 唯一核心 A/B 变量 |
| `base_substrate_thickness_mm` | `0.10` | `0.10` | 保持一致 |
| `bend_scale` | `0.02` | `0.02` | 保持一致 |
| `cpus` | `1` | `1` | 避免把差异混到并行设置里 |
| `solver_timeout_s` | `1800` | `1800` | 保持一致 |
| `post_timeout_s` | `300` | `300` | 保持一致 |
| `risk_config` | `risk_config_v1` | `risk_config_v1` | 保持一致 |

## 4. 推荐目录

推荐新建独立目录：

```text
fpc_preprocess/fpc_preprocess/stress_pipeline_ab_pilot_v2_30layouts/
  inputs/
    layouts/
      layouts_ab30_random.jsonl
      layouts_ab30_rl2m.jsonl
      layouts_ab30_mix.jsonl
      layouts_ab30_spare.jsonl
    load_cases/
      load_cases_ab30.csv
    job_manifest/
      jobs_A.csv
      jobs_B.csv
      jobs_manifest.json
  runs_A_baseline/
  runs_B_refined/
  aggregated_A/
  aggregated_B/
  surrogate_dataset_A/
  surrogate_dataset_B/
  models/
  bundles/
  analysis/
    split_stability_v2/
```

## 5. 自动化参数表

### 5.1 布局导出

| 脚本 | 用途 | 关键参数 | 推荐值 |
|---|---|---|---|
| `export_layouts_for_abaqus.py` | 导出随机布局 | `--source` | `random` |
| `export_layouts_for_abaqus.py` | 导出 RL 布局 | `--source` | `rl_2m` |
| `export_layouts_for_abaqus.py` | 主布局数量 | `--num-layouts` | `15` |
| `export_layouts_for_abaqus.py` | RL rollout 模式 | `--policy-mode` | `stochastic` |
| `export_layouts_for_abaqus.py` | 随机 seed base | `--seed-base` | `15100` / `16100` |
| `export_layouts_for_abaqus.py` | 备用布局数量 | `--num-layouts` | `2` |
| `export_layouts_for_abaqus.py` | 备用 seed base | `--seed-base` | `17100` / `18100` |

### 5.2 载荷生成

| 脚本 | 用途 | 关键参数 | 推荐值 |
|---|---|---|---|
| `generate_load_cases.py` | 生成统一 load 集 | `--profile` | `ab_bending_v1` |
| `generate_load_cases.py` | typical 数 | `--num-typical` | `2` |
| `generate_load_cases.py` | extreme 数 | `--num-extreme` | `1` |
| `generate_load_cases.py` | perturb 数 | `--num-perturb` | `1` |
| `generate_load_cases.py` | 输出路径 | `--out` | `load_cases_ab30.csv` |

### 5.3 Job manifest 生成

| 脚本 | 分组 | 关键参数 | 推荐值 |
|---|---|---|---|
| `run_abaqus_batch.py` | A | `--build-manifest-only` | 开启 |
| `run_abaqus_batch.py` | A | `--job-manifest` | `jobs_A.csv` |
| `run_abaqus_batch.py` | A | `--layouts` | `layouts_ab30_mix.jsonl` |
| `run_abaqus_batch.py` | A | `--loads` | `load_cases_ab30.csv` |
| `run_abaqus_batch.py` | A | `--material-version` | `01` |
| `run_abaqus_batch.py` | A | `--mesh-version` | `01` |
| `run_abaqus_batch.py` | B | `--build-manifest-only` | 开启 |
| `run_abaqus_batch.py` | B | `--job-manifest` | `jobs_B.csv` |
| `run_abaqus_batch.py` | B | `--mesh-version` | `02_refined` |

### 5.4 Abaqus 批量运行

| 脚本 | 分组 | 关键参数 | 推荐值 |
|---|---|---|---|
| `run_abaqus_batch.py` | A | `--out-root` | `runs_A_baseline` |
| `run_abaqus_batch.py` | A | `--mesh-size-mm` | `5.0` |
| `run_abaqus_batch.py` | A | `--solver-work-root` | `C:/flexchip_abaqus_work/ab_pilot_v2_A` |
| `run_abaqus_batch.py` | B | `--out-root` | `runs_B_refined` |
| `run_abaqus_batch.py` | B | `--mesh-size-mm` | `2.0` |
| `run_abaqus_batch.py` | B | `--solver-work-root` | `C:/flexchip_abaqus_work/ab_pilot_v2_B` |
| `run_abaqus_batch.py` | A/B | `--builder-mode` | `built_in_shell` |
| `run_abaqus_batch.py` | A/B | `--cpus` | `1` |
| `run_abaqus_batch.py` | A/B | `--solver-timeout-s` | `1800` |
| `run_abaqus_batch.py` | A/B | `--post-timeout-s` | `300` |
| `run_abaqus_batch.py` | A/B | `--resume` | 开启 |

### 5.5 数据聚合

| 脚本 | 分组 | 关键参数 | 推荐值 |
|---|---|---|---|
| `build_stress_dataset.py` | A | `--runs-root` | `runs_A_baseline` |
| `build_stress_dataset.py` | A | `--out-dir` | `aggregated_A` |
| `build_stress_dataset.py` | B | `--runs-root` | `runs_B_refined` |
| `build_stress_dataset.py` | B | `--out-dir` | `aggregated_B` |

### 5.6 surrogate 数据集构建

| 脚本 | 分组 | 关键参数 | 推荐值 |
|---|---|---|---|
| `build_stress_surrogate_dataset.py` | A/B | `--layouts` | `layouts_ab30_mix.jsonl` |
| `build_stress_surrogate_dataset.py` | A/B | `--loads` | `load_cases_ab30.csv` |
| `build_stress_surrogate_dataset.py` | A/B | `--raster-size` | `64` |
| `build_stress_surrogate_dataset.py` | A/B | `--split-seed` | `42` |
| `build_stress_surrogate_dataset.py` | A | `--responses` | `aggregated_A/responses.csv` |
| `build_stress_surrogate_dataset.py` | B | `--responses` | `aggregated_B/responses.csv` |

### 5.7 repeated split 稳定性评估

| 脚本 | 用途 | 关键参数 | 推荐值 |
|---|---|---|---|
| `evaluate_ab_surrogate_split_stability.py` | train seeds | `--train-seeds` | `42,123` |
| `evaluate_ab_surrogate_split_stability.py` | split seeds | `--split-seeds` | `11,17,23,29,31,37` |
| `evaluate_ab_surrogate_split_stability.py` | val layouts | `--val-layouts` | `6` |
| `evaluate_ab_surrogate_split_stability.py` | test layouts | `--test-layouts` | `6` |
| `evaluate_ab_surrogate_split_stability.py` | min train layouts | `--min-train-layouts` | `18` |
| `evaluate_ab_surrogate_split_stability.py` | epoch 数 | `--epochs` | `120` |
| `evaluate_ab_surrogate_split_stability.py` | batch size | `--batch-size` | `16` |
| `evaluate_ab_surrogate_split_stability.py` | analysis tag | `--analysis-tag` | `split_stability_v2` |

## 6. 推荐执行顺序

### Step 1. 创建目录骨架

```powershell
$root = ".\\fpc_preprocess\\fpc_preprocess\\stress_pipeline_ab_pilot_v2_30layouts"
New-Item -ItemType Directory -Force -Path `
  "$root\\inputs\\layouts", `
  "$root\\inputs\\load_cases", `
  "$root\\inputs\\job_manifest", `
  "$root\\analysis" | Out-Null
```

### Step 2. 导出 30 个主布局和 4 个备用布局

```powershell
python .\fpc_preprocess\fpc_preprocess\export_layouts_for_abaqus.py `
  --source random `
  --num-layouts 15 `
  --seed-base 15100 `
  --out .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\layouts\layouts_ab30_random.jsonl

python .\fpc_preprocess\fpc_preprocess\export_layouts_for_abaqus.py `
  --source rl_2m `
  --num-layouts 15 `
  --seed-base 16100 `
  --policy-mode stochastic `
  --out .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\layouts\layouts_ab30_rl2m.jsonl

python .\fpc_preprocess\fpc_preprocess\export_layouts_for_abaqus.py `
  --source random `
  --num-layouts 2 `
  --seed-base 17100 `
  --out .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\layouts\layouts_ab30_random_spare.jsonl

python .\fpc_preprocess\fpc_preprocess\export_layouts_for_abaqus.py `
  --source rl_2m `
  --num-layouts 2 `
  --seed-base 18100 `
  --policy-mode stochastic `
  --out .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\layouts\layouts_ab30_rl2m_spare.jsonl

Get-Content `
  .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\layouts\layouts_ab30_random.jsonl, `
  .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\layouts\layouts_ab30_rl2m.jsonl `
  | Set-Content .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\layouts\layouts_ab30_mix.jsonl

Get-Content `
  .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\layouts\layouts_ab30_random_spare.jsonl, `
  .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\layouts\layouts_ab30_rl2m_spare.jsonl `
  | Set-Content .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\layouts\layouts_ab30_spare.jsonl
```

### Step 3. 生成 4 个 load case

```powershell
python .\fpc_preprocess\fpc_preprocess\generate_load_cases.py `
  --profile ab_bending_v1 `
  --num-typical 2 `
  --num-extreme 1 `
  --num-perturb 1 `
  --out .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\load_cases\load_cases_ab30.csv
```

### Step 4. 只生成 A/B 的 job manifest

```powershell
python .\fpc_preprocess\fpc_preprocess\run_abaqus_batch.py `
  --job-manifest .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\job_manifest\jobs_A.csv `
  --layouts .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\layouts\layouts_ab30_mix.jsonl `
  --loads .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\load_cases\load_cases_ab30.csv `
  --material-version 01 `
  --mesh-version 01 `
  --build-manifest-only

python .\fpc_preprocess\fpc_preprocess\run_abaqus_batch.py `
  --job-manifest .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\job_manifest\jobs_B.csv `
  --layouts .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\layouts\layouts_ab30_mix.jsonl `
  --loads .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\load_cases\load_cases_ab30.csv `
  --material-version 01 `
  --mesh-version 02_refined `
  --build-manifest-only
```

### Step 5. 跑 A 组

```powershell
python .\fpc_preprocess\fpc_preprocess\run_abaqus_batch.py `
  --job-manifest .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\job_manifest\jobs_A.csv `
  --layouts .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\layouts\layouts_ab30_mix.jsonl `
  --loads .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\load_cases\load_cases_ab30.csv `
  --out-root .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\runs_A_baseline `
  --material-version 01 `
  --mesh-version 01 `
  --mesh-size-mm 5.0 `
  --base-substrate-thickness-mm 0.10 `
  --bend-scale 0.02 `
  --builder-mode built_in_shell `
  --cpus 1 `
  --solver-timeout-s 1800 `
  --post-timeout-s 300 `
  --solver-work-root C:/flexchip_abaqus_work/ab_pilot_v2_A `
  --resume
```

### Step 6. 跑 B 组

```powershell
python .\fpc_preprocess\fpc_preprocess\run_abaqus_batch.py `
  --job-manifest .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\job_manifest\jobs_B.csv `
  --layouts .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\layouts\layouts_ab30_mix.jsonl `
  --loads .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\load_cases\load_cases_ab30.csv `
  --out-root .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\runs_B_refined `
  --material-version 01 `
  --mesh-version 02_refined `
  --mesh-size-mm 2.0 `
  --base-substrate-thickness-mm 0.10 `
  --bend-scale 0.02 `
  --builder-mode built_in_shell `
  --cpus 1 `
  --solver-timeout-s 1800 `
  --post-timeout-s 300 `
  --solver-work-root C:/flexchip_abaqus_work/ab_pilot_v2_B `
  --resume
```

### Step 7. 聚合 A/B 数据

```powershell
python .\fpc_preprocess\fpc_preprocess\build_stress_dataset.py `
  --runs-root .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\runs_A_baseline `
  --out-dir .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\aggregated_A

python .\fpc_preprocess\fpc_preprocess\build_stress_dataset.py `
  --runs-root .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\runs_B_refined `
  --out-dir .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\aggregated_B
```

### Step 8. 构建 surrogate 数据集

```powershell
python .\fpc_preprocess\fpc_preprocess\build_stress_surrogate_dataset.py `
  --layouts .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\layouts\layouts_ab30_mix.jsonl `
  --loads .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\load_cases\load_cases_ab30.csv `
  --responses .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\aggregated_A\responses.csv `
  --raster-size 64 `
  --split-seed 42 `
  --out-dir .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\surrogate_dataset_A

python .\fpc_preprocess\fpc_preprocess\build_stress_surrogate_dataset.py `
  --layouts .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\layouts\layouts_ab30_mix.jsonl `
  --loads .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\inputs\load_cases\load_cases_ab30.csv `
  --responses .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\aggregated_B\responses.csv `
  --raster-size 64 `
  --split-seed 42 `
  --out-dir .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts\surrogate_dataset_B
```

### Step 9. 跑 repeated split 稳定性评估

```powershell
python .\fpc_preprocess\fpc_preprocess\evaluate_ab_surrogate_split_stability.py `
  --pilot-root .\fpc_preprocess\fpc_preprocess\stress_pipeline_ab_pilot_v2_30layouts `
  --analysis-tag split_stability_v2 `
  --train-seeds 42,123 `
  --split-seeds 11,17,23,29,31,37 `
  --epochs 120 `
  --batch-size 16 `
  --device cpu `
  --val-layouts 6 `
  --test-layouts 6 `
  --min-train-layouts 18
```

## 7. 这轮的判定门槛

只有同时满足下面几条，B 组才值得继续推进：

1. `spearman_vs_truth` 的均值明显高于 A，建议至少高出 `0.10`
2. `spearman_vs_truth` 的标准差不能比 A 明显更差
3. pairwise split stability 的均值建议至少达到 `0.60`
4. B 组 solver fail 率建议低于 `5%`
5. B 组不能继续出现“少数 split 很好，但整体均值和方差都很差”的情况

如果 B 不满足这些条件，下一步更应该转向：

- 分层壳
- 层间/界面指标
- 更高保真建模

而不是继续仅靠 refined mesh 扩样。

## 8. 我的建议

结合我们当前的小 pilot 结论，这轮 30-layout 扩样版的推荐姿势是：

1. 做，但要保持 A/B 只改 mesh
2. 优先看 repeated split 稳定性，不要只看单次 seed
3. 不要因为某一两个 split 很亮眼，就提前判 B 赢
4. 如果 30-layout 后 A 仍显著优于 B，就可以暂时把 A 作为后续 surrogate 主线

