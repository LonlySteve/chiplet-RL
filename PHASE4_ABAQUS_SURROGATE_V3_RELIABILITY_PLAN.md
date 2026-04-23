# FlexChip Phase 4 Abaqus + Surrogate v3 可靠性计划

最后更新：2026-04-16

## 1. 当前路线调整

当前已经完成了 stress surrogate 接入 RL reward 的流程验证，也完成了几轮 Pareto smoke。

但是这些 Pareto 结果只能说明：

> stress reward 已经能影响 RL 策略，整条工程链路可以跑通。

它们还不能作为最终设计决策依据。原因是当前 Abaqus label 和 surrogate 仍处于探索版，继续精细扫描 reward 权重，容易变成“用不够可信的代理目标调参”。

因此 v3 主线调整为：

> 暂停继续扩大 RL Pareto 扫描，优先加固 Abaqus 仿真可信度和 surrogate 排序稳定性。

---

## 2. v3 目标

v3 的目标不是追求更多 RL 实验，而是让 stress label 和 surrogate 变得更可信。

核心目标有四个：

1. 让 Abaqus 仿真假设清楚、可审计、可复现。
2. 让 layered-shell / IC / connector / interface 指标更接近真实物理问题。
3. 把 surrogate 数据量从当前 `100 layouts x 6 loads` 扩大到更可靠规模。
4. 在重新进入 RL reward 前，证明 surrogate 对 layout ranking 是稳定的。

---

## 3. 为什么现在不继续 Pareto 扫描

继续 Pareto 扫描的问题是：

- 如果 Abaqus label 不够真实，Pareto frontier 只是在拟合临时仿真假设。
- 如果 surrogate 数据量不足，RL 可能学会钻 surrogate 的漏洞。
- 如果 layout ranking 不稳定，reward 权重扫得再细也没有意义。
- 后续一旦 Abaqus 和 surrogate 升级，当前 Pareto 扫描仍然要重跑。

所以当前更值得投入的是：

```text
Abaqus label 可信度 -> surrogate 排序稳定性 -> offline probe -> RL reward
```

而不是：

```text
临时 surrogate -> 大量 reward 扫描 -> 之后推倒重来
```

---

## 4. v3 阶段划分

### Stage 0：冻结当前 RL/Pareto 结果

当前 Pareto smoke 结果只保留为流程验证记录。

结论写法建议：

> stress surrogate 已成功接入 RL reward，并观察到 HPWL-stress trade-off；但当前权重结果不作为最终推荐，因为 Abaqus label 和 surrogate 仍需 v3 可靠性加固。

保留目录：

```text
rl_smoke_pareto_seeds_all6_w0005_w001_w002_w005/
rl_smoke_pareto_seeds_all6_w003_w005_w010_w020_wide/
```

不再基于这两个目录继续决定默认 reward。

### Stage 1：Abaqus 仿真可信度加固

目标是先让每一条 label 更像可信物理数据。

重点问题：

- 材料参数是否明确。
- 单位体系是否一致。
- layered-shell 厚度和层序是否明确。
- IC / connector 是否有合理刚度代理。
- interface 指标是否来自稳定区域，而不是后处理伪影。
- 大变形和几何非线性是否需要开启。
- 网格收敛是否足以支撑排序。

产物：

```text
PHASE4_SIMULATION_ASSUMPTIONS_V3.md
PHASE4_MESH_CONVERGENCE_V3_REPORT.md
abaqus_label_quality_audit_v3.csv
```

### Stage 2：v3 小规模仿真可信度验证

目标是用较小成本确认 v3 仿真设置不炸。

建议规模：

```text
5 layouts x 6 loads x 3 mesh levels
```

推荐 layout 组成：

- 1 个 random 稀疏布局
- 1 个 random 密集布局
- 1 个 rl_2m 低 HPWL 布局
- 1 个当前 stress-aware 候选布局
- 1 个边缘/角落器件较多的极端布局

推荐 mesh levels：

```text
mesh_size_mm = 4.0, 2.0, 1.5
```

通过标准：

- 所有 job 有完整 ODB。
- S / E 或 LE 字段可提取。
- IC / connector / interface 区域集非空。
- p95 指标随网格细化变化不超过可接受阈值。
- top/bottom layout 排序不随网格剧烈翻转。

### Stage 3：v3 数据扩样

如果 Stage 2 通过，再扩样。

推荐先做两级，不要一步到位：

```text
V3a: 150 layouts x 6 loads = 900 jobs
V3b: 300 layouts x 8 loads = 2400 jobs
```

如果 V3b 结果稳定，再考虑：

```text
V3c: 500 layouts x 8-12 loads
```

layout 来源建议：

| 来源 | 比例 | 目的 |
|---|---:|---|
| random legal layouts | 30% | 覆盖全局设计空间 |
| rl_2m stochastic | 25% | 覆盖当前优化器常访问区域 |
| low-HPWL selected layouts | 15% | 覆盖电子性能较优但可能高应力区域 |
| stress-aware reward layouts | 15% | 覆盖未来 reward 可能访问区域 |
| perturbed near-Pareto layouts | 10% | 增加局部排序样本 |
| hand-picked extreme layouts | 5% | 覆盖边缘、密集、连接器附近等极端情况 |

### Stage 4：surrogate v3 训练与稳定性验证

目标不是只看回归误差，而是证明 ranking 可靠。

必须做的验证：

- grouped layout split
- load holdout split
- bootstrap ranking stability
- top/bottom overlap
- predicted score span 检查
- surrogate vs Abaqus holdout ranking
- 不同 train seed 的稳定性

推荐训练 seeds：

```text
train seeds = 42, 123, 777
split seeds = 11, 17, 23, 29, 31
```

通过标准：

- layout-level Spearman 相关性稳定为正。
- top 10% / bottom 10% overlap 不塌。
- predicted stress score 不塌缩成窄范围。
- holdout load 上 ranking 不明显反转。
- 高风险布局不能被系统性预测成低风险。

### Stage 5：offline probe

surrogate v3 通过后，先不直接训练 RL reward。

先做 offline probe：

```text
random layouts: 100
rl_2m stochastic layouts: 100
stress-aware previous layouts: 100
```

记录：

- `hpwl_mm`
- `placement_quality`
- `stress_score_v3`
- `risk_label_v3`
- `hpwl_vs_stress_score_v3_corr`
- `placement_quality_vs_stress_score_v3_corr`

目标是确认 surrogate 的趋势符合工程直觉：

- 低 HPWL 不一定低 stress。
- 过密布局更可能出现 stress concentration。
- connector / IC 附近风险应能被识别。

### Stage 6：重新进入 RL reward

只有 Stage 1-5 通过后，才重新做 Pareto reward。

新一轮 reward 不再使用临时结论，而是基于 v3 surrogate。

推荐重新扫描：

```text
hpwl_reward_weight = 1.0, 0.75, 0.5
stress_weight = 0.05, 0.10, 0.15, 0.20
seeds = 42, 123, 777
probe layouts = 100
```

决策标准：

- stress mean 下降。
- HPWL 代价可解释。
- 至少两个 seed 同向。
- 不能同时 stress 上升且 HPWL 上升。
- Pareto frontier 上的候选点必须通过 Abaqus spot-check。

---

## 5. Abaqus v3 仿真设置建议

### 5.1 单位体系

建议统一记录：

```text
length: mm
force: N
stress: MPa
modulus: MPa
thickness: mm
```

每个 job 的 `response_summary.json` 必须写入单位字段。

### 5.2 材料参数

v3 不应该再只使用单一等效材料。

建议材料表至少包含：

| 区域 | 参数 | v3 要求 |
|---|---|---|
| PI substrate | `E, nu, thickness` | 明确来源和单位 |
| Cu layer | `E, nu, thickness` | 明确是否纳入 layered shell |
| adhesive | `E, nu, thickness` | 作为界面柔度代理 |
| IC / chip | `E, nu, thickness/stiffness_proxy` | 作为刚性岛或高刚度区域 |
| connector | `E, nu, thickness/stiffness_proxy` | 独立于普通器件 |
| stiffener 可选 | `E, nu, thickness` | 如果 layout 中存在则启用 |

如果真实材料参数暂时未知，允许使用 literature / engineering estimate，但必须标注：

```text
source = measured | datasheet | literature | assumed
confidence = high | medium | low
```

### 5.3 单元与层合建模

当前 v3 默认方向：

```text
builder_mode = built_in_layered_shell
element = S4R
```

短期不建议直接切 3D solid 全量仿真，因为成本太高。

更合理的路径是：

1. layered shell 作为批量主模型。
2. 对少量代表性布局做 refined shell / local solid spot-check。
3. 用 spot-check 判断 shell label 是否存在系统性偏差。

### 5.4 几何非线性

弯曲问题不应默认认为全是小变形。

v3 建议做一个非线性开关 A/B：

```text
nlgeom = off
nlgeom = on
```

小规模比较：

```text
3 layouts x 3 loads
```

如果 `nlgeom=on` 后 p95 / region max / ranking 明显变化，则 v3 批量仿真应默认开启几何非线性。

### 5.5 本构非线性

v3 第一阶段不建议直接引入复杂本构非线性。

建议顺序：

1. 先用线弹性材料把几何、层合、区域集、网格收敛做扎实。
2. 如果 stress/strain 超过材料线性范围，再对关键材料引入非线性。
3. 本构非线性先做 spot-check，不直接进入全量批处理。

### 5.6 边界条件与加载

load case 不应只保存 case id，而要保存参数向量。

建议字段：

```text
load_id
load_family
k_x
k_y
twist
bc_type
edge_constraint
load_scale
nlgeom
material_scale_id
```

短期 load family：

- pure x bending
- pure y bending
- biaxial bending
- mild twist
- connector-side adverse bending
- IC-side adverse bending

---

## 6. risk label v3

v3 label 继续沿用 v2+ 的方向，但要更明确地分成全局风险和区域风险。

建议字段：

```text
sigma_vm_max
sigma_vm_p95
sigma_interface_max
sigma_interface_p95
sigma_ic_region_max
sigma_ic_region_p95
sigma_connector_region_max
sigma_connector_region_p95
strain_max_principal_abs
strain_max_principal_abs_p95
strain_ic_region_max
strain_connector_region_max
high_stress_area_ratio
high_strain_area_ratio
hotspot_region_type
hotspot_x_mm
hotspot_y_mm
```

v3 robust score 不建议只使用 max。

推荐：

```text
stress_score_v3 =
  w1 * normalized_sigma_vm_p95
+ w2 * normalized_sigma_interface_p95
+ w3 * normalized_sigma_ic_region_p95
+ w4 * normalized_sigma_connector_region_p95
+ w5 * normalized_strain_p95
+ w6 * high_risk_area_ratio
```

`max` 仍然保留，但主要用于 audit 和异常检测。

---

## 7. surrogate v3 数据 schema

### 7.1 输入

layout raster 至少包含：

```text
occupancy
component_type
height
stiffness_proxy
ic_mask
connector_mask
interface_neighborhood_mask
edge_distance
```

load vector 至少包含：

```text
k_x
k_y
twist
bc_type_onehot
load_scale
nlgeom_flag
material_scale_id
```

### 7.2 输出

模型输出分两层：

1. metric heads：预测每个 label 字段。
2. score head：预测聚合后的 `stress_score_v3`。

训练时同时使用：

```text
regression loss
ranking loss
top/bottom contrastive loss
uncertainty or ensemble variance
```

---

## 8. 数据目录建议

建议新建：

```text
fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/
  inputs/
    layouts/
      layouts_v3_random.jsonl
      layouts_v3_rl2m.jsonl
      layouts_v3_low_hpwl.jsonl
      layouts_v3_stress_aware.jsonl
      layouts_v3_extreme.jsonl
      layouts_v3_mix.jsonl
    load_cases/
      load_cases_v3_smoke.csv
      load_cases_v3_train.csv
      load_cases_v3_holdout.csv
    job_manifest/
      jobs_v3_smoke.csv
      jobs_v3a.csv
      jobs_v3b.csv
  runs/
    smoke_mesh_convergence/
    v3a/
    v3b/
  aggregated/
    smoke_mesh_convergence/
    v3a/
    v3b/
  surrogate_dataset/
    v3a/
    v3b/
  models/
    surrogate_v3a/
    surrogate_v3b/
  analysis/
    mesh_convergence/
    label_distribution/
    ranking_stability/
    offline_probe/
```

---

## 9. 脚本落地点

### 9.1 Abaqus 侧

需要加固的脚本：

```text
run_abaqus_batch.py
postprocess_stress_results.py
build_stress_dataset.py
```

建议新增或补强：

| 脚本 | 目的 |
|---|---|
| `audit_abaqus_jobs.py` | 汇总 inp/dat/msg/sta/odb 是否齐全 |
| `audit_stress_fields.py` | 检查 S/E/LE、区域集、积分点数量 |
| `run_mesh_convergence_v3.py` | 自动生成 mesh convergence job matrix |
| `compare_mesh_convergence_v3.py` | 比较不同 mesh 下 label 和 ranking 是否稳定 |
| `summarize_label_distribution_v3.py` | 检查 label 分布、异常值、max/p95 差异 |

### 9.2 surrogate 侧

需要加固的脚本：

```text
build_stress_surrogate_dataset.py
train_stress_surrogate.py
evaluate_stress_surrogate.py
stress_surrogate.py
```

建议新增：

| 脚本 | 目的 |
|---|---|
| `run_surrogate_v3_repeated_eval.py` | 多 train seed / split seed 重复评估 |
| `evaluate_surrogate_ranking_v3.py` | top/bottom overlap、Spearman、bootstrap |
| `probe_surrogate_v3_offline.py` | random / rl2m / stress-aware offline probe |
| `select_abaqus_spotcheck_layouts.py` | 从 surrogate 高/低风险预测里挑真实 Abaqus 复核样本 |

---

## 10. 验收门槛

### 10.1 Abaqus v3 smoke 通过门槛

必须满足：

- job 成功率 `>= 95%`
- ODB 后处理成功率 `>= 95%`
- 区域集非空率 `>= 99%`
- `sigma_vm_p95` 无明显单位错误或异常爆炸
- `strain_p95` 可稳定提取
- mesh 从 `2.0 mm` 到 `1.5 mm` 后 ranking 不大幅翻转

### 10.2 surrogate v3 通过门槛

必须满足：

- grouped layout split 上 ranking 稳定。
- load holdout 上 ranking 不塌。
- top/bottom overlap 稳定。
- predicted score span 不塌缩。
- high-risk holdout 不被系统性低估。
- 至少两个 train seed 得到同向结论。

### 10.3 RL reward 重新开放门槛

只有满足以下条件才恢复 RL reward 扫描：

- Abaqus v3 label audit 通过。
- surrogate v3 repeated eval 通过。
- offline probe 趋势合理。
- surrogate 挑选的 top/bottom 布局经过 Abaqus spot-check 后方向一致。

---

## 11. 推荐立即执行的 Step 1

下一步不跑 RL。

直接做：

```text
Step 1.1: 创建 stress_pipeline_v3_reliability/ 目录骨架
Step 1.2: 写 simulation_assumptions_v3.yaml
Step 1.3: 写 material_table_v3.yaml
Step 1.4: 生成 5-layout x 6-load x 3-mesh 的 smoke job manifest
Step 1.5: 跑 mesh convergence smoke
Step 1.6: 输出 mesh_convergence_report_v3.md
```

如果 Step 1 通过，再进入 `150 layouts x 6 loads` 的 V3a 扩样。

---

## 12. 当前结论

目前最重要的结论是：

> RL stress reward 的流程已经证明可行，但最终可信度取决于 Abaqus label 和 surrogate ranking。现在继续扫 Pareto 不是最高价值工作，应该先把 v3 仿真和 surrogate 数据基础打牢。

v3 的成功标准不是“跑出更多图”，而是：

> 当 surrogate 说某个 layout 更低风险时，Abaqus holdout 和工程直觉都能支持这个判断。

