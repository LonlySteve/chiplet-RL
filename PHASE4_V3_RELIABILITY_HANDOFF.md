# Phase 4 V3 Reliability Handoff

更新时间：2026-04-21

## 当前冻结结论（V3J + V3K）

当前工程 primary 已正式冻结为：

```text
layout_perturb_000291
```

冻结依据：

- V3J constrained local mesh20 sanity：`252/252` jobs succeeded，failures `0`。
- V3J focused mesh15 reference：`72/72` jobs succeeded，failures `0`。
- `layout_perturb_000291` 与 previous primary `layout_rlckpt_ppo30k_s44_000031` 在 mesh20 下 stress score 和 raw interface p95/max 打平。
- `layout_perturb_000291` 的 HPWL 更低：`930.265014` vs `941.317668`，约 `-1.17%`。
- mesh15 focused reference 中 `layout_perturb_000291` / `layout_perturb_000300` / `layout_perturb_000443` family 排在 previous primary 前面。

重要措辞：

- 不要声称 V3J 找到了 strictly lower-interface-stress layout。
- 支持的工程结论是：`layout_perturb_000291` 是 mesh20 stress-tie、mesh15-supported HPWL tie-break primary。
- `layout_rlckpt_ppo30k_s44_000031` 保留为 previous strict-stress baseline anchor。

正式冻结产物：

```text
fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/final_candidate_selection_v3j_tiebreak_000291/final_candidate_selection.md
```

V3K 100k longer PPO 结果：

- PPO treatment-only sweep（seeds `44/45/46`, `100k` timesteps）已完成。
- Off-policy v3k mesh20 sanity 已完成：`288/288` jobs succeeded，failures `0`。
- `layout_perturb_000291` 与 `layout_rlckpt_ppo30k_s44_000031` 再次在同批 mesh20 下 stress score 和 raw interface p95/max 打平。
- `layout_perturb_000075` 再次拿到 same-batch composite rank 1，但它的 raw interface p95/max 仍略差、HPWL 也更高，因此仍然只是 control，不构成新 primary。
- 最好的新 PPO candidate 没有接近当前 primary；v3k 没有找到新的 true lower-stress basin。
- 因此这轮 **不触发 mesh15**。当前 primary 继续保持为 `layout_perturb_000291`。

V3K 决策记录：

```text
fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/analysis/rl_offpolicy_v3k_longer_ppo100k_search/v3k_mesh20_decision.md
```

下一阶段：

```text
v3k_longer_ppo_true_stress_basin
```

当前状态：`100k x 3 seeds` 已完成并判定为 negative result；尚未找到可替换 `layout_perturb_000291` 的 Abaqus-backed candidate。

V3K 原始计划文件：

```text
PHASE4_V3K_LONGER_PPO_STRESS_BASIN_PLAN.md
```

---

更新时间：2026-04-21

## 当前目标

先暂停 Pareto / RL reward 深扫，回到更可靠的基础路线：

1. 把 Abaqus layered-shell 仿真建模做稳。
2. 做 mesh convergence smoke。
3. 确认 ODB / stress / strain / IC / connector / interface 指标真实可提取。
4. 再扩样训练更可信的 stress surrogate v3。
5. 最后才重新进入 RL reward。

## 当前已完成

已创建目录：

```text
fpc_preprocess/fpc_preprocess/stress_pipeline_v3_reliability/
```

已写入：

```text
configs/simulation_assumptions_v3.yaml
configs/material_table_v3.yaml
inputs/layouts/layouts_v3_smoke5.jsonl
inputs/layouts/layout_selection_v3_smoke.json
inputs/load_cases/load_cases_v3_smoke6.csv
inputs/job_manifest/jobs_v3_smoke_mesh40.csv
inputs/job_manifest/jobs_v3_smoke_mesh20.csv
inputs/job_manifest/jobs_v3_smoke_mesh15.csv
inputs/job_manifest/jobs_v3_smoke_mesh_convergence_90.csv
analysis/mesh_convergence/mesh_convergence_report_v3.md
scripts/run_mesh_convergence_smoke_v3.ps1
```

新增脚本：

```text
fpc_preprocess/fpc_preprocess/summarize_mesh_convergence_v3.py
```

## Smoke 设计

本轮 smoke 是：

```text
5 layouts x 6 loads x 3 mesh levels = 90 jobs
```

mesh levels:

```text
mesh40: 4.0 mm
mesh20: 2.0 mm
mesh15: 1.5 mm
```

builder:

```text
built_in_layered_shell
```

material:

```text
02_layered
```

solver / modeling policy:

```text
S4R layered shell
nlgeom = YES
linear elastic smoke
IC / connector / interface region metrics enabled
strain output expected via E or LE
```

## 上一轮阻塞

第一次真实 smoke 已经启动到 Abaqus solver，但失败原因是许可证：

```text
Abaqus Error: License for standard is not available.
Abaqus/Analysis exited with error(s).
```

这说明：

```text
deck 已生成
Abaqus 已被调用
失败点是 Standard license checkout
不是 mesh convergence 或 ODB 后处理结论
```

用户已说明 license 已恢复。

## 下一步直接执行

在新 conversation 里，从项目根目录运行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\scripts\run_mesh_convergence_smoke_v3.ps1
```

这个 runner 会先跑 license preflight：

```text
_license_preflight_mesh40 / limit=1
```

如果 license 再次失败，会 fail-fast，不会浪费时间跑完整 90 jobs。

如果 preflight 通过，会继续顺序跑：

```text
mesh40: 30 jobs
mesh20: 30 jobs
mesh15: 30 jobs
```

每档结束后自动聚合：

```text
aggregated/smoke_mesh_convergence/mesh40/responses.csv
aggregated/smoke_mesh_convergence/mesh20/responses.csv
aggregated/smoke_mesh_convergence/mesh15/responses.csv
```

并刷新：

```text
analysis/mesh_convergence/mesh_convergence_report_v3.md
```

## 运行时重点检查

如果要检查进度：

```powershell
Get-Process powershell,python,cmd,standard -ErrorAction SilentlyContinue | Select-Object Id,ProcessName,CPU,StartTime,Path
```

检查日志：

```powershell
Get-ChildItem .\fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\logs | Sort-Object LastWriteTime -Descending | Select-Object -First 10 Name,Length,LastWriteTime
```

检查 report：

```powershell
Get-Content .\fpc_preprocess\fpc_preprocess\stress_pipeline_v3_reliability\analysis\mesh_convergence\mesh_convergence_report_v3.md -TotalCount 120
```

## 验收标准

先不要进入 surrogate / RL。

本轮只判断 Abaqus v3 smoke 是否可信：

```text
job success rate >= 95%
ODB postprocess success rate >= 95%
strain_field_name 非空
sigma_interface_max_mpa 可提取
sigma_ic_region_max_mpa 可提取
sigma_connector_region_max_mpa 可提取
strain_ic_region_max 可提取
strain_connector_region_max 可提取
mesh20 -> mesh15 的 p95 stress/strain 变化可解释
layout ranking 不发生完全反转
```

## 如果 smoke 通过

下一步进入：

```text
150 layouts x 6 loads V3a 扩样计划
```

优先目标：

```text
提升 surrogate 数据数量
提升 Abaqus label 可信度
再做 grouped split / load holdout / bootstrap stability
最后再回到 RL reward
```

## 如果 smoke 失败

先不要继续扩样。

按失败类型处理：

```text
license failure: 检查 Abaqus Standard license / FLEXnet
deck failure: 检查 generated_model_metadata.json 和 abaqus_job.inp
solver convergence failure: 调小 step increment，检查 nlgeom / stabilization / load scale
ODB missing S/E/LE: 检查 field output request
region metric missing: 检查 E_IC / E_CONNECTOR / E_INTERFACE_RING 是否为空
mesh15 过慢或不稳: 先以 mesh20 作为 batch candidate，mesh15 作为 spot-check reference
```
