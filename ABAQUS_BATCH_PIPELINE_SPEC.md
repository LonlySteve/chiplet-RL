# FlexChip Abaqus 批量仿真输入输出规范

最后更新：2026-04-08

## 1. 文档目标

本规范定义 FlexChip Phase 4 中 Abaqus 批量应力仿真流水线的输入、输出、目录约定、作业状态、脚本边界与最小验收标准。

本规范只覆盖机械应力，不覆盖热场。

---

## 2. 适用范围

本规范服务于以下目标：

1. 将已有 FlexChip 布局样本批量导出为 Abaqus 可消费输入
2. 生成参数化弯曲载荷工况
3. 执行批量仿真
4. 从 ODB 或报告文件中提取统一 stress response
5. 聚合为 stress surrogate 可训练数据

---

## 3. 设计原则

### 3.1 原则

- 先保证可复现，再追求吞吐
- 原始输入和后处理结果分层存储，不能只保留最终标签
- 每个仿真样本必须可追溯到布局、载荷、材料配置和脚本版本
- 所有单位统一，禁止隐式换算
- 同一批次允许失败样本存在，但失败原因必须结构化记录

### 3.2 单位约定

- 长度：`mm`
- 应力：`MPa`
- 曲率：`1/mm`
- 角度：`deg`
- 时间：`s`
- 温度字段在本阶段保留为空，不参与仿真与导出

---

## 4. 目录规范

建议后续所有 Abaqus 相关中间产物统一放在：

`C:\Users\钱成城\Desktop\1\fpc_preprocess\fpc_preprocess\stress_pipeline\`

推荐目录结构：

```text
stress_pipeline/
├── configs/
│   ├── material_profiles/
│   ├── mesh_profiles/
│   └── pipeline_manifest.json
├── inputs/
│   ├── layouts/
│   │   └── layouts.jsonl
│   ├── load_cases/
│   │   └── load_cases.csv
│   └── job_manifest/
│       └── jobs.csv
├── runs/
│   └── <job_id>/
│       ├── input_snapshot.json
│       ├── abaqus_model.cae
│       ├── abaqus_job.inp
│       ├── solver_stdout.log
│       ├── solver_stderr.log
│       ├── status.json
│       ├── response_summary.json
│       └── artifacts/
│           ├── job.odb
│           ├── report.rpt
│           └── contour_exports/
├── aggregated/
│   ├── responses.csv
│   ├── failures.csv
│   └── dataset_build_manifest.json
└── cache/
```

说明：

- `inputs/` 只存规范化输入
- `runs/<job_id>/` 是单个仿真作业目录
- `aggregated/` 只存聚合结果，不存原始 ODB
- `cache/` 用于断点恢复、重复作业跳过和临时文件

---

## 5. 输入规范

### 5.1 静态输入

静态输入来自现有项目文件：

- [components_features.json](C:/Users/钱成城/Desktop/1/fpc_preprocess/fpc_preprocess/components_features.json)
- [canvas_mask.npy](C:/Users/钱成城/Desktop/1/fpc_preprocess/fpc_preprocess/canvas_mask.npy)
- [canvas_mask.json](C:/Users/钱成城/Desktop/1/fpc_preprocess/fpc_preprocess/canvas_mask.json)

静态输入还应补充两类配置：

- `material_profile.json`
- `mesh_profile.json`

### 5.2 布局输入 `layouts.jsonl`

每行一个布局记录，推荐字段如下：

```json
{
  "schema_version": "layout_v1",
  "layout_id": "layout_rl2m_000123",
  "board_id": "wandai_hw_v2p4",
  "source_type": "rl_2m",
  "source_run": "fpc_v2_20260401_215309_resume",
  "seed": 137,
  "grid_size": 40,
  "mm_per_cell": 1.84,
  "hpwl_mm": 924.6,
  "n_components": 112,
  "components": [
    {
      "refdes": "U1",
      "x_mm": 12.88,
      "y_mm": 18.40,
      "w_mm": 4.20,
      "h_mm": 4.20,
      "rot_deg": 0,
      "type": "IC",
      "height_mm": 0.8,
      "stiffness_proxy": 1.0,
      "is_fixed": false
    }
  ]
}
```

强制字段：

- `layout_id`
- `board_id`
- `source_type`
- `grid_size`
- `mm_per_cell`
- `components`

约束：

- 所有坐标必须为板级物理坐标，不允许混用格点坐标
- `rot_deg` 第一版限定为 `0`
- `components` 顺序建议稳定，按 `refdes` 排序

### 5.3 载荷输入 `load_cases.csv`

建议字段：

```text
load_id,load_family,k_x_1_per_mm,k_y_1_per_mm,bc_type,t_sub_scale,E_sub_scale,E_pkg_scale,load_group,notes
load_typ_001,bending,0.10,0.00,two_edge_clamped,1.00,1.00,1.00,typical,baseline x-bend
```

字段说明：

- `load_id`：唯一工况编号
- `load_family`：第一版固定为 `bending`
- `k_x_1_per_mm`、`k_y_1_per_mm`：双轴曲率
- `bc_type`：边界条件枚举
- `t_sub_scale`：基板厚度倍率
- `E_sub_scale`：基板模量倍率
- `E_pkg_scale`：器件等效模量倍率
- `load_group`：`typical / extreme / perturb`

### 5.4 材料配置 `material_profile.json`

建议包含：

- `board_id`
- `substrate_E_mpa`
- `substrate_nu`
- `substrate_thickness_mm`
- `pkg_default_E_mpa`
- `pkg_default_nu`
- `adhesive_E_mpa`
- `adhesive_thickness_mm`
- `profile_version`

### 5.5 网格配置 `mesh_profile.json`

建议包含：

- `global_seed_size_mm`
- `local_refine_near_component`
- `local_refine_radius_mm`
- `element_type`
- `mesh_quality_threshold`
- `profile_version`

---

## 6. 作业展开规则

### 6.1 作业定义

一个仿真作业定义为：

`job = layout_id × load_id × material_profile × mesh_profile`

建议 `job_id` 命名规则：

`job_<layout_id>__<load_id>__m<material_version>__g<mesh_version>`

示例：

`job_layout_rl2m_000123__load_typ_001__m01__g01`

### 6.2 作业状态机

每个作业必须落到以下状态之一：

- `queued`
- `running`
- `succeeded`
- `failed_precheck`
- `failed_solver`
- `failed_postprocess`
- `skipped_duplicate`

状态写入：

- `runs/<job_id>/status.json`
- `aggregated/failures.csv`

---

## 7. 输出规范

### 7.1 单作业输出 `response_summary.json`

建议字段：

```json
{
  "schema_version": "response_v1",
  "job_id": "job_layout_rl2m_000123__load_typ_001__m01__g01",
  "layout_id": "layout_rl2m_000123",
  "load_id": "load_typ_001",
  "solver_status": "succeeded",
  "runtime_s": 127.4,
  "mesh_quality_ok": true,
  "sigma_vm_max_mpa": 86.2,
  "sigma_vm_p95_mpa": 63.8,
  "high_stress_area_ratio": 0.041,
  "sigma_interface_max_mpa": 54.3,
  "hotspot_x_mm": 13.22,
  "hotspot_y_mm": 18.77,
  "script_version": "post_v1",
  "odb_relpath": "artifacts/job.odb"
}
```

### 7.2 聚合输出 `responses.csv`

最低要求字段：

```text
job_id,layout_id,load_id,solver_status,runtime_s,mesh_quality_ok,sigma_vm_max_mpa,sigma_vm_p95_mpa,high_stress_area_ratio,sigma_interface_max_mpa,hotspot_x_mm,hotspot_y_mm,script_version
```

### 7.3 失败输出 `failures.csv`

最低要求字段：

```text
job_id,layout_id,load_id,stage,error_code,error_message,retry_count,last_update_time
```

说明：

- `error_message` 允许截断
- 完整日志保留在对应 `runs/<job_id>/` 目录

---

## 8. 预检查规则

仿真启动前必须执行预检查：

1. `layout_id`、`load_id` 唯一且存在
2. 所有器件都落在合法板框内
3. 无器件重叠
4. 组件尺寸、厚度、刚度代理值完整
5. 材料配置和网格配置文件存在
6. 工况字段在允许范围内

若不通过，直接进入 `failed_precheck`，不得启动 Abaqus 作业。

---

## 9. 后处理规则

### 9.1 必须提取的指标

Phase 4 v1 强制提取：

- `sigma_vm_max_mpa`
- `sigma_vm_p95_mpa`
- `high_stress_area_ratio`
- `hotspot_x_mm`
- `hotspot_y_mm`

建议同时提取：

- `sigma_interface_max_mpa`
- `strain_max`
- `critical_component_refdes`

### 9.2 高应力区定义

第一版建议统一为：

`von_mises >= 0.8 * sigma_vm_max`

然后以面积占总有效面积的比例定义 `high_stress_area_ratio`。

若后续发现该定义过于依赖峰值，可改为基于绝对阈值或 `p95` 阈值。

### 9.3 热点坐标定义

- 使用全场最大 Von-Mises 对应节点或单元中心坐标
- 坐标系统一为板级左上或左下原点，必须在脚本里固定
- 一旦选定，不允许混用

建议第一版统一为“左上为原点，x 向右，y 向下”，与当前可视化脚本保持直觉一致。

---

## 10. 脚本边界与接口

## 10.1 `export_layouts_for_abaqus.py`

职责：

- 从随机布局、RL 布局或已有数据文件导出规范化 `layouts.jsonl`

建议接口：

```bash
python export_layouts_for_abaqus.py ^
  --source rl_2m ^
  --model-dir fpc_preprocess/fpc_preprocess/fpc_rl_models/fpc_v2_20260401_215309_resume ^
  --num-layouts 200 ^
  --out stress_pipeline/inputs/layouts/layouts.jsonl
```

输出：

- `layouts.jsonl`
- `layout_export_manifest.json`

## 10.2 `generate_load_cases.py`

职责：

- 按典型、极限、扰动三层策略生成 `load_cases.csv`

建议接口：

```bash
python generate_load_cases.py ^
  --profile bending_v1 ^
  --num-typical 6 ^
  --num-extreme 3 ^
  --num-perturb 3 ^
  --out stress_pipeline/inputs/load_cases/load_cases.csv
```

## 10.3 `run_abaqus_batch.py`

职责：

- 读取 `jobs.csv`
- 为每个作业生成 CAE/INP
- 调用 Abaqus
- 记录状态和日志

建议调用方式：

```bash
abaqus cae noGUI=run_abaqus_batch.py -- ^
  --job-manifest stress_pipeline/inputs/job_manifest/jobs.csv ^
  --out-root stress_pipeline/runs ^
  --max-parallel 4 ^
  --resume
```

## 10.4 `postprocess_stress_results.py`

职责：

- 从单作业 ODB 或报告文件提取 stress summary
- 写入 `response_summary.json`

建议接口：

```bash
abaqus cae noGUI=postprocess_stress_results.py -- ^
  --run-dir stress_pipeline/runs/job_layout_rl2m_000123__load_typ_001__m01__g01
```

## 10.5 `build_stress_dataset.py`

职责：

- 聚合全部单作业输出
- 生成 `responses.csv`、`failures.csv`
- 固化版本清单

建议接口：

```bash
python build_stress_dataset.py ^
  --runs-root stress_pipeline/runs ^
  --out-dir stress_pipeline/aggregated
```

---

## 11. 最小验收标准

Phase 4 pilot 数据流水线达到以下条件，视为可用：

1. 可稳定导出 `100+` 个布局
2. 可稳定生成 `8-12` 个弯曲工况
3. 至少完成 `500+` 个成功仿真作业
4. 成功样本全部具有统一字段的 `response_summary`
5. 所有失败样本都能在 `failures.csv` 中定位原因
6. 同一输入重复构建时 `job_id` 稳定不变

---

## 12. 与后续 stress surrogate 的交界面

本规范的最终交付面向下一阶段的 [STRESS_SURROGATE_SCHEMA_AND_INTERFACE_SPEC.md](C:/Users/钱成城/Desktop/1/STRESS_SURROGATE_SCHEMA_AND_INTERFACE_SPEC.md)。

对接最小集合为：

- `layouts.jsonl`
- `load_cases.csv`
- `responses.csv`
- `dataset_build_manifest.json`

只要这四项稳定，surrogate 训练脚本就可以独立迭代，不必反复耦合 Abaqus 侧代码。
