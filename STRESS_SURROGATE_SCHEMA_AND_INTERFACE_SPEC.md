# FlexChip Stress Surrogate 数据 Schema 与脚本接口规范

最后更新：2026-04-08

## 1. 文档目标

本规范定义 FlexChip Phase 4 中 stress surrogate 的：

- 原始数据 schema
- 训练就绪数据 schema
- 模型 bundle 规范
- 训练、评估、推理脚本接口
- 与 RL 侧的最小调用契约

本规范只覆盖机械应力，不覆盖热场。

---

## 2. 设计目标

stress surrogate 的第一版目标不是直接输出“好/坏”，而是预测条件应力响应：

`f(layout, load_condition) -> stress_metrics`

然后由上层 evaluator 基于预测结果计算鲁棒分数。

---

## 3. 数据层级

建议把数据拆成三层：

### 3.1 Raw Layer

来自 Abaqus 管线的原始规范化表：

- `layouts.jsonl`
- `load_cases.csv`
- `responses.csv`

### 3.2 Training Layer

面向 PyTorch 训练的派生张量：

- `layout_raster.npy` 或 `layout_raster.npz`
- `load_vec.npy`
- `targets.npy`
- `target_mask.npy`
- `sample_weight.npy`
- `splits.json`
- `manifest.json`

### 3.3 Model Layer

训练完成后的可部署 bundle：

- `weights.pt`
- `normalizers.npz`
- `bundle_manifest.json`
- `metrics.json`

---

## 4. 原始数据 Schema

### 4.1 `layouts.jsonl`

`layouts.jsonl` 为主索引表，每行一个布局。

强制字段：

- `schema_version: str`
- `layout_id: str`
- `board_id: str`
- `source_type: str`
- `grid_size: int`
- `mm_per_cell: float`
- `components: list[object]`

推荐字段：

- `source_run: str | null`
- `seed: int | null`
- `hpwl_mm: float | null`
- `n_components: int`

`components[*]` 建议字段：

- `refdes: str`
- `x_mm: float`
- `y_mm: float`
- `w_mm: float`
- `h_mm: float`
- `rot_deg: int`
- `type: str`
- `height_mm: float`
- `stiffness_proxy: float`
- `is_fixed: bool`

### 4.2 `load_cases.csv`

强制字段：

- `load_id`
- `load_family`
- `k_x_1_per_mm`
- `k_y_1_per_mm`
- `bc_type`
- `t_sub_scale`
- `E_sub_scale`
- `E_pkg_scale`

推荐字段：

- `load_group`
- `notes`

### 4.3 `responses.csv`

强制字段：

- `job_id`
- `layout_id`
- `load_id`
- `solver_status`
- `sigma_vm_max_mpa`
- `sigma_vm_p95_mpa`
- `high_stress_area_ratio`

推荐字段：

- `sigma_interface_max_mpa`
- `hotspot_x_mm`
- `hotspot_y_mm`
- `runtime_s`
- `mesh_quality_ok`
- `script_version`

约束：

- 只有 `solver_status == succeeded` 的样本进入训练层
- 可选标签若缺失，必须通过 `target_mask` 显式标出

---

## 5. 训练层 Schema

## 5.1 样本定义

训练层的一个样本等价于：

`sample = layout_id × load_id`

样本数应等于 `responses.csv` 中成功样本数。

## 5.2 Layout Raster `layout_raster`

第一版推荐使用规则栅格输入，便于快速起步。

建议张量形状：

`[N, C, H, W]`

推荐：

- `H = W = 64` 或 `128`
- `C = 6`

建议固定通道顺序：

1. `board_mask`
2. `component_occupancy`
3. `component_height`
4. `component_stiffness`
5. `ic_mask`
6. `connector_mask`

归一化规则：

- mask 类通道取值 `0/1`
- 高度类通道按数据集 `max_height_mm` 归一化到 `[0,1]`
- 刚度代理按数据集统计量归一化到 `[0,1]`

### 5.3 Load Vector `load_vec`

建议张量形状：

`[N, D_load]`

建议字段顺序固定为：

1. `k_x_1_per_mm`
2. `k_y_1_per_mm`
3. `bc_type_onehot[0]`
4. `bc_type_onehot[1]`
5. `bc_type_onehot[2]`
6. `t_sub_scale`
7. `E_sub_scale`
8. `E_pkg_scale`

说明：

- `bc_type` 在 raw schema 中保留字符串
- 在 training layer 中统一 one-hot
- one-hot 映射表必须写入 `manifest.json`

### 5.4 Targets `targets`

建议张量形状：

`[N, T]`

Phase 4 v1 建议输出顺序：

1. `sigma_vm_max_mpa`
2. `sigma_vm_p95_mpa`
3. `high_stress_area_ratio`
4. `sigma_interface_max_mpa`
5. `hotspot_x_norm`
6. `hotspot_y_norm`

说明：

- `hotspot_x_norm`、`hotspot_y_norm` 使用板级归一化坐标
- 若 `sigma_interface_max_mpa` 未提取，则对应 `target_mask` 置 0

### 5.5 Target Mask `target_mask`

建议张量形状：

`[N, T]`

语义：

- `1` 表示该标签有效
- `0` 表示该标签缺失，不参与损失

### 5.6 Sample Weight `sample_weight`

建议张量形状：

`[N]`

第一版推荐：

- 默认权重为 `1.0`
- 对极高风险样本提高权重
- 对 `extreme` 工况可提升倍率

一个可行策略：

- `typical = 1.0`
- `perturb = 1.2`
- `extreme = 1.5`

---

## 6. 清单文件 `manifest.json`

训练层必须附带一个 `manifest.json`，至少包含：

```json
{
  "schema_version": "stress_surrogate_dataset_v1",
  "raster_size": 64,
  "layout_channels": [
    "board_mask",
    "component_occupancy",
    "component_height",
    "component_stiffness",
    "ic_mask",
    "connector_mask"
  ],
  "load_fields": [
    "k_x_1_per_mm",
    "k_y_1_per_mm",
    "bc_type_onehot[0]",
    "bc_type_onehot[1]",
    "bc_type_onehot[2]",
    "t_sub_scale",
    "E_sub_scale",
    "E_pkg_scale"
  ],
  "target_fields": [
    "sigma_vm_max_mpa",
    "sigma_vm_p95_mpa",
    "high_stress_area_ratio",
    "sigma_interface_max_mpa",
    "hotspot_x_norm",
    "hotspot_y_norm"
  ],
  "bc_type_vocab": [
    "two_edge_clamped",
    "one_edge_clamped",
    "four_corner_support"
  ],
  "normalization": {
    "load": "zscore_or_minmax",
    "target": "zscore"
  }
}
```

---

## 7. 数据切分规范

不能只做随机样本切分。

建议至少生成以下切分：

- `split_random_v1`
- `split_holdout_layout_family_v1`
- `split_holdout_load_interp_v1`
- `split_holdout_load_extrap_v1`

`splits.json` 示例：

```json
{
  "split_random_v1": {
    "train": ["sample_000001", "sample_000002"],
    "val": ["sample_000101"],
    "test": ["sample_000201"]
  }
}
```

如果样本量很大，可改为保存整数索引数组。

---

## 8. 脚本接口规范

## 8.1 `build_stress_surrogate_dataset.py`

职责：

- 读取 raw layer
- 栅格化布局
- 编码载荷
- 构建 targets、mask、weight
- 生成 splits 和 manifest

建议接口：

```bash
python build_stress_surrogate_dataset.py ^
  --layouts stress_pipeline/inputs/layouts/layouts.jsonl ^
  --loads stress_pipeline/inputs/load_cases/load_cases.csv ^
  --responses stress_pipeline/aggregated/responses.csv ^
  --raster-size 64 ^
  --out-dir stress_pipeline/surrogate_dataset_v1
```

输出：

- `layout_raster.npz`
- `load_vec.npy`
- `targets.npy`
- `target_mask.npy`
- `sample_weight.npy`
- `sample_index.csv`
- `splits.json`
- `manifest.json`

## 8.2 `train_stress_surrogate.py`

职责：

- 加载训练层数据
- 训练 conditional surrogate
- 导出检查点和训练元数据

建议接口：

```bash
python train_stress_surrogate.py ^
  --dataset-dir stress_pipeline/surrogate_dataset_v1 ^
  --model cnn_fusion_v1 ^
  --loss huber ^
  --epochs 200 ^
  --batch-size 64 ^
  --device cuda ^
  --out-dir stress_pipeline/models/stress_surrogate_v1
```

输出：

- `weights.pt`
- `normalizers.npz`
- `train_config.json`
- `train_history.csv`
- `metrics_val.json`

## 8.3 `evaluate_stress_surrogate.py`

职责：

- 在不同 split 上评估回归、排序、约束识别和校准能力

建议接口：

```bash
python evaluate_stress_surrogate.py ^
  --model-dir stress_pipeline/models/stress_surrogate_v1 ^
  --dataset-dir stress_pipeline/surrogate_dataset_v1 ^
  --split split_holdout_layout_family_v1 ^
  --out-dir stress_pipeline/eval/stress_surrogate_v1_layout_family
```

输出：

- `metrics.json`
- `predictions.csv`
- `ranking_report.json`
- `calibration_report.json`

## 8.4 `rank_layouts_by_stress.py`

职责：

- 对一组候选布局在指定工况集下打分并排序

建议接口：

```bash
python rank_layouts_by_stress.py ^
  --model-dir stress_pipeline/models/stress_surrogate_v1 ^
  --layouts stress_pipeline/inputs/layouts/layouts.jsonl ^
  --loads stress_pipeline/inputs/load_cases/load_cases.csv ^
  --risk-config risk_config_v1.json ^
  --out ranking_v1.csv
```

输出字段建议：

- `layout_id`
- `risk_mean`
- `risk_cvar95`
- `risk_worst`
- `score_total`
- `rank`

## 8.5 `export_stress_surrogate_bundle.py`

职责：

- 将训练结果导出为部署 bundle

建议接口：

```bash
python export_stress_surrogate_bundle.py ^
  --model-dir stress_pipeline/models/stress_surrogate_v1 ^
  --dataset-dir stress_pipeline/surrogate_dataset_v1 ^
  --out-dir stress_pipeline/bundles/stress_surrogate_v1_bundle
```

---

## 9. Bundle 规范

部署 bundle 目录建议如下：

```text
stress_surrogate_v1_bundle/
├── weights.pt
├── normalizers.npz
├── bundle_manifest.json
├── metrics.json
└── risk_config_default.json
```

`bundle_manifest.json` 至少包含：

- `bundle_version`
- `model_name`
- `schema_version`
- `layout_channels`
- `load_fields`
- `target_fields`
- `bc_type_vocab`
- `raster_size`
- `trained_on_dataset`

---

## 10. Python 推理接口契约

建议后续实现一个独立模块：

`fpc_preprocess/fpc_preprocess/stress_surrogate.py`

推荐暴露两个核心接口：

```python
predict(layout_record: dict, load_record: dict) -> dict
score_layout(layout_record: dict, load_records: list[dict], risk_cfg: dict) -> dict
```

### 10.1 `predict(...)`

输入：

- 单个布局记录
- 单个载荷记录

输出建议字段：

- `sigma_vm_max_mpa`
- `sigma_vm_p95_mpa`
- `high_stress_area_ratio`
- `sigma_interface_max_mpa`
- `hotspot_x_mm`
- `hotspot_y_mm`
- `uncertainty`

### 10.2 `score_layout(...)`

输入：

- 单个布局记录
- 多个载荷记录
- 风险函数配置

输出建议字段：

- `risk_mean`
- `risk_cvar95`
- `risk_worst`
- `score_total`
- `per_load_predictions`

---

## 11. 与 RL 侧接口契约

Phase 4 第一版不建议在 [fpc_env.py](C:/Users/钱成城/Desktop/1/fpc_preprocess/fpc_preprocess/fpc_env.py) 中逐步调用 surrogate。

对 RL 的最小接口建议为：

```python
score_layout(layout_record, load_records, risk_cfg) -> {
    "score_total": float,
    "risk_mean": float,
    "risk_cvar95": float,
    "risk_worst": float
}
```

RL 侧只消费 `score_total` 作为终局奖励组成部分，其他字段用于日志与分析。

---

## 12. 模型质量门槛

surrogate 进入 RL 前，建议至少满足：

1. `sigma_vm_max_mpa` 与 `sigma_vm_p95_mpa` 在主测试集上达到稳定相关性
2. 对布局重排任务，`top-k` 高风险识别明显优于随机
3. 对极限工况，约束违规识别召回率足够高
4. 不确定性分数与实际误差正相关

如果只满足点值 MAE，而排序能力和约束识别很差，不建议接入 RL。

---

## 13. 与旧 stress 原型的关系

当前旧模块 [mechanical_stress.py](C:/Users/钱成城/Desktop/1/circuit_training-main%202/circuit_training-main/circuit_training/environment/mechanical_stress.py) 只适合：

- 参考最基本的模型加载结构
- 参考 checkpoint 中 `weights + normalizers` 的打包方式

它不适合作为本规范的最终接口标准，因为它：

- 没有 `load_condition` 输入
- 不是板级模型
- 只看 pair-level 几何关系
- 不能处理多器件布局风险聚合

---

## 14. 最小可行实现顺序

建议实现顺序如下：

1. 先实现 `build_stress_surrogate_dataset.py`
2. 再实现 `train_stress_surrogate.py`
3. 再实现 `evaluate_stress_surrogate.py`
4. 再实现 `rank_layouts_by_stress.py`
5. 最后实现 RL 侧 `score_layout(...)` 接口

这样可以先证明数据和 surrogate 站得住，再去改 RL。
