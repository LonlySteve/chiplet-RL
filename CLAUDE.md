# FlexChip - 柔性微系统 AI 布局项目

## 项目概述
本项目基于 Google AlphaChip (Circuit Training) 深度二次开发，目标是实现**应力感知（Stress-Aware）**的柔性芯片/微系统强化学习自动布局系统。

## 项目架构（核心代码地图）

### AlphaChip 核心 (circuit_training-main/circuit_training/)
- `environment/plc_client_os.py` — 纯 Python RL 环境（替代原 C++ 实现），负责网格化、布局追踪、Cost 计算
- `environment/mechanical_stress.py` — PyTorch 应力代理模型推理引擎
- `learning/` — TF-Agents PPO 训练代码
- `model/` — Edge-based GNN 策略/价值网络

### FPC 微系统数据管线 (fpc_preprocess/)
- `parse_bom.py` — 解析 BOM Excel 提取元器件几何尺寸 → `components_features.json` (112 组件)
- `parse_netlist.py` — 解析 Protel 2.0 网表构建连接图 → `netlist_graph.json` (76 网络, 2916 边)
- `parse_dxf_mask.py` — 解析 DXF 板框生成 RL 网格掩码 → `canvas_mask.npy` (200×200, 32.5% 可放置)
- `validate_pipeline.py` — 数据一致性验证
- `random_placer.py` — 蒙特卡洛随机版图生成器
- `score_placements.py` — HPWL 线长打分器
- `export_pretrain_dataset.py` — 导出 PyTorch 预训练数据集 (.npz)

### 根目录关键文件
- `run_flex_chip.sh` — PPO 训练主启动脚本（Reverb + Collect + Train 三进程）
- `train_surrogate.py` — 机械应力代理模型训练脚本
- `stress_surrogate.pth` — 已训练的应力代理模型权重
- `stress_dataset(1).csv` — Ansys 有限元扫参原始数据集
- `wandai_data/` — 万代微系统工程原始数据（BOM/DXF/Netlist）

## 已完成的工作（截至 2026-03-28）

### Phase 0: AlphaChip 核心修复
- [x] 修复 `plc_client_os.py` 中 `can_place_node()` 越界漏洞：增加了宏单元物理尺寸边界校验
- [x] 修复 `get_node_mask()` 使其返回基于物理约束的合法掩码
- [x] 初始化 Git 仓库 (commit: bbc2a99)

### Phase 1: FPC 数据解析管线
- [x] 解析 BOM → 112 组件几何特征
- [x] 解析 Netlist → 图拓扑 (76 nets, 2916 edges)
- [x] 解析 DXF → 200×200 异形画布二值掩码
- [x] 数据一致性验证通过

### Phase 2: 随机版图生成与打分
- [x] N=100 快速验证通过（100/100 有效版图）
- [x] N=10000 正式生成完成（8602/10000 有效版图，86% 成功率）
- [x] 导出 pretrain_data.npz (1.3GB, density_maps: 8602×200×200, hpwl_labels: 8602×1)
- [x] HPWL 分布：Min=5653, Max=10250, Mean=7826, Std=678

## 待完成工作

### Phase 3: GNN Encoder 预训练
- [x] 安装 torch_geometric
- [x] 构建 PyG 图数据集 (pyg_dataset.pt)
- [x] 设计 GAT Encoder 网络结构 (gnn_encoder.py)
- [x] 训练完成 (Early Stop @ Epoch 118, Val R²=0.69, Val MAE=0.065)
- [x] 导出预训练权重 gnn_encoder_pretrained.pth

### Phase 4: Abaqus 应力仿真接入
- [ ] 编写 Abaqus Python 自动化弯曲仿真脚本
- [ ] 为版图补充 Stress_Score 标签
- [ ] 训练多目标代理模型

## 编码规范
- Python 3.8+，UTF-8 编码
- 所有脚本放在 `fpc_preprocess/` 目录下
- 每完成一个功能模块后 git commit，commit message 格式：`feat/fix(模块): 描述`
- 坐标系统使用毫米（mm）为物理单位
