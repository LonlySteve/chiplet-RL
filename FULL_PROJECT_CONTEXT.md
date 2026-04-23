
# FlexChip 项目完整上下文文档（跨平台迁移专用）
# 用途：喂给新的 Antigravity / Claude Code / Cursor 等 AI 助手，让它们立刻理解整个项目

---

## 🌟 一句话定位
**FlexChip** = 全球首个"应力感知"的柔性微系统 AI 自动布局平台。基于 Google AlphaChip 深度二次开发，用强化学习 + 图神经网络在异形柔性基板上自动摆放电子元器件。

---

## 📁 项目目录结构

```
项目根目录/
├── CLAUDE.md                         # Claude Code 自动读取的持久化记忆文件
├── FULL_PROJECT_CONTEXT.md           # 本文件（给 AI 助手的完整上下文）
├── PROJECT_HANDOFF.md                # 初版交接文档（芯片级 AlphaChip 部分）
│
├── circuit_training-main/            # Google AlphaChip 核心库（已深度魔改）
│   └── circuit_training/
│       ├── environment/
│       │   ├── plc_client_os.py      # ⭐ 纯 Python RL 环境（替代 C++）
│       │   └── mechanical_stress.py  # ⭐ PyTorch 应力代理模型推理引擎
│       ├── learning/                 # PPO 训练代码
│       ├── model/                    # GNN 策略/价值网络定义
│       ├── dreamplace/               # Force-Directed 软摆放引擎
│       └── grouping/, utils/         # 预处理工具
│
├── fpc_preprocess/                   # ⭐ 柔性微系统数据管线（我们新建的核心模块）
│   ├── parse_bom.py                  # BOM Excel → 元器件几何特征 JSON
│   ├── parse_netlist.py              # Protel 网表 → 图拓扑 JSON
│   ├── parse_dxf_mask.py             # DXF 板框 → 200×200 二值画布掩码
│   ├── validate_pipeline.py          # 数据一致性校验
│   ├── random_placer.py              # 蒙特卡洛随机版图生成器
│   ├── score_placements.py           # HPWL 线长打分器
│   ├── export_pretrain_dataset.py    # 导出 PyTorch 预训练数据集 (.npz)
│   ├── build_pyg_dataset.py          # 转换为 PyG 图数据格式
│   ├── gnn_encoder.py                # ⭐ GAT 图注意力网络 Encoder 架构定义
│   ├── train_gnn.py                  # GNN Encoder 预训练脚本
│   ├── components_features.json      # 112 个元器件的几何特征
│   ├── netlist_graph.json            # 76 个网络 / 2916 条边的连接图谱
│   ├── canvas_mask.npy               # 200×200 异形画布二值掩码
│   ├── canvas_mask.json              # 掩码元数据（缩放比、偏移、板尺寸）
│   ├── gnn_encoder_pretrained.pth    # ⭐ 预训练好的 GAT Encoder 权重（448KB）
│   ├── pyg_dataset.pt                # PyG 图数据集（27MB）
│   ├── pretrain_data.npz             # 完整预训练数据集（1.3GB）
│   └── placements_dataset.json       # 8602 个版图原始坐标（167MB）
│
├── wandai_data/                      # 万代微系统工程原始设计数据
│   ├── BOM_HW_V2.4_HW_V2.4_2026-03-27.xlsx
│   ├── Netlist_HW_V2.4_2026-03-27.net
│   └── DXF_HW_V2.4_2026-03-27_AutoCAD2007.dxf
│
├── run_flex_chip.sh                  # AlphaChip PPO 训练主启动脚本
├── train_surrogate.py                # 机械应力代理模型训练脚本
├── stress_surrogate.pth              # 已训练的芯片级应力代理模型权重
└── stress_dataset(1).csv             # Ansys 有限元扫参原始数据
```

---

## 🏗️ 已完成的工作（按时间线）

### Phase 0: AlphaChip 核心修复
- 修复 `plc_client_os.py` 的 `can_place_node()` 越界漏洞
- 增加了宏单元物理尺寸边界校验和合法掩码生成

### Phase 1: FPC 数据解析管线
- 从硬件工程师的原始 EDA 文件（BOM/DXF/Netlist）提取出 RL 环境所需的三大要素：
  - 112 个元器件的几何尺寸（components_features.json）
  - 76 个网络 / 2916 条边的图拓扑（netlist_graph.json）
  - 200×200 异形画布二值掩码（canvas_mask.npy）

### Phase 2: 随机版图生成与 HPWL 打分
- 蒙特卡洛生成 10000 种随机合法版图（成功 8602 个，86%成功率）
- 计算每个版图的 HPWL 分数（Min=5653, Max=10250, Mean=7826, Std=678）
- 导出 1.3GB 的 PyTorch 预训练数据集（pretrain_data.npz）

### Phase 3: GNN Encoder 预训练
- 使用 GAT（Graph Attention Network）架构：6维节点特征 → 三层多头注意力 → 全局池化 → MLP
- 在 8602 个标注版图上训练，Early Stop @ Epoch 118
- **最终指标：Val R² = 0.69, Val MAE = 0.065**
- 导出预训练权重 gnn_encoder_pretrained.pth

---

## ⏳ 待完成工作（优先级排序）

### Phase 5（推荐下一步）: FPC RL 环境搭建与训练
- 编写 `fpc_env.py`（Gym 风格环境：智能体逐步放置 112 个元件到异形画布）
- 编写 `train_fpc_rl.py`（PPO 训练脚本，用预训练 GAT Encoder 初始化价值网络）
- 先用纯 HPWL 作为 Reward 跑通端到端管线

### Phase 4: Abaqus 应力仿真接入
- 编写 Abaqus Python 自动化弯曲仿真脚本
- 为版图补充 Stress_Score 标签
- 训练多目标代理模型（HPWL + Stress）

### Phase 6: 优化与扩展
- 接入更多微系统网表进行跨网表预训练
- 引入热学仿真（Thermal Score）
- 版图可视化仪表盘

---

## 🔧 技术栈与依赖

```
Python 3.8+
PyTorch >= 2.0
torch_geometric (PyG)
numpy, pandas, openpyxl
ezdxf (DXF解析)
Pillow (PIL)
scikit-learn
matplotlib, tqdm
```

### Windows 安装命令
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install torch_geometric torch-scatter torch-sparse
pip install numpy pandas openpyxl ezdxf Pillow scikit-learn matplotlib tqdm
```

---

## 🤖 AI 协作工作流

### Antigravity 负责（架构师 🧠）
- 项目规划与 implementation_plan.md 制定
- 代码审查与 Bug 诊断
- 训练结果可视化审核
- 跨会话知识管理

### Claude Code 负责（工程师 🤲）
- 批量代码编写与修改
- 终端脚本运行与调试
- Git 版本控制
- 依赖安装与环境配置

### 协作模式
1. 用户向 Antigravity 描述需求
2. Antigravity 输出 implementation_plan.md
3. 用户将计划书路径传给 Claude Code 执行
4. Claude Code 完成后用户将结果反馈给 Antigravity 审核
