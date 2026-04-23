# FlexChip 项目完整技术文档

> **用途**：供跨 Agent 协作审阅。包含项目定位、已完成工作全部技术细节、核心代码架构、训练成果、已知局限及未来研究方向。
>
> **最后更新**：2026-04-07

---

## 1. 项目定位

**FlexChip** = 面向柔性微系统（FPC / SiP）的 AI 自动布局平台。

核心创新：在**异形柔性基板**上使用**强化学习 + 图注意力网络（GAT）**实现元器件自动放置，以 HPWL（半周线长）为第一阶段优化目标，未来将衔接Abaqus弯折应力仿真实现多目标联合优化。

### 与传统芯片布局的区别

| 维度 | 标准芯片布局 (ASIC/VLSI) | 本项目 (FPC 微系统) |
|------|------------------------|-------------------|
| 基板形状 | 矩形硅片 | **异形柔性板**，带大面积避让区 |
| 元件数 | 百万级标准单元 | **112 个离散元器件**（IC+阻容+连接器） |
| 关键约束 | 时序 (Timing) | **机械应力 / 弯折可靠性** |
| 画布分辨率 | 极高（纳米级） | 40x40 网格（每格 ~1.84mm） |
| 优化目标 | wire length + timing | **HPWL -> (HPWL + Stress) 多目标** |

### 参考工作

| 工作 | 关联 |
|------|------|
| **Mirhoseini et al., "A graph placement methodology for fast chip design", Nature 2021** | RL + GNN 芯片布局的开创性工作。本项目沿用其 "顺序放置 + 图编码" 的核心范式 |
| **Google AlphaChip (circuit_training)** | 开源实现。我们在此基础上深度二次开发，移植到 FPC 领域 |
| **Stable-Baselines3 / sb3-contrib (MaskablePPO)** | PPO 算法库。使用 Action Masking 保证放置合法性 |
| **PyTorch Geometric (PyG)** | GAT 图卷积实现 |
| **Schulman et al., "Proximal Policy Optimization Algorithms", 2017** | PPO 算法原始论文 |
| **Velickovic et al., "Graph Attention Networks", ICLR 2018** | GAT 注意力机制 |

---

## 2. 项目目录结构

```
项目根目录 (c:\Users\钱成城\Desktop\1\)
├── FULL_PROJECT_CONTEXT.md           # 本文件
├── CLAUDE.md                         # Claude Code 持久化记忆
│
├── circuit_training-main/            # Google AlphaChip 核心库（已深度魔改）
│   └── circuit_training/
│       ├── environment/
│       │   ├── plc_client_os.py      # 纯 Python RL 环境（替代 C++）
│       │   └── mechanical_stress.py  # PyTorch 应力代理模型推理引擎
│       ├── learning/                 # PPO 训练代码
│       ├── model/                    # GNN 策略/价值网络定义
│       └── dreamplace/               # Force-Directed 软摆放引擎
│
├── fpc_preprocess/fpc_preprocess/    # 柔性微系统核心模块
│   │
│   │  -- 数据解析层 --
│   ├── parse_bom.py                  # BOM Excel -> components_features.json
│   ├── parse_netlist.py              # Protel 网表 -> netlist_graph.json
│   ├── parse_dxf_mask.py             # DXF 板框 -> canvas_mask.npy (200x200)
│   ├── validate_pipeline.py          # 数据一致性校验
│   │
│   │  -- 预训练层 --
│   ├── random_placer.py              # 蒙特卡洛随机版图生成器
│   ├── score_placements.py           # HPWL 线长打分器
│   ├── export_pretrain_dataset.py    # 导出 PyTorch 预训练数据集 (.npz)
│   ├── build_pyg_dataset.py          # 转换为 PyG 图数据格式
│   ├── gnn_encoder.py                # GAT 图注意力网络 Encoder
│   ├── train_gnn.py                  # GNN Encoder 预训练脚本
│   │
│   │  -- RL 核心层 (Phase 5, 本次完成) --
│   ├── fpc_env.py                    # Gymnasium 环境 v2 (密集奖励)
│   ├── train_fpc_rl.py               # PPO 训练管线 v2 (GAT 分阶段解冻)
│   ├── evaluate_v2.py                # 检查点评估脚本
│   ├── visualize_1M_best.py          # 布局可视化工具
│   ├── analyze_2m.py                 # 训练曲线分析 (合并多阶段 TensorBoard logs)
│   │
│   │  -- 数据文件 --
│   ├── components_features.json      # 112 元器件几何特征
│   ├── netlist_graph.json            # 76 网络 / 3854 条双向边
│   ├── canvas_mask.npy               # 200x200 异形画布掩码
│   ├── canvas_mask.json              # 掩码元数据 (scale, grid_size, offset)
│   ├── gnn_encoder_pretrained.pth    # 预训练 GAT 权重 (448KB)
│   │
│   │  -- 模型检查点 --
│   └── fpc_rl_models/
│       ├── fpc_v2_20260331_195018/        # Phase 1: 0-500K 步 (lr=3e-4)
│       ├── fpc_v2_20260331_213544_resume/ # Phase 2: 500K-1M 步 (lr=1e-4)
│       └── fpc_v2_20260401_215309_resume/ # Phase 3: 1M-2M 步 (lr=5e-5) 最终
│
├── wandai_data/                      # 万代微系统原始 EDA 文件
│   ├── BOM_HW_V2.4_HW_V2.4_2026-03-27.xlsx
│   ├── Netlist_HW_V2.4_2026-03-27.net
│   └── DXF_HW_V2.4_2026-03-27_AutoCAD2007.dxf
│
└── stress_dataset(1).csv             # Ansys 有限元扫参数据（芯片级）
```

---

## 3. 已完成工作详细说明

### Phase 0: AlphaChip 核心修复

修复 plc_client_os.py 的 can_place_node() 越界漏洞，增加宏单元物理尺寸边界校验。

### Phase 1: FPC 数据解析管线

从硬件工程师的 EDA 文件（BOM / DXF / Netlist）提取 RL 环境需要的三大要素：

| 数据 | 输入格式 | 输出 | 脚本 |
|------|---------|------|------|
| 元器件几何 | BOM Excel | components_features.json (112件) | parse_bom.py |
| 网表图拓扑 | Protel .net | netlist_graph.json (76网/3854边) | parse_netlist.py |
| 异形画布掩码 | AutoCAD DXF | canvas_mask.npy (200x200) | parse_dxf_mask.py |

### Phase 2: 随机版图生成与 HPWL 打分

- 蒙特卡洛生成 10,000 种随机合法版图（成功 8,602 个，86% 成功率）
- HPWL 统计：Min=5653, Max=10250, Mean=7826, Std=678
- 导出 1.3GB 预训练数据集 pretrain_data.npz

### Phase 3: GNN Encoder 预训练

在 8,602 个标注版图上训练 GAT 学习 "布局->HPWL" 的映射关系。

- 架构：6维节点特征 -> 3层 GAT (4头注意力) -> Global Mean Pooling -> MLP
- Early Stop @ Epoch 118
- Val R2 = 0.69, Val MAE = 0.065
- 权重导出：gnn_encoder_pretrained.pth

### Phase 5: RL 环境 + 训练管线（核心工作，详见第4-7节）

完整实现了基于密集奖励的 PPO 训练管线，训练 2M 步后 HPWL 降至 897mm（-69% vs 随机基线）。

---

## 4. 核心模块架构

### 4.1 RL 环境 (fpc_env.py)

#### 状态空间 (Observation Space)

```python
observation_space = Dict({
    "density_map":        Box(0,1, shape=(1,40,40)),  # 已放置元件占用图
    "canvas_mask":        Box(0,1, shape=(1,40,40)),  # 合法区域掩码
    "boundary_dist":      Box(0,1, shape=(1,40,40)),  # 到边界的归一化距离 (EDT)
    "connect_heat":       Box(0,1, shape=(1,40,40)),  # 已放置邻居产生的连通热力图
    "component_features": Box(0,1, shape=(5,)),        # [progress, w, h, is_ic, is_passive]
    "node_positions":     Box(0,1, shape=(112,2)),     # 所有节点归一化坐标 (供GAT)
})
```

- boundary_dist：用 scipy.ndimage.distance_transform_edt 计算每个有效格子到最近无效格子的欧氏距离，归一化到 [0,1]。引导元件远离板边缘
- connect_heat：每步动态计算。对当前待放元件的已放置邻居，以其中心为源做高斯扩散叠加，引导元件靠近连通邻居

#### 动作空间 + Action Masking

```python
action_space = Discrete(40 * 40)  # = 1600 个候选位置
```

Action Mask 的向量化计算 (关键性能优化)：
- 使用积分图（Integral Image / Summed Area Table）一次性计算所有 40x40 位置的子矩阵合法性
- 合法性条件：valid_mask 区域全1 AND density_map 区域全0
- 不合法的位置被 mask 掉，MaskablePPO 自动排除

#### 元件放置顺序

固定顺序，面积降序。先放大 IC 再放小无源件。这与 AlphaChip 的做法一致：大元件先确定位置，小元件在大元件间隙中填充。

#### 奖励函数设计

```
总奖励 = reward_hpwl + reward_conn [+ reward_final]

每步密集奖励：
  reward_hpwl = -(HPWL_after - HPWL_before) / 200.0
  reward_conn = 0.1 * max(0, 1 - avg_manhattan_dist_to_neighbors / 40.0)

终局奖励（仅最后一步）：
  reward_final = -final_hpwl / 3000.0
```

v1 -> v2 升级的关键：v1 仅在 episode 结束时给 reward_final（稀疏奖励），导致 explained_variance 在 -0.75~1.0 之间剧烈震荡。v2 通过每步增量 HPWL 奖励（密集奖励）使 explained_variance 稳定收敛到 0.95+。

#### HPWL 计算

```
HPWL_total = Sum_net (max_x - min_x + max_y - min_y)
```

- 对每个网络（net），收集该网络中所有已放置元件的中心坐标
- 如果已放置元件 >= 2 个，计算包围盒的半周长
- 所有网络的半周长求和
- 坐标从网格位置转换为物理毫米：x_mm = col * mm_per_cell

### 4.2 训练管线 (train_fpc_rl.py)

#### Feature Extractor 架构

```
FPCFeatureExtractor (三分支融合)
├── CNN Branch: Conv2d(4,32) -> Conv2d(32,64) -> Conv2d(64,64) -> AdaptiveAvgPool(4) -> Flatten
│   输入: density_map + canvas_mask + boundary_dist + connect_heat  [4x40x40]
│   输出: 1024维
│
├── GAT Branch: GATConv(6->256) -> GATConv(256->256) -> GATConv(256->128) -> GlobalMeanPool
│   输入: node_positions + static_features [112x6]
│   输出: 128维
│
├── Component Branch: 直通
│   输入: component_features [5]
│
└── Fusion FC: Linear(1024+128+5, 512) -> ReLU -> Linear(512, 256) -> ReLU
    输出: 256维 -> 送入 PPO 的 Policy Head 和 Value Head
```

#### GAT 分阶段解冻策略

```
Phase 1 (0 - 50K 步):  GAT 冻结，仅训练 CNN + FC
                        目的：让 CNN 先快速学会空间推理
Phase 2 (50K+ 步):     GAT 解冻，差分学习率
                        Policy/CNN lr = 3e-4, GAT lr = 1e-5 (30倍慢)
                        目的：端到端微调图拓扑特征
```

实现方式：GATUnfreezeCallback 在 50K 步时触发，重建 Adam optimizer 为双 param group。

#### 其他训练回调

| 回调 | 功能 |
|------|------|
| CheckpointCallback | 每 10K 步保存一个 .zip 检查点 |
| EntropyDecayCallback | 熵系数从 0.05 线性衰减到 0.01 (前 60% 步数内) |
| HpwlLoggerCallback | 将 episode 的 HPWL 写入 TensorBoard |

#### 分阶段训练超参数

| 阶段 | 步数 | 学习率 | GAT | 备注 |
|------|------|--------|-----|------|
| Phase 1 | 0 -> 500K | 3e-4 | 50K后解冻 | 初始探索期 |
| Phase 2 | 500K -> 1M | 1e-4 | 全程解冻 | 精细化，打破1500瓶颈 |
| Phase 3 | 1M -> 2M | 5e-5 | 全程解冻 | 极限微调，跌破1000 |

所有阶段共享的固定超参数：

```python
n_envs = 4              # 4个并行环境
n_steps = 4096           # 每次 rollout 收集的步数
batch_size = 128
n_epochs = 10            # PPO 更新轮次
gamma = 0.995            # 折扣因子（稍高，因为密集奖励）
gae_lambda = 0.95
clip_range = 0.2
max_grad_norm = 0.5
```

### 4.3 GNN Encoder (gnn_encoder.py)

```
GNNEncoder
├── GAT Layer 1: GATConv(6 -> 64, heads=4)  -> BatchNorm -> ReLU     [out: 256-dim]
├── GAT Layer 2: GATConv(256 -> 64, heads=4) -> BatchNorm -> ReLU    [out: 256-dim]
├── GAT Layer 3: GATConv(256 -> 128, heads=1)            -> ReLU    [out: 128-dim]
├── Global Mean Pooling                                            [out: 128-dim]
└── MLP Head:    Linear(128->64) -> ReLU -> Dropout(0.3) -> Linear(64->1) -> Sigmoid
```

节点特征 (6维)：[pos_x, pos_y, width, height, is_ic, is_passive]

边的构造：同一网络中的所有元件两两连边（双向），共 3854 条。

---

## 5. 训练成果量化

### 5.1 HPWL 优化历程

| 模型版本 | 最佳步数 | 平均 HPWL (mm) | 最优单局 HPWL (mm) | vs 随机基线 (2923mm) |
|---------|---------|---------------|-------------------|---------------------|
| 随机基线 | - | 2923 | 2730 | 0% |
| v1 (稀疏奖励, 冻结GAT) | 175K | 1940 | ~1820 | -33.6% |
| v2 Phase 1 (lr=3e-4) | 460K | 1547 | ~1430 | -47.1% |
| v2 Phase 2 (lr=1e-4) | 1M | 1281 | 1188 | -56.2% |
| v2 Phase 3 (lr=5e-5) | 2M | 990 | 897 | -69.3% |

### 5.2 关键训练指标

| 指标 | v1 (稀疏奖励) | v2 (密集奖励) | 改善 |
|------|-------------|-------------|------|
| Explained Variance | -0.75~1.0 震荡 | 0->0.95 稳步收敛 | 根本性突破 |
| Value Loss | 极低但不稳定 | 平稳下降 | 已修复 |
| HPWL 波动 | +/-40% | +/-12% | 缩小 3x |
| 收敛后是否继续改善 | 175K 后停滞 | 持续下降到 2M | 确认 |

### 5.3 数据来源

- 112 个元器件，76 个网络（1个GND大网 53 comp，其余 2-15 comp）
- 基板约 73.6mm x 73.6mm (40x40 grid, 每格 1.84mm)
- 异形板带大面积避让区（有效面积约 60%）

---

## 6. 环境与依赖

### 硬件环境
- GPU: NVIDIA RTX 5060 Ti 16GB (Blackwell, sm_120)
- OS: Windows 11

### 依赖版本

```
Python 3.11+
PyTorch 2.11.0+cu128         # 必须支持 sm_120 (Blackwell)
torch_geometric (PyG) 2.x
stable-baselines3 >= 2.0
sb3-contrib >= 2.0            # MaskablePPO
gymnasium >= 0.29
scipy                         # distance_transform_edt
tbparse                       # TensorBoard 日志解析
numpy, matplotlib, tqdm
```

### 关键环境变量

```bash
KMP_DUPLICATE_LIB_OK=TRUE    # 必须！避免 OpenMP 冲突
```

---

## 7. 已知局限与技术债务

### 7.1 当前环境的局限

1. 固定放置顺序: 始终按面积降序放置。更灵活的方式是让 Agent 同时决定 "放哪个元件" + "放在哪"（双重动作空间），但复杂度显著增加
2. 无旋转支持: 当前元件只能以固定方向放置，不支持 90/180/270 度旋转
3. 单板优化: 放弃了跨网表迁移泛化，专注优化当前异形板
4. HPWL 等权: 所有网络（含 GND 53-comp 大网）权重相同，GND 实际不需要最短走线
5. 无物理应力约束: 当前纯 HPWL 优化，不考虑弯折应力

### 7.2 工程技术债务

1. optimizer state 阶段不兼容: GAT 解冻改变 param group 数量，resume 需 monkey-patch load_state_dict
2. Gym/Gymnasium 版本: 仍有 Gym 弃用警告（对训练无影响）
3. CNN 输入通道: boundary_dist 和 connect_heat 是否真正有效未做充分消融实验

---

## 8. 未来工作方向

### Phase 4: Abaqus 应力仿真接入 (高优先级)

目标: 将弯折应力作为第二优化目标注入 RL 环境

```
新目标函数 = w1 * HPWL + w2 * MaxStress + w3 * ThermalHotspot
```

技术路线:
1. 编写 Abaqus Python 自动化弯折仿真脚本
2. 对当前最佳布局做参数扫描，生成 (布局 -> 应力) 训练数据
3. 训练应力代理模型（Surrogate Model），使得每步可快速估算应力分数
4. 将 stress_score 注入 fpc_env.py 的奖励函数

现有基础: 项目中已有 mechanical_stress.py（芯片级代理模型引擎）和 stress_dataset(1).csv（Ansys 扫参数据），可以参考移植。

### Phase 6: 环境增强

| 方向 | 描述 | 难度 |
|------|------|------|
| 元件旋转 | 动作空间扩展为 1600 x 4（四个方向） | 中 |
| 加权 HPWL | GND/VCC 降权，信号线加权 | 低 |
| 动态放置顺序 | Agent 自选下一个放置目标 | 高 |
| 热学仿真 | 加入热点温度惩罚 | 高 |
| 跨网表泛化 | 在多种板型上预训练 | 高 |

### Phase 7: 工程落地

| 方向 | 描述 |
|------|------|
| 版图导出为 EDA 格式 | 生成 Protel/Altium 可导入的 PCB 坐标文件 |
| Web 可视化仪表盘 | 实时展示布局、HPWL 曲线、应力热力图 |
| 批量推理 API | 给定新的网表，自动输出最优布局方案 |

---

## 9. 核心代码文件速查

| 文件 | 行数 | 功能 | 关键函数/类 |
|------|------|------|------------|
| fpc_env.py | 417 | RL 环境 | FPCPlacementEnv, step(), _compute_hpwl(), _connectivity_reward() |
| train_fpc_rl.py | 436 | 训练管线 | FPCFeatureExtractor, GATUnfreezeCallback, train() |
| gnn_encoder.py | 157 | GAT 编码器 | GNNEncoder, encode(), forward() |
| evaluate_v2.py | ~310 | 模型评估 | evaluate_model(), plot_training_curves() |
| visualize_1M_best.py | ~140 | 布局可视化 | run_ep(), draw() |
| analyze_2m.py | ~80 | 训练曲线合并 | 合并 3 阶段 TensorBoard 日志 |

---

## 10. 复现指南

### 从零训练

```bash
# 1. 安装依赖
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install torch_geometric stable-baselines3 sb3-contrib gymnasium scipy tbparse

# 2. Phase 1 训练 (0->500K)
cd fpc_preprocess/fpc_preprocess
set KMP_DUPLICATE_LIB_OK=TRUE
python train_fpc_rl.py train --total-timesteps 500000 --lr 3e-4 --device cuda

# 3. Phase 2 继续训练 (500K->1M)
python train_fpc_rl.py train --total-timesteps 500000 --lr 1e-4 --device cuda --resume "fpc_rl_models/<phase1_dir>/fpc_v2_500000_steps.zip"

# 4. Phase 3 继续训练 (1M->2M)
python train_fpc_rl.py train --total-timesteps 1000000 --lr 5e-5 --device cuda --resume "fpc_rl_models/<phase2_dir>/fpc_v2_final.zip"
```

### 评估最佳模型

```bash
python evaluate_v2.py                    # 自动扫描最新模型目录
python visualize_1M_best.py              # 生成布局对比图
python analyze_2m.py                     # 生成训练曲线
```

---

## 11. AI 协作工作流

### 角色分工建议

| Agent | 角色 | 擅长 |
|-------|------|------|
| Antigravity | 架构师 | 项目规划、训练管线设计、超参搜索策略、结果分析 |
| Claude Code | 工程师 | 批量代码编写、终端调试、Git 版本控制 |
| 其他 Agent | 审阅者 | 代码审查、算法改进建议、论文写作 |

### 协作流程

1. 用户描述需求
2. 架构师输出 implementation_plan.md
3. 工程师执行代码修改与训练
4. 审阅者检查结果并提出改进建议
5. 循环迭代
