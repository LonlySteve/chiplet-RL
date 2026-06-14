# FlexChip 布局强化学习算法笔记

日期：2026-05-21  
最近更新：2026-06-14  
范围：本文梳理 FlexChip 当前的布局优化算法，不展开 Abaqus / stress reliability（应力可靠性）代码线。

当前阶段：`physical_hetero_v2` + PPO 已作为高质量布局 teacher（教师策略），后续新增 student distillation（学生蒸馏）、pre-Abaqus candidate pool（Abaqus 前候选池）和 stress-aware offline RL（应力感知离线强化学习）研究线。

## 0. 当前一句话总结

我们把 AD / EDA 版图解析成统一设计数据库，用真实 footprint（物理占地）、pin-aware HPWL（引脚级半周长线长）和 route_score（可布线风险分数）定义布局质量，再用 Maskable PPO（带动作掩码的近端策略优化）在合法离散网格上逐个放置元器件，并把 component-pad-net-region-keepout HeteroGNN（器件-焊盘-网络-区域-禁布异构图神经网络）作为 PPO 的物理先验编码器。

## 1. 总目标

给定一块 FPC / PCB 设计，我们希望自动生成 legal placement（合法布局），并满足三个层级目标：

1. 不违反板形、禁布、器件重叠、出板等硬约束。
2. 在 routability（可布线性）合格的前提下，尽量降低 HPWL（Half-Perimeter Wirelength，半周长线长）。
3. 重点控制 bad tail（坏尾部风险），即少数局部区域特别难布线导致整体失败的风险。

当前理解是：

$$
\min HPWL
$$

subject to（约束于）：

$$
route\_score \leq \tau_{route}, \quad bad\_tail \leq \tau_{tail}
$$

也就是说，HPWL 是主要优化目标；route_score 和 bad_tail 更像布线风险约束，不一定越小越值得牺牲 HPWL。

## 2. 从 AD / EDA 数据到统一设计数据库

### 2.1 需要哪些数据

从 AD / EDA 侧需要抽取的数据包括：

| 数据 | 英文名 | 用途 |
|---|---|---|
| 器件清单 | component / BOM | 知道有哪些器件、类型、封装、初始属性 |
| 真实几何 | geometry summary | 得到 body、pad、copper、keepout 的真实外框 |
| 焊盘 | pad | 计算引脚级 HPWL、逃线压力、pad-net 关系 |
| 网络表 | netlist / net | 计算连接关系、HPWL、布线需求、图边 |
| 板形 | board outline / board mask | 判断异形板可放区域、出板、边界容量 |
| 禁布区域 | keepout | 限制放置和降低局部布线容量 |
| 规则 | design rules | 得到线宽、线距、器件间距、边界间距、可用布线层数 |
| 布线容量 | routing capacity | 估计每个局部区域可承载多少布线 |

这些数据统一进入 design_rule_graph（设计规则图）/ geometry_summary（几何汇总）等结构，后续 HPWL、route_score、动作掩码、GNN 数据集、PPO 奖励都必须使用同一套数据，避免“训练看一种几何，评估看另一种几何”。

### 2.2 真实 footprint 的定义

旧版本的问题是：器件尺寸可能只来自粗略 BOM 尺寸，导致 IC（芯片）和阻容感在可视化和 RL 环境里缺少真实尺寸效应，甚至可能产生无效重叠布局。

当前版本使用真实 footprint（物理占地）：

$$
physical\_w =
\max(w_{body}, w_{copper}, w_{pad}, w_{intrinsic}, w_{bom})
$$

$$
physical\_h =
\max(h_{body}, h_{copper}, h_{pad}, h_{intrinsic}, h_{bom})
$$

考虑 clearance（安全间距）和 keepout（禁布外框）后：

$$
footprint\_w =
\max(physical\_w + 2 \cdot clearance,\; keepout\_w)
$$

$$
footprint\_h =
\max(physical\_h + 2 \cdot clearance,\; keepout\_h)
$$

这套 footprint 同时用于：

- RL 环境中的 action mask（动作掩码）。
- 布局可视化。
- GNN 数据集构建。
- route_score 的 occupancy / obstruction（占用 / 阻挡）估计。

## 3. 网格化布局空间与合法性审计

### 3.1 网格化

布局环境把连续板面离散成 grid（网格）。当前主线已经试过 40、60、80、200 等分辨率；为了保留局部布线风险，后续主实验倾向于使用更高分辨率，尤其是 200 x 200。

每个网格单元记录：

- 是否在 board mask（板形掩码）内。
- 是否属于 keepout（禁布区）。
- 是否已被器件 footprint 占用。
- 到板边的距离。
- 局部 routing capacity（布线容量）。

### 3.2 action mask（动作掩码）

PPO 每一步放置一个器件，动作为离散网格位置：

$$
a \in \{0, 1, ..., G^2 - 1\}
$$

某个动作合法需要满足：

1. 当前器件 footprint 不出板。
2. footprint 不压到 keepout。
3. footprint 不和已放置器件重叠。
4. footprint 已包含真实 body / pad / copper / clearance / keepout 影响。

Maskable PPO 只允许策略在合法动作集合中采样。

### 3.3 legal_flag（合法标记）审计

为了防止旧随机数据集里混入“看似能训练、实际无效”的布局，数据集构建阶段加入合法性审计：

| 字段 | 含义 |
|---|---|
| legal_flag | 是否整体合法 |
| overlap_cells | 器件 footprint 重叠的网格数 |
| oob_count | out-of-board（出板）器件数 |
| invalid_mask_count | 压到 board mask 无效区 / keepout 的数量 |
| missing_component_count | 缺失器件数 |
| extra_component_count | 额外器件数 |
| duplicate_component_count | 重复器件数 |

默认训练 GNN 时应过滤非法布局；只有做数据审计或异常分析时才允许 `--allow-invalid`。

## 4. pin-aware HPWL 计算

HPWL（Half-Perimeter Wirelength，半周长线长）衡量网络连接的几何跨度。对一条 net（网络），如果它包含多个 pin（引脚 / 焊盘）坐标：

$$
\{(x_i, y_i)\}_{i=1}^{n}
$$

该网络的 HPWL 为：

$$
HPWL_{net}
=
(\max_i x_i - \min_i x_i)
+
(\max_i y_i - \min_i y_i)
$$

总 HPWL 为：

$$
HPWL_{total}
=
\sum_{net} HPWL_{net}
$$

当前主线使用 pin-aware HPWL（引脚级半周长线长），不是 component-center HPWL（器件中心半周长线长）：

1. 从统一设计数据库读取每个 pad 的 local offset（相对器件中心偏移）。
2. 根据当前器件位置得到器件中心坐标。
3. 用器件中心坐标加 pad offset 得到真实 pad 坐标。
4. 对每条 net 的真实 pad 坐标计算 HPWL。
5. 对所有 net 求和。

优点是：实际布线从焊盘出发，不是从器件中心出发，因此 pin-aware HPWL 更接近真实 PCB / FPC 布线代价。

## 5. route_score_v3 / v6 的物理含义

Routability（可布线性）不是直接跑完整自动布线器，而是用物理代理指标估计布局是否容易布通。核心关系是：

$$
overflow = \max(demand - capacity, 0)
$$

其中：

- demand（布线需求）：某区域预计要承载多少线。
- capacity（布线容量）：某区域大约能容纳多少线。
- overflow（溢出）：需求超过容量的部分。

### 5.1 congestion overflow（拥塞溢出）

congestion overflow 衡量布线需求是否超过局部容量。当前需求估计来自：

- net bounding box（网络外接框）。
- Steiner proxy（斯坦纳树近似）/ 轴向分段投影。
- net 的 pin 数、连接器件数、连接跨度。
- IC / connector（芯片 / 连接器）带来的权重。
- pad_count（焊盘数）、pad_density（焊盘密度）、pad pitch（焊盘间距）。

典型统计量：

$$
overflow\_sum,\quad overflow\_{p95},\quad overflow\_{p99},\quad overflow\_{max}
$$

### 5.2 capacity（布线容量）

capacity 由真实几何和规则共同决定，主要受以下因素影响：

- board mask：板外容量为 0。
- keepout：禁布区域容量降低或为 0。
- component obstruction：器件占用会阻挡局部布线。
- edge clearance：靠近板边容量降低。
- routing layer count：可用布线层数越多，容量越高。
- trace width / clearance：线宽线距决定单位面积可走多少线。

简化理解：

$$
capacity =
valid\_mask
\cdot boundary\_factor
\cdot keepout\_factor
\cdot obstruction\_factor
\cdot layer\_factor
\cdot pitch\_factor
$$

capacity_deficit（容量不足）用于衡量低容量区域占比和低分位容量是否过低。

### 5.3 escape penalty（逃线惩罚）

escape penalty 关注高风险器件周围能不能把线“逃出来”。重点器件包括：

- IC（芯片）。
- connector（连接器）。
- 高 pin count（高引脚数）器件。
- 小 pad pitch（小焊盘间距）器件。

局部逃线压力变大通常来自：

- 周围 demand 高。
- 周围 capacity 低。
- pad_count 多。
- pad pitch 小。
- connector / IC 的局部通道被挤占。

### 5.4 bad_tail_score（坏尾部风险）

bad_tail_score 不看平均水平，而看最坏局部风险。它用于回答：

> 这个布局是不是只有少数局部区域非常糟糕，从而可能让整板布不通？

当前近似形式是：

$$
bad\_tail =
\max
\left(
\tanh\frac{overflow_{p99}}{140},
\tanh\frac{overflow_{max}}{280},
0.75 \cdot escape\_score + 0.25 \cdot capacity\_deficit
\right)
$$

bad_tail 重要是因为 routability 的失败常常不是平均拥塞导致，而是 IC / connector 附近、板边狭窄通道、keepout 周围的少数坏区域导致。

### 5.5 route_score（可布线风险总分）

route_score 是多个物理风险项的加权组合，越低越好：

$$
route\_score =
0.45 \cdot congestion\_overflow\_{pct}
+ 0.15 \cdot capacity\_deficit\_{pct}
+ 0.25 \cdot escape\_penalty\_{pct}
+ 0.15 \cdot bad\_tail\_{pct}
$$

这里的 `pct` 表示用固定 reference percentile（参考分位）归一化后的相对风险。这样不同原始量纲可以统一到 0 到 1 附近比较。

### 5.6 common80 的作用

common80 是 checkpoint selection（检查点选择）时的共同评估口径，重点看 stochastic evaluation（随机策略评估）里较坏一侧的 tail 表现。它不是新的物理指标，而是为了稳定比较 checkpoint，避免只看单次 deterministic（确定性）布局或只看 final checkpoint。

## 6. PPO 强化学习结构

### 6.1 为什么使用 PPO

PPO（Proximal Policy Optimization，近端策略优化）适合当前问题：

1. 布局是 sequential decision process（序列决策过程）：前面器件位置会影响后面器件。
2. 动作空间大但离散：例如 200 x 200 有 40000 个候选位置。
3. 可以结合 action mask，避免采样非法动作。
4. PPO 是 on-policy（同策略）方法，训练时使用当前策略刚采样到的数据更新当前策略，稳定性较好。
5. 奖励可以同时包含 step reward（过程奖励）和 terminal reward（终局奖励）。

### 6.2 状态 state

当前 observation（观测）主要包括：

- density_map（占用图）：哪些区域已经被器件占用。
- canvas_mask（板形掩码）：哪些位置可放置。
- boundary_dist（边界距离图）：离板边多远。
- connect_heat（连接热力图）：当前器件与已放器件的连接邻居位置。
- component_features（当前器件特征）：宽、高、类型、进度。
- node_positions（所有器件当前位置）：给图编码器使用。

### 6.3 动作 action

动作是当前器件的左上角网格位置：

$$
a = r \cdot G + c
$$

其中 \(G\) 是网格分辨率，\(r,c\) 是行列位置。

### 6.4 奖励 reward

当前奖励由几部分组成。

过程 HPWL 奖励：

$$
r_{hpwl,step}
=
-\lambda_{hpwl}
\cdot
\frac{HPWL_t - HPWL_{t-1}}{S_{hpwl}}
$$

连接靠近奖励：

$$
r_{conn}
=
0.1 \cdot \max(0,\; 1 - \frac{d_{neighbor}}{40})
$$

终局 HPWL 奖励：

$$
r_{hpwl,final}
=
-\lambda_{hpwl}
\cdot
\frac{HPWL_{final}}{S_{final}}
$$

route 约束惩罚：

$$
v_{route}
=
\frac{\max(route\_score - \tau_{route}, 0)}
{1 - \tau_{route}}
$$

$$
v_{tail}
=
\frac{\max(bad\_tail - \tau_{tail}, 0)}
{1 - \tau_{tail}}
$$

constraint_gated（约束门控）模式下：

$$
r_{route}
=
-\lambda_{route}
\cdot
\text{clip}
\left(
v_{route}
+ \lambda_{tail} v_{tail}
+ \lambda_{overflow}(v_{p99}+v_{max}),
0,
c
\right)
$$

总奖励可以理解为：

$$
r =
r_{hpwl,step}
+ r_{conn}
+ r_{hpwl,final}
+ r_{route}
+ r_{risk}
+ r_{stress}
$$

其中 stress 当前不是本文主线；route reward 如果启用但 route probe 失败，会 fail-fast（快速失败），不能静默变成 0 奖励。

### 6.5 PPO 损失

PPO 的概率比：

$$
r_t(\theta)
=
\frac{\pi_\theta(a_t|s_t)}
{\pi_{\theta_{old}}(a_t|s_t)}
$$

裁剪目标：

$$
L^{CLIP}(\theta)
=
\mathbb{E}_t
\left[
\min
\left(
r_t(\theta)A_t,\;
\text{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t
\right)
\right]
$$

整体训练目标可写成：

$$
L =
L^{CLIP}
- c_1 L^{VALUE}
+ c_2 L^{ENTROPY}
- L^{AUX}
- L^{REG}
$$

含义：

- \(L^{CLIP}\)：策略更新目标。
- \(L^{VALUE}\)：value function（价值函数）误差。
- \(L^{ENTROPY}\)：熵奖励，鼓励探索。
- \(L^{AUX}\)：辅助监督损失，例如 HPWL / route_score / bad_tail 预测。
- \(L^{REG}\)：正则项，例如 encoder anchor（编码器锚定）防止微调漂移。

## 7. 从器件级 GNN 到异构物理图 HeteroGNN

### 7.1 旧器件级 GNN

早期 GNN 只把 component（器件）作为节点，用 netlist（网络表）连接器件。节点特征主要是：

- 位置。
- 宽高。
- 器件类型。
- 简单连接度。

问题是：它看不到 pad（焊盘）、net（网络）、region（局部区域）、keepout（禁布区）和 routing capacity（布线容量）之间的细粒度关系，因此对局部逃线和坏尾部风险表达不足。

### 7.2 当前异构物理图

当前主线升级为 HeteroGNN（异构图神经网络），节点类型包括：

- component（器件）。
- pad（焊盘）。
- net（网络）。
- region（板面局部区域）。
- keepout（禁布区）。

边类型包括：

- component has_pad pad：器件拥有焊盘。
- pad belongs_to net：焊盘属于网络。
- pad located_in region：焊盘落在哪个局部区域。
- component occupies region：器件 footprint 占用哪些区域。
- net projects_to region：网络 bbox / proxy 投影到哪些区域。
- keepout blocks region：禁布区阻挡哪些区域。
- region adjacent region：局部区域邻接关系。

这样 encoder（编码器）显式看见：

> 真实连接如何从器件传到焊盘、网络，再投影到板面区域，并与局部容量、禁布、占用发生冲突。

## 8. physical_hetero_v2 编码器

physical_hetero_v2 是当前主线 encoder。它在基础 HeteroGNN 输出上加入三类结构化池化：

### 8.1 layout embedding（全局布局嵌入）

对 component / pad / net / region / keepout 各类节点做 mean pooling（均值池化）和 max pooling（最大池化），得到全局布局表达。

用途：描述整体布局质量、整体连线关系和全局风险背景。

### 8.2 component embedding（已放器件嵌入）

对已放置 component 节点加权池化。未放置器件不会错误主导当前状态。

用途：让 PPO 知道当前布局已经形成了什么器件分布。

### 8.3 region risk embedding（区域风险嵌入）

对 region 节点按风险加权池化，权重近似包含：

$$
w_{region}
=
overflow
+ overflow_{max}
+ 0.25(demand-capacity)_+
+ 0.10density
+ 0.10keepout
$$

用途：让 PPO 更直接看到哪里是高拥塞、高容量缺口、高禁布影响区域。

### 8.4 如何接入 PPO

PPO 的 feature extractor（特征提取器）由三支组成：

1. CNN branch（卷积分支）：处理 density_map、canvas_mask、boundary_dist、connect_heat。
2. GNN branch（图神经网络分支）：处理 physical hetero graph 或其在线构图特征。
3. component branch（当前器件分支）：处理当前要放置器件的基础特征。

三支拼接后进入 MLP（多层感知机），输出一个 shared feature（共享特征）。PPO 的 policy head（策略头）和 value head（价值头）都使用同一个 feature extractor 输出。

也就是说：

$$
obs
\rightarrow
CNN + HeteroGNN + component\ features
\rightarrow
shared\ feature
\rightarrow
\begin{cases}
policy(a|s) \\
value(s)
\end{cases}
$$

当前 D 组使用 frozen encoder（冻结编码器）效果最好；finetune encoder（微调编码器）正在继续对比。

## 9. GNN 训练数据和先验学习

### 9.1 AlphaChip-style 先验

AlphaChip-style（类似 AlphaChip 的先验学习）思路是：

1. 先用大量布局样本训练 GNN 学会“布局整体质量先验”。
2. 再把 encoder 接入 PPO，减少 RL 从零探索的难度。

我们现在沿着这个方向做，但目标比纯 HPWL 更复杂：既要看 HPWL，也要看 route_score 和 bad_tail。

### 9.2 数据来源

GNN 数据不应只来自完全随机布局。当前应混合：

- 合法随机布局。
- 从好布局出发的局部扰动布局。
- PPO 中间布局。
- 好坏对比样本。
- 专门构造的 bad_tail contrast（坏尾部对比）样本。

这些样本必须使用真实 footprint 和合法性审计，避免旧数据里器件尺寸不真实、重叠、出板等问题污染训练。

### 9.3 监督目标

多任务 GNN 可以学习：

- HPWL。
- route_score。
- bad_tail_score。
- constraint_violation（约束违反程度）。
- quality_cost（综合质量代价）。

但需要注意：HPWL 可以由 PPO 环境精确计算，GNN 不一定要把大量容量都花在预测 HPWL 上。当前更有价值的是让 GNN 学到局部布线风险和坏尾部排序能力。

### 9.4 bad_tail ranking / pairwise 数据

bad_tail 的关键不只是回归数值，而是 ranking（排序能力）：

> 给两个布局 A 和 B，模型能否判断哪个布局的坏尾部风险更高？

pairwise / ranking（成对排序）训练的作用是帮助 PPO 识别“看起来平均还行、但局部尾部很差”的布局，尤其用于 frozen risk prior（冻结风险先验）或 auxiliary bad-tail head（辅助坏尾部头）。

## 10. transition-aware / latent dynamics 分支

我们也尝试了 transition-aware encoder（状态转移感知编码器）和 latent dynamics（潜变量动力学）分支。

其思路是构造：

$$
(state_t,\ action_t,\ state_{t+1})
$$

并训练模型预测：

$$
\Delta HPWL,\quad
\Delta route\_score,\quad
\Delta bad\_tail,\quad
next\ region\ demand
$$

进一步的 model-based（基于模型）版本还包含：

- encoder（编码器）：把当前状态压缩成 latent embedding（潜变量嵌入）。
- dynamics（动力学模型）：根据当前 latent 和 action 预测下一步 latent。
- decoder（解码器）：从 latent 预测 region demand（区域布线需求）等局部风险摘要。

当前判断：

- 这是可研究方向，适合做单独分支。
- 但 FlexChip 布局是离散放置问题，且环境本身可以直接计算下一状态和 HPWL / route proxy。
- 目前 transition-aware C 组效果不如 physical_hetero_v2 D 组，所以不作为当前主线。

## 11. 当前实验结构与结论

最近核心对比组：

| 组别 | 设置 | 目的 |
|---|---|---|
| A | no-GNN | 不用 GNN 的 PPO 基线 |
| B | frozen physical_hetero | 使用冻结的旧异构图先验 |
| C | transition-aware | 使用状态转移感知 / latent dynamics 分支 |
| D | physical_hetero_v2_norm | 使用结构化池化和归一化后的异构物理图先验 |

已知评估结果：

| 组别 | HPWL mean | route_score mean | bad_tail mean | bad_tail max |
|---|---:|---:|---:|---:|
| A no-GNN | 1354.8 | 0.2607 | 0.3416 | 0.3861 |
| B frozen physical_hetero | 1639.4 | 0.3028 | 0.3420 | 0.3837 |
| C transition-aware | 1784.3 | 0.4030 | 0.3424 | 0.4463 |
| D physical_hetero_v2_norm | 1553.7 | 0.3365 | 0.3373 | 0.3580 |

当前结论：

1. A 的 HPWL 最低，说明纯 PPO 在 HPWL 优化上仍然很强。
2. D 的 bad_tail max 最低，说明 physical_hetero_v2 对压坏尾部风险最有效。
3. B 相比 A 没有明显优势，说明旧 physical_hetero 先验不足。
4. C 的 route_score 和 bad_tail max 都较差，transition-aware 暂不作为主线。
5. 后续不能只取 final checkpoint，应该用 deterministic + stochastic evaluation（确定性 + 随机评估）和 Pareto / common80 选择 checkpoint。

正在做的对比：

- 从 D final 继续训练 1M，frozen encoder（冻结编码器），低学习率，观察 HPWL 是否继续下降且 bad_tail max 不变坏。
- 加一组 finetune encoder（微调编码器）对比，使用小 GNN 学习率、encoder anchor（编码器锚定）和 auxiliary supervised loss（辅助监督损失），防止先验漂移。

## 12. 当前主线、非主线和后续建议

### 12.1 当前主线

当前主线应聚焦：

1. 使用真实 EDA 数据和真实 footprint。
2. 用 component-pad-net-region-keepout HeteroGNN 学布局物理先验。
3. 用 physical_hetero_v2 接入 PPO feature extractor。
4. 采用约束式奖励：HPWL 主优化，route_score / bad_tail 作为合格约束。
5. 用 deterministic + stochastic evaluation 和 checkpoint selection 选择模型，而不是盲选 final。

### 12.2 当前非主线

以下方向可以保留，但不建议占用主线资源：

- transition-aware / latent dynamics / TTDM-style model-based 分支。
- 纯追求 route_score 越低越好的 reward 权重调参。
- 使用旧的器件级 GNN 作为主要 encoder。
- 使用未审计合法性的旧随机布局数据训练 GNN。

### 12.3 后续建议

建议优先级：

1. 完成 D continuation frozen vs finetune 对比，确认是否能在不破坏 bad_tail 的前提下降 HPWL。
2. 继续增强合法 bad_tail 对比数据，重点提升 high-risk top10 retrieval（高风险前十召回）和 pairwise ranking（成对排序）。
3. 验证 route_score 代理指标与真实布线器 / 专家判断的一致性，不能只看内部 proxy。
4. 保持 HPWL 精确计算在 PPO 环境里，GNN 主要承担局部布线风险先验。
5. 对 200 x 200 分辨率做稳定性和速度优化，避免低分辨率掩盖局部逃线风险。

## 13. 关键术语速查

| 术语 | 中文解释 |
|---|---|
| HPWL | Half-Perimeter Wirelength，半周长线长 |
| pin-aware HPWL | 引脚级半周长线长 |
| routability | 可布线性 |
| route_score | 可布线风险总分，越低越好 |
| bad_tail_score | 坏尾部风险分数，关注最坏局部区域 |
| common80 | 用于 checkpoint selection 的随机评估尾部口径 |
| PPO | Proximal Policy Optimization，近端策略优化 |
| on-policy | 同策略采样，用当前策略采样的数据更新当前策略 |
| action mask | 动作掩码，只允许合法动作 |
| encoder | 编码器，把图 / 状态压缩成向量表示 |
| decoder | 解码器，从向量表示还原或预测目标 |
| HeteroGNN | 异构图神经网络 |
| frozen encoder | 冻结编码器，只用其特征，不更新其参数 |
| finetune encoder | 微调编码器，在 PPO 中继续小学习率更新 |
| auxiliary loss | 辅助监督损失 |
| encoder anchor | 编码器锚定正则，限制微调后偏离预训练权重 |
| latent dynamics | 潜变量动力学，用 latent 表示预测下一状态 |
| model-based RL | 基于模型的强化学习，显式学习状态转移模型 |

## 14. 2026-05-28 之后的总体修正

在最新阶段中，我们没有推翻前面的 `physical_hetero_v2` / PPO 结构，而是重新定义它在整个研究流程中的角色。

旧理解更接近：

```text
PPO 直接作为最终布局优化器
```

现在修正为：

```text
PPO teacher
-> student / behavior prior distillation
-> pre-Abaqus candidate pool
-> offline Abaqus-labelled stress dataset
-> stress surrogate / reliability critic
-> conservative offline stress improvement
-> Abaqus validation
```

也就是说，当前 PPO 的主要价值是生成 legal（合法）、routable（可布线）、低 bad-tail（低坏尾部风险）的高质量布局分布。它是后续 stress-aware optimization（应力感知优化）的 proposal policy（候选生成策略）和 teacher policy（教师策略），而不是把 Abaqus 直接放进 on-policy PPO 采样循环。

这个修正来自两个事实：

1. Abaqus 仿真太慢，不适合作为 PPO rollout（在线采样）里的即时环境反馈。
2. 应力目标可能与 HPWL 冲突，不能简单把 stress score（应力分数）加进一个无约束标量奖励里。

因此当前目标层级调整为：

1. legal placement（合法布局）必须成立。
2. route_score / bad_tail 必须处于合格约束内。
3. HPWL 作为可配置边界或 Pareto axis（帕累托轴），不再是唯一最终目标。
4. 在合法、可布线、HPWL 可接受的区域内，再优化 stress / reliability（应力 / 可靠性）。

## 15. D -> E 累计 PPO 结果与 teacher 决策

当前冻结的 teacher checkpoint（教师检查点）是：

```text
E_frozen_continue 3M
```

它来自：

```text
D physical_hetero_v2_norm 0-2.015M
-> E frozen continue 2.031M-3.031M
```

本地证据目录：

```text
remote_backups/plots/v6_D_to_E_cumulative_3M_20260526
```

D -> E 累计训练曲线的核心读法：

| 阶段 | 步数范围 | mean HPWL first -> last | mean route_score first -> last | mean bad_tail first -> last | route violation last |
|---|---:|---:|---:|---:|---:|
| D base | 0.016M -> 2.015M | 2940.0 -> 1790.0 | 0.598 -> 0.378 | 0.333 -> 0.337 | 0.0142 |
| E frozen continue | 2.031M -> 3.031M | 1500.0 -> 1270.0 | 0.323 -> 0.310 | 0.336 -> 0.336 | 0.0 |

E 阶段说明：

- frozen encoder（冻结编码器）继续训练比 finetune encoder（微调编码器）更稳。
- mean HPWL 继续下降。
- mean route_score 保持低位。
- mean bad_tail 基本不变，说明 bad-tail 在约束内稳定，而不是被继续强行最小化。

需要注意：

- 上表是 training-curve metrics（训练曲线指标），不是最终唯一选择依据。
- 最终模型选择仍应使用 deterministic + stochastic evaluation（确定性 + 随机评估）以及 Pareto / common80 口径。

## 16. 从 PPO teacher 到 student behavior prior

参考 RGB-Stacking 论文后，我们把 FlexChip 的后续研究拆成两个阶段：

1. 用 PPO teacher 产生高质量布局轨迹。
2. 训练 student（学生策略）作为 behavior prior（行为先验），再在离线应力优化阶段约束策略不要偏离高质量布局分布。

论文中的核心思想是：

```text
RL expert
-> policy distillation / interactive imitation learning
-> offline policy improvement
```

映射到 FlexChip：

```text
physical_hetero_v2 PPO teacher
-> teacher rollout export
-> student behavior cloning / distillation
-> conservative offline stress improvement
```

### 16.1 Teacher rollout export

新增 teacher rollout exporter（教师轨迹导出器）用于导出逐步监督数据。

主要输出：

```text
manifest.json
episodes.jsonl
layouts.jsonl
shard_manifest.json
shards/*.npz
summary.json
```

每步保存的核心字段：

```text
episode_index
step_index
action
valid_action_count
selected_prob
selected_logprob
entropy
value
reward
done
topk_offsets
topk_actions
topk_probs
topk_logits
```

设计选择：

- 默认不保存完整 200 x 200 observation（观测），避免数据集过大。
- 默认 `obs_mode = none`，保存 seed（随机种子）和 action sequence（动作序列），后续通过 replay（重放）恢复环境状态。
- 保存 top-k teacher distribution（教师 top-k 动作分布），用于学生策略学习 teacher 的概率结构，而不是只学单个动作。

### 16.2 Teacher stoch64 数据集

已完成 teacher stochastic 64 episode 导出：

```text
remote_backups/distill_datasets/e_frozen_3m_teacher_stoch64_20260527
```

验证结果：

| 指标 | 数值 |
|---|---:|
| completed_episodes | 64 |
| failed_episodes | 0 |
| steps | 7168 |
| shards | 4 |
| topk_entries | 918229 |
| unique_layout_hashes | 64 |
| route_feasible | 63 / 64 |
| HPWL mean | 1251.9227 |
| route_score mean | 0.30734 |
| bad_tail mean | 0.33549 |
| route_constraint_violation mean | 0.0 |

其中有一个 route-tail outlier（尾部异常样本）：

```text
episode_index = 41
seed = 31041
route_bad_tail_score = 0.37583
route_feasible = false
```

结论：

- 这批 teacher 数据足够用于第一版 student distillation。
- 做 stress candidate（应力候选）筛选时必须保留 hard route-feasibility filter（硬可布线过滤），不能直接使用全部布局。

### 16.3 Student BC3 训练

第一版 student distillation（学生蒸馏）使用 teacher 初始化，然后做短程行为克隆：

```text
init_mode = teacher
epochs = 3
batch_size = 16
lr = 1e-5
dataset = e_frozen_3m_teacher_stoch64_20260527
```

最终验证指标：

| 指标 | 数值 |
|---|---:|
| val_loss | 3.1958 |
| val_nll | 2.6385 |
| val_topk_ce | 2.2292 |
| val_invalid_mass | 0.0 |
| val_top1_acc | 0.4794 |
| val_top5_acc | 0.6841 |
| val_top128_acc | 0.9004 |

解释：

- top-1 accuracy（第一动作命中率）不需要接近 1，因为 teacher 轨迹是 stochastic sample（随机采样动作），不是 argmax（最大概率动作）。
- top-128 accuracy 和 invalid_mass 更重要。`val_top128_acc = 0.9004` 说明 student 学到了 teacher 的主要高概率动作集合；`invalid_mass = 0.0` 说明 student 没有把概率质量分配到非法动作上。

### 16.4 Student rollout 与 teacher 对比

student stochastic 64 rollout：

```text
remote_backups/distill_datasets/e_frozen_3m_student_bc3_stoch64_20260528_0142
```

student rollout 摘要：

| 指标 | 数值 |
|---|---:|
| completed_episodes | 64 |
| failed_episodes | 0 |
| steps | 7168 |
| route_feasible | 62 / 64 |
| HPWL mean | 1252.8348 |
| route_score mean | 0.30911 |
| bad_tail mean | 0.33693 |

teacher vs student paired comparison（按 seed 配对）：

| 指标 | student - teacher |
|---|---:|
| paired_count | 64 |
| mean HPWL delta | +0.9122 |
| mean route_score delta | +0.00177 |
| mean bad_tail delta | +0.00143 |
| student_better_hpwl_pairs | 30 |
| student_better_route_score_pairs | 30 |
| student_better_bad_tail_pairs | 28 |
| teacher_feasible_student_infeasible | 1 |
| teacher_infeasible_student_feasible | 0 |

结论：

- 3 epoch student 已经足够接近 teacher，可作为第一版 behavior prior。
- 它还不是 stress optimizer（应力优化器）。
- student 比 teacher 多一个 route-infeasible paired case，因此后续候选筛选必须继续使用 route_feasible / bad_tail 硬过滤。

## 17. 预 Abaqus 候选池与约束过滤

在 teacher stoch64 和 student stoch64 的 128 个布局基础上，已经生成 pre-Abaqus candidate pool（Abaqus 前候选池）。

本地备份：

```text
remote_backups/preabaqus_candidate_pools/e_frozen_teacher_student_bc3_stoch64_20260528
```

输入：

```text
teacher dataset = e_frozen_3m_teacher_stoch64_20260527
student dataset = e_frozen_3m_student_bc3_stoch64_20260528_0142
```

过滤条件：

```text
complete episode
Abaqus layout_precheck ok
route_feasible = true
route_constraint_violation <= 0
route_score and route_bad_tail present
```

候选统计：

| 类别 | 数量 | 含义 |
|---|---:|---|
| raw_layout_count | 128 | teacher + student 原始布局数 |
| eligible_count | 125 | 通过基本合法 / 可布线 / precheck 的布局 |
| tight | 27 | HPWL 更严格的低线长候选 |
| balanced | 54 | HPWL 与布线风险折中候选 |
| relaxed | 27 | 允许更高 HPWL 探索应力可能性的候选 |
| quarantine | 20 | 不作为首批主候选，但保留用于分析 |
| candidate_all_unique | 108 | tight + balanced + relaxed 去重后的候选总数 |

关键阈值：

| 阈值 | 数值 |
|---|---:|
| tight_hpwl | 1217.8692 |
| balanced_hpwl | 1280.0960 |
| relaxed_hpwl | 1357.6954 |
| hpwl_hard_cap | 1360.0 |
| primary_route_score | 0.35046 |
| relaxed_route_score | 0.35718 |
| primary_bad_tail | 0.34623 |
| relaxed_bad_tail | 0.35001 |

候选文件：

```text
candidate_tight.jsonl
candidate_balanced.jsonl
candidate_relaxed.jsonl
candidate_quarantine.jsonl
candidate_all_unique.jsonl
candidate_manifest.json
filter_summary.json
```

当前状态必须明确：

```text
status = pre_abaqus_only
stress_labels_present = false
abaqus_not_run = true
```

也就是说，这一步只完成了应力仿真前的数据准备，没有产生 stress label（应力标签）、stress surrogate（应力代理模型）或 offline stress RL（离线应力强化学习）结果。

## 18. 与 RGB-Stacking 论文的对应关系

参考论文：

```text
Beyond Pick-and-Place: Tackling Robotic Stacking of Diverse Shapes
```

我们借鉴的是方法结构，而不是机器人视觉任务本身。

| RGB-Stacking | FlexChip |
|---|---|
| simulation RL expert | `physical_hetero_v2` PPO teacher |
| visual student policy | student behavior prior |
| DAgger-style imitation | replay-aware distillation / future interactive distillation |
| real robot data | Abaqus-labelled layout data |
| offline improvement | conservative offline stress improvement |
| real robot validation | Abaqus final validation |

关键共同点：

1. 先用便宜环境训练强 teacher。
2. 再把 teacher 行为蒸馏成稳定 student / behavior prior。
3. 最后用昂贵真实反馈做保守改进。

关键差异：

1. FlexChip 没有视觉 sim-to-real gap（仿真到现实视觉差距），但有 EDA geometry（版图几何）、routing proxy（布线代理指标）和 Abaqus modeling uncertainty（仿真建模不确定性）。
2. FlexChip 不是单一成功率任务，而是 legal、HPWL、route_score、bad_tail、stress / reliability 多目标约束问题。
3. Abaqus label 比真实机器人 rollout 更贵，因此候选筛选、分布约束和不确定性管理更重要。

因此当前不采用“直接用 Abaqus reward 继续 PPO”的做法，而采用：

```text
PPO / student 分布内候选
-> Abaqus 标签
-> stress surrogate / reliability critic
-> KL / BC anchored offline improvement
```

## 19. 当前算法边界和下一步

### 19.1 当前已经完成

已经完成的内容：

1. `physical_hetero_v2` 异构图 encoder 接入 PPO。
2. D -> E 累计 3M PPO teacher 决策。
3. teacher stoch64 轨迹导出。
4. student BC3 行为先验训练。
5. teacher / student paired rollout comparison。
6. pre-Abaqus candidate pool 构建。

### 19.2 当前还没有完成

不能声称已经完成的内容：

1. 还没有 Abaqus stress labels。
2. 还没有 stress surrogate / reliability critic。
3. 还没有 offline stress RL。
4. 还没有 Abaqus validated stress-aware final layout。

### 19.3 下一步建议

下一步应当进入 Abaqus 标签前的决策：

1. 审核 `candidate_all_unique.jsonl`。
2. 决定首批 Abaqus 标签是全部 108 个候选，还是从 tight / balanced / relaxed 中抽取更小的 stratified subset（分层子集）。
3. 用 mesh20 作为主网格，mesh15 作为少量 sanity reference（参考检查）。
4. 得到 Abaqus label 后，再训练 stress surrogate / reliability critic。
5. stress surrogate 评估必须报告 Spearman、pairwise agreement、MAE / RMSE、high-risk top-k overlap 和 layout-grouped split。

最终应力优化阶段必须保持 conservative（保守）：

```text
policy improvement
+ BC / KL anchor to teacher-student behavior prior
+ legal / route / bad-tail / HPWL filters
+ Abaqus validation for selected final candidates
```

这样做的目的不是让 surrogate 自由外推，而是在 teacher / student 已覆盖的高质量布局分布附近，寻找应力更优的候选。
