# FlexChip Phase 4 应力场实施方案

最后更新：2026-04-08

## 1. 目标

本阶段只聚焦机械应力，不考虑热场。

目标不是直接训练一个 `layout -> 好/坏` 分类器，而是建立一个面向柔性微系统的条件物理代理模型：

`layout + load_condition -> stress_response`

在此基础上再定义鲁棒性评价函数，并逐步接入现有 RL 管线。

---

## 2. 为什么这样做

对 FlexChip 而言，“好设计”不是绝对的，而是相对于载荷工况族定义的。

同一版图可能在某个弯曲半径下表现很好，但在更小半径、双轴弯曲或不同边界约束下迅速恶化。因此，Phase 4 的核心不是让模型记住某种固定工况下的最优布局，而是学习：

1. 布局几何与刚度分布如何影响应力响应
2. 不同载荷与边界条件如何改变响应
3. 哪些布局在工况分布下更稳健

---

## 3. 本阶段范围

### 3.1 In Scope

- 板级应力代理模型
- Abaqus 参数化批量仿真
- 以弯曲为主的载荷参数空间
- 鲁棒性评价函数
- 离线评估与后续 RL 接入接口

### 3.2 Out of Scope

- 热场与热-力耦合
- 任意接触/冲击/跌落等全载荷统一建模
- 直接端到端多物理场 RL
- 真实实验闭环自动化

---

## 4. 总体路线

建议采用五步路线：

1. 定义载荷空间与标签体系
2. 建立 Abaqus 批量仿真数据流水线
3. 训练板级 stress surrogate
4. 定义 robust evaluator
5. 分阶段接入 RL

这条路线要先离线验证，再在线优化，避免把不稳定 surrogate 直接塞进 reward。

---

## 5. 载荷空间设计

### 5.1 核心原则

- 把载荷工况表示为参数向量，而不是离散 case 编号
- 用曲率 `k = 1 / R`，不要直接用半径 `R`
- 先做小而真实的工况族，再逐步扩展

### 5.2 FlexChip v1 载荷描述符

建议 Phase 4 第一版仅使用以下输入：

- `k_x`：x 向弯曲曲率
- `k_y`：y 向弯曲曲率
- `bc_type`：边界约束类型
- `t_sub_scale`：基板厚度扰动
- `E_sub_scale`：基板弹性模量扰动
- `E_pkg_scale`：器件等效刚度扰动

### 5.3 工况族分层

建议三层采样：

- 典型工况：覆盖产品常见弯曲条件
- 极限工况：更小半径、更不利约束
- 扰动工况：材料、厚度、边界微扰

Phase 4 第一阶段只做“弯曲族”，不急着引入扭转、局部压头和复杂接触。这样更容易做出可信结果。

---

## 6. 布局与响应表示

### 6.1 Layout 表示

对于应力 surrogate，不建议直接复用电连接图作为主表示，因为机械场主要由几何分布、尺寸、高度、刚度差异和相对位置驱动，而不是 netlist 驱动。

建议采用混合表示：

- 栅格分支：板框 mask、器件占据图、器件高度图、器件刚度图
- 几何分支：每个器件的 `(x, y, w, h, h_pkg, type, stiffness_proxy)`
- 图分支可选：若需要图结构，优先构造“空间邻近图”而不是“电连接图”

### 6.2 Response 标签

Phase 4 不建议只保留 `max/avg Mises`。

建议至少输出：

- `sigma_vm_max`
- `sigma_vm_p95`
- `high_stress_area_ratio`
- `sigma_interface_max` 或关键层间应力
- `hotspot_xy`

原因是 `avg Mises` 容易稀释热点，`max Mises` 又容易被局部奇异点污染。`p95 + area ratio` 通常更稳。

---

## 7. Abaqus 数据流水线

### 7.1 样本结构

不要做“每个布局只仿真一个工况”。

建议构造：

`N_layout × N_load`

第一版建议规模：

- `300-800` 个布局
- 每个布局 `12-20` 个载荷
- 总仿真数 `3600-16000`

### 7.2 布局来源

布局数据建议三路混合：

- 随机合法布局
- 当前 RL 模型生成的较优布局
- 对较优布局做局部扰动得到的 near-Pareto 布局

这样数据既覆盖广，也覆盖未来优化真正会访问的“高价值区域”。

### 7.3 数据表结构

建议拆成三个主表：

- `layouts.jsonl`
- `load_cases.csv`
- `responses.csv`

建议关键字段：

- `layout_id`
- `component_table`
- `load_id`
- `k_x, k_y, bc_type, t_sub_scale, E_sub_scale, E_pkg_scale`
- `sigma_vm_max, sigma_vm_p95, high_stress_area_ratio, hotspot_xy`
- `solver_status, mesh_quality, runtime_s, script_version`

### 7.4 Abaqus 脚本化模块

建议后续实现为下列脚本：

- `export_layouts_for_abaqus.py`
- `generate_load_cases.py`
- `run_abaqus_batch.py`
- `postprocess_stress_results.py`
- `build_stress_dataset.py`

---

## 8. Surrogate 模型方案

### 8.1 模型目标

训练条件代理模型：

`f_theta(layout_encoding, load_encoding) -> stress_metrics`

### 8.2 第一版模型建议

建议先用稳健、容易训练的结构：

- CNN 或 U-Net 风格栅格编码器
- MLP 编码 load descriptor
- Fusion MLP 输出多任务回归

如果第一版效果不够，再尝试：

- 几何 token Transformer
- 栅格 + token 混合模型
- 图模型，但图边应基于空间邻近

### 8.3 训练目标

建议采用多任务回归，并对极端响应加权：

- 主损失：`L1` 或 `Huber`
- 极值样本加权
- 额外训练一个不确定性头，或使用 ensemble

### 8.4 为什么现有旧 surrogate 不能直接复用

当前项目里的 [mechanical_stress.py](C:/Users/钱成城/Desktop/1/circuit_training-main%202/circuit_training-main/circuit_training/environment/mechanical_stress.py) 只建模了二维器件对之间的简化关系：

- 输入为 `[L1, W1, L2, W2, Spacing]`
- 输出为 pair-level max stress

它可以作为代码结构参考，但不能直接承担 FlexChip 当前板级、多器件、条件载荷的 Phase 4 主模型。

---

## 9. 鲁棒性评价函数

### 9.1 单工况风险

定义归一化风险：

`r(x, l) = w1 * sigma_vm_max / sigma_ref + w2 * sigma_vm_p95 / sigma_ref + w3 * area_ratio`

### 9.2 工况分布下评价

对设计 `x` 不只看单点，而看载荷分布 `p(l)` 下的风险：

- 平均风险：`E[r(x,l)]`
- 尾部风险：`CVaR95(r)`
- 极限工况风险：`max_{l in L_critical} r(x,l)`

### 9.3 最终鲁棒评分

建议定义：

`J(x) = alpha * E[r] + beta * CVaR95 + gamma * max_critical`

“好设计”应同时满足：

- 平均表现不差
- 尾部风险可控
- 极端工况不过线

---

## 10. 与现有 RL 管线的接入顺序

现有核心环境在 [fpc_env.py](C:/Users/钱成城/Desktop/1/fpc_preprocess/fpc_preprocess/fpc_env.py)，训练入口在 [train_fpc_rl.py](C:/Users/钱成城/Desktop/1/fpc_preprocess/fpc_preprocess/train_fpc_rl.py)。

建议按三步接入：

### Step A：离线重排

先不改 RL。对现有 1M/2M 模型生成的布局集合，用 surrogate 做 stress re-ranking，检查：

- HPWL 最优布局是否机械上脆弱
- 机械稳健布局与 HPWL 之间的 Pareto 关系

### Step B：终局奖励接入

仅在 episode 结束后引入 stress reward：

`reward_final = -lambda_hpwl * hpwl_norm - lambda_stress * J(x)`

这是最稳妥的第一版。

### Step C：多目标微调

从现有 2M HPWL 模型 warm start，进行 stress-aware 微调，观察：

- 是否能形成更优 Pareto 前沿
- 是否牺牲少量 HPWL 换来显著鲁棒性收益

不建议在 surrogate 尚未充分验证前加入逐步密集 stress reward。

---

## 11. 验证方案

模型可信度不能只靠随机切分测试集。

至少要做四类验证：

- 载荷插值测试
- 载荷外推测试
- 未见工况组合测试
- 未见布局家族测试

建议额外做三类消融：

- 是否输入 `load_condition`
- 是否加入材料/厚度扰动
- 只预测 `max stress` vs 预测 richer response

最终报告不只给 MAE，还应给：

- rank correlation
- top-k layout 筛选命中率
- constraint violation recall
- uncertainty calibration

---

## 12. 交付物建议

### 12.1 文档

- `PHASE4_STRESS_IMPLEMENTATION_PLAN.md`
- `ABAQUS_BATCH_PIPELINE_SPEC.md`
- `STRESS_SURROGATE_SCHEMA_AND_INTERFACE_SPEC.md`

### 12.2 数据与代码

- 布局导出脚本
- 载荷生成脚本
- Abaqus 批处理脚本
- 后处理脚本
- stress surrogate 训练与评估脚本
- RL 侧 stress evaluator 接口

### 12.3 里程碑结果

- 小规模 pilot 数据集
- surrogate 首版验证报告
- stress-aware re-ranking 结果
- stress-aware RL 微调结果

---

## 13. 顶尖跨学科团队会如何挑战这份方案

### 13.1 力学专家会问

- Von-Mises 是否真的是最相关失效指标？
- 柔性系统更关键的是应变、层间剪切还是界面剥离？
- 边界条件是否代表真实使用场景？
- 网格收敛、材料非线性和层间建模是否足够可靠？

这会推动我们把标签从“只看 max stress”升级为“应力 + 应变 + 界面风险”的更合理组合。

### 13.2 封装/硬件专家会问

- 器件高度、刚度、封装类型是否已进入表示？
- 连接器、天线、刚性大 IC 是否被正确建模为力学热点？
- 哪些布局在制造和装配上根本不可行？

这会推动我们把布局表示从单纯占据图升级为“几何 + 高度 + 刚度”的结构化表示。

### 13.3 仿真专家会问

- 是否存在低保真和高保真两级模型？
- 如何做网格质量控制、异常工况重跑和结果追踪？
- 如何把 Abaqus 预算花在最有信息量的样本上？

这会推动我们引入主动学习、多保真和严格的数据血缘管理。

### 13.4 机器学习专家会问

- surrogate 是否显式输入了 `load_condition`？
- 模型是否有不确定性估计？
- 数据切分是否避免了布局泄漏和工况泄漏？
- 是否过度依赖电连接图这种错误归纳偏置？

这会推动我们优先做 conditional surrogate、ensemble 和 family-based split。

### 13.5 强化学习专家会问

- surrogate 误差是否会污染 reward？
- 是否应先做离线重排，再做在线训练？
- 局部应力 shaping 是否真的对 sequential placement 有意义？

这会推动我们采用“离线重排 -> 终局奖励 -> 再考虑密集奖励”的渐进路线。

### 13.6 统计/可靠性专家会问

- `p(l)` 从哪里来？
- 为什么是这些典型工况和极限工况？
- 为什么用期望值、CVaR 和 worst-case 这组三指标？

这会推动我们把工程场景、可靠性标准和风险函数明确写进方法学，而不是事后解释。

---

## 14. 这份方案最值得立刻加强的地方

如果按“最强团队”的标准继续提升，最优先补强的不是模型，而是以下五点：

1. 明确产品使用场景对应的载荷分布 `p(l)`
2. 明确真正与失效相关的 stress/strain 标签体系
3. 明确布局表示中的高度、刚度和层结构特征
4. 建立严格的 DOE + active learning 数据策略
5. 在 RL 接入前先证明 surrogate 的排序价值和不确定性可控

---

## 15. 建议的最小可行实验

建议先做一个 4 周量级的最小闭环：

1. 选 `100-200` 个布局
2. 定义 `8-12` 个弯曲载荷工况
3. 跑出首版 Abaqus 数据集
4. 训练 stress surrogate v1
5. 在现有 RL 布局集上做机械 re-ranking
6. 对 10-20 个候选布局回跑 Abaqus 做交叉核验

如果这一步证明 surrogate 可以正确筛掉机械脆弱布局，再推进 stress-aware RL 是最稳的。

---

## 16. 一句话结论

FlexChip 的 Phase 4 不应被定义为“把 Abaqus 接到 RL 里”，而应被定义为：

建立一个面向不确定弯曲工况分布的、可验证的、板级应力代理评估体系，并在此基础上逐步实现 stress-aware layout optimization。
