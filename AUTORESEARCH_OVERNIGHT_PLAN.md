# FlexChip 今晚可执行的 Autoresearch 计划

最后更新：2026-04-09

## 目标

今晚这条无人值守链路的目标不是继续扩散工作面，而是把已经完成的 A/B 小 pilot 推进到一个“明早可判断方向”的状态：

1. 聚合 A 组 baseline 结果
2. 跑完 B 组 refined mesh 仿真
3. 聚合 B 组结果
4. 构建 A/B surrogate 数据集
5. 用同一联合训练配置分别训练 A/B 的第一版模型
6. 导出 bundle 并对同一批 layout 生成 ranking
7. 自动生成一份 A/B 对比摘要，明早直接看结论

## 今晚推荐只跑哪一版

建议先跑 `seed=42` 的一轮完整链路，不要今晚一上来就双 seed 全开。

原因：

- 今晚最值钱的是先判断 A/B 仿真设置谁更有前景
- 单 seed 已经足够看出 response span、truth score span、pred score span 的量级差异
- 如果今晚一切顺利，明早再决定是否补 `seed=123` 做稳定性对照

## 推荐执行顺序

### 第一阶段：先把仿真链收尾

- 聚合 A 组 `runs_A_baseline -> aggregated_A`
- 跑 B 组 `runs_B_refined`
- 聚合 B 组 `runs_B_refined -> aggregated_B`

### 第二阶段：构建 A/B 训练输入

- `aggregated_A/responses.csv -> surrogate_dataset_A`
- `aggregated_B/responses.csv -> surrogate_dataset_B`

### 第三阶段：训练第一版联合模型

- 训练 `stress_surrogate_ab_A_seed42`
- 训练 `stress_surrogate_ab_B_seed42`

### 第四阶段：导出和排序

- 导出 A/B bundle
- 对同一批 `layouts_ab_mix.jsonl` 做 ranking

### 第五阶段：输出明早能看的摘要

- A/B 响应分布对比
- A/B truth score span 对比
- A/B surrogate 验证指标对比
- A/B predicted ranking span 对比
- 如果 ranking 文件存在，则补 `vs truth` 对比

## 今晚不建议自动做的事

- 不建议直接接 RL reward
- 不建议自动启动更大规模 pilot
- 不建议今晚自动改 Abaqus builder
- 不建议今晚自动跑双 seed 训练，除非第一轮顺利跑完且你明确想要更稳的对照

## 预期明早可以拿到的输出

- `aggregated_A/`
- `aggregated_B/`
- `surrogate_dataset_A/`
- `surrogate_dataset_B/`
- `models/stress_surrogate_ab_A_seed42/`
- `models/stress_surrogate_ab_B_seed42/`
- `bundles/stress_surrogate_ab_A_seed42_bundle/`
- `bundles/stress_surrogate_ab_B_seed42_bundle/`
- `analysis/ab_pilot_summary_seed42.json`
- `analysis/ab_pilot_summary_seed42.md`

## 今晚主自动化入口

主脚本：

- [run_ab_pilot_overnight.py](C:/Users/钱成城/Desktop/1/fpc_preprocess/fpc_preprocess/run_ab_pilot_overnight.py)

摘要脚本：

- [summarize_ab_pilot.py](C:/Users/钱成城/Desktop/1/fpc_preprocess/fpc_preprocess/summarize_ab_pilot.py)

## 推荐启动命令

先跑单 seed：

```powershell
python .\fpc_preprocess\fpc_preprocess\run_ab_pilot_overnight.py --seed 42
```

如果你明天想直接连稳定性一起看，再加第二个 seed：

```powershell
python .\fpc_preprocess\fpc_preprocess\run_ab_pilot_overnight.py --seed 42 --with-second-seed
```

## 明早优先看哪几个结论

1. B 组的 `sigma_vm_max` / `score_total` 跨布局跨度是否明显大于 A 组
2. B 组 surrogate 的 `pred_score_span` 是否大于 A 组
3. B 组 `layout_score_spearman` 是否优于 A 组
4. 如果 B 组优势明显，下一步就继续 refined mesh 方向
5. 如果 B 组优势不明显，下一步优先转向分层壳 / 层间建模，而不是继续单层壳扩样本

