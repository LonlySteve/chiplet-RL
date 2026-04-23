# FlexChip RL 训练环境 - 完成报告

## ✅ 已完成的6个步骤

### **Step 1: 安装依赖** ✓
```bash
pip install gymnasium stable-baselines3 pytest
```

### **Step 2: 编写环境文件 (fpc_env.py)** ✓
- 实现了 Gymnasium 风格的强化学习环境
- 40×40 降采样网格（从 200×200）
- 112 个元器件逐步放置
- 稀疏 HPWL 奖励机制
- 合法性检查（边界、碰撞）
- 完整的观察空间：canvas + component_features + placed_mask

### **Step 3: 编写训练脚本 (train_fpc_rl.py)** ✓
- PPO 算法实现
- 支持并行环境训练
- TensorBoard 日志记录
- 自动检查点保存
- 评估回调机制
- 命令行参数配置

### **Step 4: 编写测试文件 (test_fpc_env.py)** ✓
- 13 个单元测试全部通过
- 覆盖环境初始化、动作空间、奖励计算等
- 包含独立快速测试脚本

### **Step 5: 运行测试** ✓
```bash
pytest test_fpc_env.py -v
# 13 passed in 1.16s
```

### **Step 6: Smoke Test** ✓
```bash
python smoke_test.py
# 所有组件测试通过
```

---

## 📁 文件结构

```
fpc_preprocess/fpc_preprocess/
├── fpc_env.py                    # RL 环境实现
├── train_fpc_rl.py               # PPO 训练脚本
├── test_fpc_env.py               # 单元测试
├── smoke_test.py                 # 烟雾测试
│
├── components_features.json      # 112 个元器件几何特征
├── netlist_graph.json            # 76 个网络拓扑
├── canvas_mask.npy               # 200×200 异形画布
├── canvas_mask.json              # 画布元数据
│
└── gnn_encoder_pretrained.pth    # 预训练 GAT Encoder（可选集成）
```

---

## 🚀 快速开始

### 1. 运行单元测试
```bash
cd fpc_preprocess/fpc_preprocess
python -m pytest test_fpc_env.py -v
```

### 2. 运行烟雾测试（验证整个管线）
```bash
python smoke_test.py
```

### 3. 开始训练（小规模测试）
```bash
python train_fpc_rl.py --mode train \
    --total-timesteps 10000 \
    --grid-size 40 \
    --n-envs 2 \
    --seed 42
```

### 4. 正式训练（100万步）
```bash
python train_fpc_rl.py --mode train \
    --total-timesteps 1000000 \
    --grid-size 40 \
    --n-envs 4 \
    --learning-rate 3e-4 \
    --log-dir ./logs/ \
    --save-dir ./models/
```

### 5. 评估训练好的模型
```bash
python train_fpc_rl.py --mode eval \
    --model-path ./models/best_model.zip \
    --n-eval-episodes 10
```

---

## 📊 关键数值参考

### 环境参数
- **网格尺寸**: 40×40（降采样自 200×200）
- **元器件数量**: 112
- **动作空间**: 1600 (40×40)
- **画布尺寸**: 70mm × 30mm
- **每格物理尺寸**: ~1.75mm

### HPWL 基线（随机布局）
- **最小值**: 5653 mm
- **最大值**: 10250 mm
- **平均值**: 7826 mm
- **标准差**: 678 mm

### PPO 超参数（默认）
- **学习率**: 3e-4
- **批量大小**: 64
- **n_steps**: 2048
- **n_epochs**: 10
- **gamma**: 0.99
- **gae_lambda**: 0.95
- **clip_range**: 0.2
- **ent_coef**: 0.01

---

## 🎯 训练目标

### Phase 1: 纯 HPWL 优化（当前）
- 目标：将平均 HPWL 从 7826 降低到 < 6000
- 指标：Episode reward, HPWL 分布
- 预期步数：1M ~ 5M

### Phase 2: 应力感知布局（后续）
- 集成 Abaqus 仿真数据
- 多目标优化：HPWL + Stress
- 加载预训练 GAT Encoder

### Phase 3: 跨网表泛化（长期）
- 在多个微系统网表上训练
- 零样本迁移到新设计

---

## 🐛 故障排查

### 问题1: UnicodeEncodeError (Windows)
**症状**: `'gbk' codec can't encode character '\u2713'`

**解决**: 所有 print 语句已改用 ASCII 字符（[OK]/[FAIL]）

### 问题2: 内存不足
**症状**: 训练时 OOM

**解决**:
- 减少 `--n-envs` 参数
- 降低 `--batch-size`
- 使用更小的网格（如 20×20）

### 问题3: 训练不稳定
**症状**: Loss 爆炸或 NaN

**解决**:
- 降低学习率：`--learning-rate 1e-4`
- 增加 `--n-epochs`
- 检查环境重置逻辑

---

## 📈 监控训练

### TensorBoard 可视化
```bash
tensorboard --logdir ./logs/
```

访问 http://localhost:6006 查看：
- Episode reward 曲线
- Policy loss / Value loss
- Entropy 变化
- Learning rate

### 关键指标
- **ep_rew_mean**: 平均 Episode 奖励（越负越好，因为是 -HPWL）
- **ep_len_mean**: 平均 Episode 长度（应接近 112）
- **policy_loss**: 策略网络损失
- **value_loss**: 价值网络损失

---

## 🔧 下一步工作

### 优先级 1: 完整训练
1. 运行 1M 步训练
2. 监控 TensorBoard
3. 评估最佳模型
4. 可视化布局结果

### 优先级 2: 性能优化
1. 尝试不同的超参数
2. 集成预训练 GAT Encoder
3. 实现更密集的奖励（中间步骤也给予奖励）

### 优先级 3: 应力集成
1. 完成 Abaqus 仿真自动化
2. 训练应力代理模型
3. 多目标 PPO 训练

---

## 📝 架构决策记录

### 决策1: 40×40 降采样网格
**原因**: 200×200 网格（160K 动作空间）对 PPO 过大，40×40（1600 动作）更易训练

**权衡**: 精度损失 vs 训练速度

### 决策2: 稀疏 HPWL 奖励
**原因**: 简化实现，避免每步计算 HPWL 的开销

**权衡**: 信用分配困难 vs 实现简单

### 决策3: 随机放置顺序
**原因**: 增加探索多样性，避免固定顺序的偏见

**权衡**: 策略复杂度增加 vs 泛化能力提升

---

## 📚 参考资料

- [Stable-Baselines3 文档](https://stable-baselines3.readthedocs.io/)
- [Gymnasium 文档](https://gymnasium.farama.org/)
- [PPO 论文](https://arxiv.org/abs/1707.06347)
- [AlphaChip 论文](https://arxiv.org/abs/2004.10746)

---

**生成时间**: 2026-03-28
**环境版本**: Python 3.13, PyTorch 2.0+, Stable-Baselines3 2.0+
**状态**: ✅ 所有测试通过，准备开始训练
