# 🎓 训练指南 - 直接从三流获取数据

## 📋 概述

现在支持**直接从数据采集流获取训练数据**，无需先运行完整的三流流程生成results目录。

## 🆕 新方式 vs 旧方式

### ✅ 新方式（推荐）：直接数据采集

**优点**：
- ✅ 直接从数据采集流获取数据，更高效
- ✅ 不需要先运行完整流程生成results
- ✅ 数据更原始，没有经过传输流和重建流的处理
- ✅ 支持动态生成不同注视点模式的数据

**使用方式**：
```bash
python experiments/train.py \
  --data_path ./data/Sintel/training \
  --gt_root ./data/Sintel/training/final \
  --scene alley_1 \
  --use_direct \
  --gaze_mode random \
  --batch_size 4 \
  --epochs 50 \
  --use_gaze \
  --checkpoint_dir ./checkpoints/baseline
```

### 📦 旧方式：从results目录加载

**使用场景**：
- 如果已经运行过完整流程，有results目录
- 想要使用特定注视点轨迹的数据

**使用方式**：
```bash
python experiments/train.py \
  --results_dir ./results \
  --gt_root ./data/Sintel/training/final \
  --scene alley_1 \
  --batch_size 4 \
  --epochs 50 \
  --use_gaze \
  --checkpoint_dir ./checkpoints/baseline
```

## 🚀 快速开始训练

### 0. 查看可用场景

首先查看有哪些场景可用：

```bash
python experiments/train.py \
  --data_path ./data/Sintel/training \
  --list_scenes
```

输出示例：
```
可用场景（共 23 个）：
  1. alley_1
  2. alley_2
  3. bamboo_1
  ...
```

### 1. 单个场景训练（推荐用于快速测试）

```bash
python experiments/train.py \
  --data_path ./data/Sintel/training \
  --gt_root ./data/Sintel/training/final \
  --scene alley_1 \
  --use_direct \
  --gaze_mode random \
  --batch_size 4 \
  --epochs 50 \
  --lr 1e-4 \
  --use_gaze \
  --checkpoint_dir ./checkpoints/baseline
```

### 2. 多个场景训练

使用逗号分隔多个场景：

```bash
python experiments/train.py \
  --data_path ./data/Sintel/training \
  --gt_root ./data/Sintel/training/final \
  --scene "alley_1,bamboo_1" \
  --use_direct \
  --gaze_mode random \
  --batch_size 4 \
  --epochs 50 \
  --use_gaze \
  --checkpoint_dir ./checkpoints/baseline
```

### 3. 所有场景训练

不指定 `--scene` 参数：

```bash
python experiments/train.py \
  --data_path ./data/Sintel/training \
  --gt_root ./data/Sintel/training/final \
  --use_direct \
  --gaze_mode random \
  --batch_size 4 \
  --epochs 50 \
  --use_gaze \
  --checkpoint_dir ./checkpoints/baseline
```

### 2. 使用不同注视点模式

```bash
# 随机注视点
python experiments/train.py \
  --data_path ./data/Sintel/training \
  --gt_root ./data/Sintel/training/final \
  --use_direct \
  --gaze_mode random \
  --use_gaze

# 基于显著性的注视点
python experiments/train.py \
  --data_path ./data/Sintel/training \
  --gt_root ./data/Sintel/training/final \
  --use_direct \
  --gaze_mode saliency \
  --use_gaze

# 基于光流的注视点
python experiments/train.py \
  --data_path ./data/Sintel/training \
  --gt_root ./data/Sintel/training/final \
  --use_direct \
  --gaze_mode flow \
  --use_gaze
```

### 3. 训练Enhanced模型（多模态）

```bash
python experiments/train.py \
  --data_path ./data/Sintel/training \
  --gt_root ./data/Sintel/training/final \
  --use_direct \
  --gaze_mode random \
  --model_type enhanced \
  --use_gaze \
  --use_flow \
  --use_normal \
  --use_depth \
  --checkpoint_dir ./checkpoints/enhanced
```

## 📊 数据流程对比

### 旧方式（从results目录）
```
数据采集流 → 传输流 → 重建流 → results目录 → 训练数据集
                                    ↑
                              从这里加载
```

### 新方式（直接数据采集）✨
```
数据采集流 → 训练数据集
     ↑
直接从这获取
```

## 🔧 参数说明

### 直接数据采集模式参数

- `--use_direct`: 启用直接数据采集模式（默认True）
- `--data_path`: Sintel数据集路径（如 `./data/Sintel/training`）
- `--scene`: 场景选择
  - 单个场景：`--scene alley_1`
  - 多个场景：`--scene "alley_1,bamboo_1"`（逗号分隔）
  - 所有场景：不指定 `--scene` 或 `--scene None`
- `--list_scenes`: 列出所有可用场景并退出
- `--gaze_mode`: 注视点生成模式
  - `random`: 随机注视点
  - `fixed`: 固定注视点
  - `trajectory`: 轨迹文件
  - `saliency`: 基于显著性
  - `flow`: 基于光流

### 通用训练参数

- `--batch_size`: 批大小（默认4）
- `--epochs`: 训练轮数（默认50）
- `--lr`: 学习率（默认1e-4）
- `--use_gaze`: 使用注视点条件
- `--use_flow`: 使用光流（Enhanced模型）
- `--use_normal`: 使用法线（Enhanced模型）
- `--use_depth`: 使用深度（Enhanced模型）
- `--model_type`: 模型类型（`baseline` 或 `enhanced`）
- `--checkpoint_dir`: 检查点保存目录
- `--resume`: 恢复训练的检查点路径
- `--val_split`: 验证集比例（默认0.2）

## 💡 最佳实践

1. **首次训练**：使用 `--use_direct` 模式，更简单高效
2. **数据增强**：可以多次运行训练，每次使用不同的 `--gaze_mode`
3. **对比实验**：
   - 训练 `--use_gaze` 版本
   - 训练 `--no_gaze` 版本
   - 对比两者的PSNR/SSIM差异
4. **多场景训练**：不指定 `--scene`，使用所有场景的数据

## 📝 示例：完整训练流程

```bash
# 1. 训练Baseline模型（使用随机注视点）
python experiments/train.py \
  --data_path ./data/Sintel/training \
  --gt_root ./data/Sintel/training/final \
  --use_direct \
  --gaze_mode random \
  --batch_size 4 \
  --epochs 50 \
  --use_gaze \
  --checkpoint_dir ./checkpoints/baseline_random

# 2. 训练Baseline模型（使用显著性注视点）
python experiments/train.py \
  --data_path ./data/Sintel/training \
  --gt_root ./data/Sintel/training/final \
  --use_direct \
  --gaze_mode saliency \
  --batch_size 4 \
  --epochs 50 \
  --use_gaze \
  --checkpoint_dir ./checkpoints/baseline_saliency

# 3. 训练Enhanced模型（多模态）
python experiments/train.py \
  --data_path ./data/Sintel/training \
  --gt_root ./data/Sintel/training/final \
  --use_direct \
  --gaze_mode random \
  --model_type enhanced \
  --use_gaze \
  --use_flow \
  --checkpoint_dir ./checkpoints/enhanced
```

## 🎯 监控训练

```bash
# 启动TensorBoard
tensorboard --logdir ./checkpoints/baseline/logs

# 在浏览器打开 http://localhost:6006
```

## ✅ 检查点

训练过程中会保存：
- `latest.pth`: 最新检查点（每个epoch）
- `best.pth`: 最佳PSNR模型（自动保存）

## 🔄 恢复训练

```bash
python experiments/train.py \
  --data_path ./data/Sintel/training \
  --gt_root ./data/Sintel/training/final \
  --use_direct \
  --resume ./checkpoints/baseline/latest.pth \
  --checkpoint_dir ./checkpoints/baseline
```

