# 📖 FoveaFlow 使用指南

## 📋 目录

1. [环境准备](#1-环境准备)
2. [数据准备](#2-数据准备)
3. [快速开始 - 运行推理](#3-快速开始---运行推理)
4. [训练模型](#4-训练模型)
5. [使用训练好的模型](#5-使用训练好的模型)
6. [评估结果](#6-评估结果)
7. [可视化](#7-可视化)

---

## 1. 环境准备

### 1.1 安装依赖

```bash
# 创建虚拟环境（推荐）
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# 或
.venv\Scripts\activate  # Windows

# 安装依赖
pip install torch torchvision
pip install opencv-python numpy
pip install tensorboard  # 用于训练监控
pip install tqdm  # 进度条
```

### 1.2 数据集准备

确保 Sintel 数据集已下载并解压到 `./data/Sintel/` 目录：

```
data/
└── Sintel/
    └── training/
        ├── clean/      # 无特效RGB图像
        ├── final/      # 完整特效RGB图像（Ground Truth）
        ├── flow/       # 光流数据 (.flo)
        └── depth/      # 深度数据 (.dpt)
```

---

## 2. 数据准备

### 2.1 生成训练数据

在训练模型之前，需要先运行流水线生成训练数据：

```bash
# 使用脚本（推荐）
bash run/simulate.sh

# 或直接运行
python experiments/run_pipeline.py \
  --data_path ./data/Sintel/training \
  --scene alley_1 \
  --gaze_mode saliency \
  --gaze_track track \
  --sim_count 3 \
  --num_frames 100 \
  --output_dir ./results \
  --model_type bicubic
```

**参数说明**：
- `--data_path`: Sintel数据集路径
- `--scene`: 场景名（如 `alley_1`），不指定则处理所有场景
- `--gaze_mode`: 注视点模式
  - `random`: 随机注视点
  - `fixed`: 固定注视点
  - `trajectory`: 轨迹文件
  - `saliency`: 基于显著性
  - `flow`: 基于光流
- `--gaze_track`: 轨道名称
- `--sim_count`: 同一场景生成多个轨道（用于数据增强）
- `--num_frames`: 处理的帧数（默认处理所有帧）
- `--output_dir`: 输出目录
- `--model_type`: 重建模型类型
  - `bicubic`: 双三次插值（无学习，快速）
  - `lanczos`: Lanczos插值（无学习）
  - `baseline`: Baseline模型（需要训练）
  - `esrgan`: ESRGAN模型（需要预训练权重）

**输出结构**：
```
results/
└── alley_1_track1_20241209_001027/
    ├── reconstructed/      # 重建后的图像
    │   ├── frame_0001.png
    │   └── ...
    ├── metrics.json        # 评估指标
    └── bandwidth_log.json  # 带宽日志
```

---

## 3. 快速开始 - 运行推理

### 3.1 使用无学习方法（无需训练）

最简单的方式是使用无学习方法，无需训练即可运行：

```bash
# 使用双三次插值
python experiments/run_pipeline.py \
  --data_path ./data/Sintel/training \
  --scene alley_1 \
  --num_frames 50 \
  --model_type bicubic \
  --output_dir ./results

# 使用Lanczos插值
python experiments/run_pipeline.py \
  --data_path ./data/Sintel/training \
  --scene alley_1 \
  --num_frames 50 \
  --model_type lanczos \
  --output_dir ./results
```

### 3.2 使用ESRGAN（需要预训练权重）

如果有ESRGAN预训练权重：

```bash
python experiments/run_pipeline.py \
  --data_path ./data/Sintel/training \
  --scene alley_1 \
  --num_frames 50 \
  --model_type esrgan \
  --output_dir ./results
```

**注意**：需要将ESRGAN权重放在 `./checkpoints/esrgan/RRDB_ESRGAN_x4.pth`

---

## 4. 训练模型

### 4.1 查看可用场景

首先查看有哪些场景可用：

```bash
python experiments/train.py \
  --data_path ./data/Sintel/training \
  --list_scenes
```

### 4.2 训练Baseline模型（推荐：直接数据采集）

**新方式**：直接从数据采集流获取数据，无需先运行完整流程：

```bash
# 单个场景（推荐用于快速测试）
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

# 多个场景（逗号分隔）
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

# 所有场景（不指定--scene）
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

**优点**：
- ✅ 直接从数据采集流获取数据，更高效
- ✅ 不需要先运行完整流程生成results
- ✅ 数据更原始，没有经过传输流和重建流的处理

### 4.2 训练Baseline模型（旧方式：从results目录）

如果需要使用已处理的数据：

```bash
# 1. 先运行流水线生成数据
python experiments/run_pipeline.py \
  --data_path ./data/Sintel/training \
  --scene alley_1 \
  --gaze_mode saliency \
  --sim_count 5 \
  --num_frames 100 \
  --model_type bicubic

# 2. 从results目录训练
python experiments/train.py \
  --results_dir ./results \
  --gt_root ./data/Sintel/training/final \
  --scene alley_1 \
  --batch_size 4 \
  --epochs 50 \
  --lr 1e-4 \
  --use_gaze \
  --checkpoint_dir ./checkpoints/baseline
```

**训练参数说明**：
- `--results_dir`: 训练数据目录（包含各场景的运行结果）
- `--gt_root`: Ground Truth根目录
- `--scene`: 场景名，`None`表示使用所有场景
- `--batch_size`: 批大小（默认4）
- `--epochs`: 训练轮数（默认50）
- `--lr`: 学习率（默认1e-4）
- `--use_gaze`: 使用注视点条件
- `--no_gaze`: 不使用注视点条件（用于对比实验）
- `--use_flow`: 使用光流（Enhanced模型）
- `--use_normal`: 使用法线（Enhanced模型）
- `--use_depth`: 使用深度（Enhanced模型）
- `--model_type`: 模型类型（`baseline` 或 `enhanced`）
- `--checkpoint_dir`: 检查点保存目录
- `--resume`: 恢复训练的检查点路径
- `--val_split`: 验证集比例（默认0.2）

### 4.3 训练Enhanced模型（多模态）

```bash
python experiments/train.py \
  --results_dir ./results \
  --gt_root ./data/Sintel/training/final \
  --scene alley_1 \
  --batch_size 4 \
  --epochs 50 \
  --lr 1e-4 \
  --use_gaze \
  --use_flow \
  --use_normal \
  --use_depth \
  --model_type enhanced \
  --checkpoint_dir ./checkpoints/enhanced
```

### 4.4 监控训练

训练过程会记录到TensorBoard：

```bash
tensorboard --logdir ./checkpoints/baseline/logs
```

然后在浏览器打开 `http://localhost:6006` 查看训练曲线。

### 4.5 检查点

训练过程中会保存：
- `latest.pth`: 最新检查点（每个epoch保存）
- `best.pth`: 最佳PSNR模型（自动保存）

---

## 5. 使用训练好的模型

### 5.1 加载训练好的模型

训练完成后，可以在推理时使用训练好的模型：

```bash
python experiments/run_pipeline.py \
  --data_path ./data/Sintel/training \
  --scene alley_1 \
  --num_frames 50 \
  --model_type baseline \
  --output_dir ./results
```

**注意**：需要在代码中指定模型路径，或者修改 `run_pipeline.py` 添加 `--checkpoint` 参数。

### 5.2 在代码中使用

```python
from src.models.baseline import create_model
import torch

# 加载模型
model = create_model(use_gaze=True, use_gpu=True)
checkpoint = torch.load('./checkpoints/baseline/best.pth')
model.model.load_state_dict(checkpoint['model_state_dict'])
model.model.eval()

# 推理
import numpy as np
lr_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
gaze = np.array([0.5, 0.5])  # 归一化坐标

with torch.no_grad():
    output = model.upscale(lr_image, gaze=gaze)
```

---

## 6. 评估结果

### 6.1 评估重建质量

运行评估脚本计算PSNR和SSIM：

```bash
python experiments/evaluate.py \
  --results_dir ./results \
  --gt_path ./data/Sintel/training/final \
  --scene alley_1
```

**输出**：
- `metrics_eval.json`: 每帧的评估指标
- `metrics_eval_summary.json`: 汇总统计

### 6.2 查看评估结果

```python
import json

with open('./results/metrics_eval_summary.json', 'r') as f:
    results = json.load(f)

print(f"平均PSNR: {results['summary']['psnr_avg']:.2f} dB")
print(f"平均SSIM: {results['summary']['ssim_avg']:.4f}")
```

---

## 7. 可视化

### 7.1 生成可视化视频

```bash
python experiments/make_viz_video.py \
  --results_dir ./results/alley_1_track1_20241209_001027 \
  --output_path ./results/viz.mp4
```

这会生成一个可视化视频，展示：
- 原始帧
- 重建帧
- 注视点位置
- 评估指标

---

## 📝 常用命令总结

### 快速测试（无学习方法）

```bash
# 最简单的测试
python experiments/run_pipeline.py \
  --data_path ./data/Sintel/training \
  --scene alley_1 \
  --num_frames 10 \
  --model_type bicubic
```

### 生成训练数据

```bash
python experiments/run_pipeline.py \
  --data_path ./data/Sintel/training \
  --scene alley_1 \
  --gaze_mode saliency \
  --sim_count 5 \
  --num_frames 100 \
  --model_type bicubic
```

### 训练模型（推荐：直接数据采集）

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

**详细训练指南请查看 [TRAINING_GUIDE.md](./TRAINING_GUIDE.md)**

### 评估结果

```bash
python experiments/evaluate.py \
  --results_dir ./results \
  --gt_path ./data/Sintel/training/final
```

---

## 🔧 故障排除

### 问题1: 找不到模块

```bash
# 设置PYTHONPATH
export PYTHONPATH=/home/ydyl/FoveaFlow:$PYTHONPATH

# 或在脚本中设置
PYTHONPATH=/home/ydyl/FoveaFlow:$PYTHONPATH python experiments/run_pipeline.py ...
```

### 问题2: CUDA内存不足

- 减小 `--batch_size`
- 使用CPU：在代码中设置 `use_gpu=False`

### 问题3: 数据路径错误

确保数据集路径正确：
```bash
ls ./data/Sintel/training/clean/alley_1/
```

### 问题4: 模型权重不存在

- Baseline/Enhanced模型：需要先训练
- ESRGAN模型：需要下载预训练权重

---

## 📚 更多信息

- **技术蓝图**: 查看 `BLUEPRINT_V2.md`
- **改动说明**: 查看 `CHANGES.md`
- **修复说明**: 查看 `FIXES.md`
- **训练指南**: 查看 `experiments/README_TRAINING.md`

---

## 💡 提示

1. **首次运行**：建议先用 `--num_frames 10` 测试，确保一切正常
2. **训练数据**：生成多个轨道的数据可以提高模型泛化能力
3. **模型选择**：
   - 快速测试：使用 `bicubic`
   - 最佳质量：训练 `baseline` 或 `enhanced`
   - 预训练：使用 `esrgan`（如果有权重）
4. **监控训练**：使用TensorBoard实时查看训练进度
5. **对比实验**：训练 `--use_gaze` 和 `--no_gaze` 版本进行对比

