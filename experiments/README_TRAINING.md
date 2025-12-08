# 模型训练指南

## Baseline模型：GazeConditionalSR

基于U-Net架构的注视点条件超分辨率网络，能够根据注视点位置重建低分辨率区域。

### 模型特点

- **输入**：低分辨率注视点渲染图像（3通道RGB）
- **条件**：注视点位置（x, y归一化坐标）
- **输出**：高分辨率重建图像（3通道RGB）
- **架构**：U-Net with skip connections + 注视点特征融合

### 训练步骤

#### 1. 准备训练数据

首先运行流水线生成训练数据：

```bash
cd /home/ydyl/FoveaFlow
PYTHONPATH=/home/ydyl/FoveaFlow:$PYTHONPATH \
/home/ydyl/FoveaFlow/.venv/bin/python experiments/run_pipeline.py \
  --data_path ./data/Sintel/training \
  --scene alley_1 \
  --gaze_mode saliency \
  --gaze_track track1 \
  --sim_count 5 \
  --num_frames 100 \
  --output_dir ./results
```

这会生成多个轨道的数据，用于数据增强。

#### 2. 开始训练

```bash
cd /home/ydyl/FoveaFlow
PYTHONPATH=/home/ydyl/FoveaFlow:$PYTHONPATH \
/home/ydyl/FoveaFlow/.venv/bin/python experiments/train.py \
  --results_dir ./results \
  --gt_root ./data/Sintel/training/final \
  --scene alley_1 \  # 可选，None表示使用所有场景
  --batch_size 4 \
  --epochs 50 \
  --lr 1e-4 \
  --use_gaze \  # 使用注视点条件
  --checkpoint_dir ./checkpoints/baseline
```

#### 3. 训练参数说明

- `--results_dir`: results根目录，包含各场景的运行结果
- `--gt_root`: GT根目录（Sintel final pass）
- `--scene`: 场景名，None表示使用所有场景
- `--batch_size`: 批大小（默认4）
- `--epochs`: 训练轮数（默认50）
- `--lr`: 学习率（默认1e-4）
- `--use_gaze`: 使用注视点条件（默认True）
- `--no_gaze`: 不使用注视点条件（用于对比实验）
- `--checkpoint_dir`: 检查点保存目录
- `--resume`: 恢复训练的检查点路径
- `--val_split`: 验证集比例（默认0.2）

#### 4. 监控训练

训练过程会记录到TensorBoard：

```bash
tensorboard --logdir ./checkpoints/baseline/logs
```

#### 5. 检查点

- `latest.pth`: 最新检查点
- `best.pth`: 最佳PSNR模型

### 模型使用

训练完成后，可以在重建流中使用训练好的模型：

```python
from src.models.baseline import create_model
import torch

# 加载模型
model = create_model(use_gaze=True)
checkpoint = torch.load('./checkpoints/baseline/best.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 推理
with torch.no_grad():
    output = model(lr_image, gaze_position)
```

### 对比实验

可以训练两个版本进行对比：

1. **使用注视点条件**：`--use_gaze`
2. **不使用注视点条件**：`--no_gaze`

比较两者的PSNR/SSIM差异，验证注视点条件的效果。

