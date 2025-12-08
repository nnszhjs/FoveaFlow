# 🚀 快速开始指南

## 5分钟快速上手

### 1. 环境准备

```bash
# 激活虚拟环境（如果已创建）
source .venv/bin/activate

# 确保数据集已准备好
ls ./data/Sintel/training/clean/alley_1/
```

### 2. 运行第一个测试

```bash
# 最简单的测试：使用双三次插值，处理10帧
python experiments/run_pipeline.py \
  --data_path ./data/Sintel/training \
  --scene alley_1 \
  --num_frames 10 \
  --model_type bicubic \
  --output_dir ./results
```

### 3. 查看结果

```bash
# 结果保存在
ls ./results/alley_1_*/reconstructed/

# 查看评估指标
cat ./results/alley_1_*/metrics.json
```

---

## 常用场景

### 场景1: 快速测试（无学习方法）

```bash
python experiments/run_pipeline.py \
  --data_path ./data/Sintel/training \
  --scene alley_1 \
  --num_frames 50 \
  --model_type bicubic
```

### 场景2: 生成训练数据

```bash
python experiments/run_pipeline.py \
  --data_path ./data/Sintel/training \
  --scene alley_1 \
  --gaze_mode saliency \
  --sim_count 5 \
  --num_frames 100 \
  --model_type bicubic
```

### 场景3: 训练模型

```bash
# 1. 先生成训练数据（见场景2）

# 2. 开始训练
python experiments/train.py \
  --results_dir ./results \
  --gt_root ./data/Sintel/training/final \
  --batch_size 4 \
  --epochs 50 \
  --use_gaze \
  --checkpoint_dir ./checkpoints/baseline
```

### 场景4: 使用训练好的模型

```bash
# 训练完成后，使用训练好的模型进行推理
python experiments/run_pipeline.py \
  --data_path ./data/Sintel/training \
  --scene alley_1 \
  --num_frames 50 \
  --model_type baseline
```

### 场景5: 评估结果

```bash
python experiments/evaluate.py \
  --results_dir ./results \
  --gt_path ./data/Sintel/training/final
```

---

## 使用脚本（推荐）

项目提供了便捷脚本：

```bash
# 使用提供的脚本
bash run/simulate.sh
```

脚本内容：
```bash
cd /home/ydyl/FoveaFlow
PYTHONPATH=/home/ydyl/FoveaFlow:$PYTHONPATH \
python experiments/run_pipeline.py \
  --data_path ./data/Sintel/training \
  --scene alley_1 \
  --gaze_mode saliency \
  --gaze_track track \
  --sim_count 3 \
  --num_frames 100 \
  --output_dir ./results
```

---

## 下一步

- 📖 查看 [USAGE.md](./USAGE.md) 了解详细使用方法
- 🏗️ 查看 [BLUEPRINT_V2.md](./BLUEPRINT_V2.md) 了解技术架构
- 🔧 查看 [FIXES.md](./FIXES.md) 了解代码修复

---

## 遇到问题？

1. **找不到模块**：设置 `PYTHONPATH=/home/ydyl/FoveaFlow:$PYTHONPATH`
2. **CUDA错误**：使用CPU模式，在代码中设置 `use_gpu=False`
3. **数据路径错误**：检查 `./data/Sintel/training/clean/` 是否存在

更多问题请查看 [USAGE.md](./USAGE.md) 的故障排除部分。

