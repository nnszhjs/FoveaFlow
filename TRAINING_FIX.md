# 训练问题修复说明

## 🔧 修复的问题

### 问题：`BaselineSRWrapper` 没有 `to()` 方法

**错误信息**：
```
AttributeError: 'BaselineSRWrapper' object has no attribute 'to'
```

**原因**：
- `BaselineSRWrapper` 只继承了 `ReconstructionModel`（抽象基类）
- 没有继承 `nn.Module`，所以没有 `to()`、`train()`、`eval()` 等方法

**修复**：
1. ✅ 让 `BaselineSRWrapper` 同时继承 `nn.Module` 和 `ReconstructionModel`
2. ✅ 添加 `train()` 和 `eval()` 方法
3. ✅ 移除初始化时的 `eval()` 调用，让训练脚本控制模式
4. ✅ 修复训练脚本中的模型创建和状态保存/加载

## 📝 修改的文件

### 1. `src/models/baseline.py`

- `BaselineSRWrapper` 现在继承 `nn.Module`：
  ```python
  class BaselineSRWrapper(nn.Module, ReconstructionModel):
  ```

- 添加了 `train()` 和 `eval()` 方法：
  ```python
  def train(self, mode: bool = True):
      super().train(mode)
      self.model.train(mode)
      return self
  
  def eval(self):
      return self.train(False)
  ```

- 移除了初始化时的 `eval()` 调用

### 2. `experiments/train.py`

- 修复了模型创建：
  ```python
  model = create_model(use_gaze=args.use_gaze, use_gpu=(device.type == 'cuda'))
  model.to(device)  # 现在可以正常调用
  model.train()  # 设置为训练模式
  ```

- 修复了检查点保存（处理包装器的state_dict）：
  ```python
  if hasattr(model, 'model'):
      model_state_dict = model.model.state_dict()
  else:
      model_state_dict = model.state_dict()
  ```

- 修复了检查点加载（处理包装器的state_dict）

## ✅ 验证

已通过测试：
- ✅ `BaselineSRWrapper` 继承 `nn.Module`
- ✅ 有 `to()` 方法
- ✅ 有 `train()` 方法
- ✅ 模型可以成功移动到设备
- ✅ 模型可以设置为训练模式

## 🚀 现在可以正常训练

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

