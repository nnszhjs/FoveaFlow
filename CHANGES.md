# 重构改动说明

## 概述

按照蓝图要求，重构了图像传输流和重建流，实现了区域划分传输、光流数据传输，以及统一的数据接口。同时重构了重建流，支持无学习方法和baseline模型，并在`src/models`中分门别类组织好。

## 主要改动

### 1. 传输流重构（按照蓝图）

#### 新增文件：
- `src/transmission/pipeline.py` - 传输流主流程，支持区域划分传输和光流传输
- `src/transmission/processors/region_transmitter.py` - 区域传输器，实现ROI、中间、边缘区域分别压缩传输

#### 修改文件：
- `src/transmission/packet/packet_builder.py` - 扩展数据包格式，支持区域数据和光流数据的可选传输
  - 新增 `build_regions()` 方法：构建包含区域数据的数据包
  - 新增 `parse_regions()` 方法：解析区域数据包
  - 保持向后兼容：旧的 `build()` 和 `parse()` 方法仍然可用

#### 核心功能：
- **区域划分传输**：将图像划分为ROI、中间、边缘三个区域，分别压缩传输
- **光流数据传输**：支持传输光流数据（可选）
- **可配置数据需求**：通过 `required_data_types` 参数指定需要传输的数据类型

### 2. 重建流重构

#### 修改文件：
- `src/reconstruction/pipeline.py` - 重构重建流，支持无学习方法和baseline模型
  - 支持多种模型类型：`bicubic`, `lanczos`, `baseline`, `esrgan`
  - 使用统一的数据接口
  - 支持时域融合（可选）

- `src/reconstruction/processors/data_receiver.py` - 更新数据接收器
  - 支持新版区域数据包格式
  - 保持向后兼容旧格式

### 3. 模型组织（src/models）

#### 新增文件：
- `src/models/base.py` - 重建模型基类，定义统一接口
- `src/models/non_learning.py` - 无学习方法
  - `BicubicUpscaler` - 双三次插值
  - `LanczosUpscaler` - Lanczos插值
  - `BilinearUpscaler` - 双线性插值

#### 修改文件：
- `src/models/baseline.py` - Baseline模型
  - 新增 `BaselineSRWrapper` 包装器，实现 `ReconstructionModel` 接口
  - 暂时不考虑注视点（后续可加入）
  
- `src/models/__init__.py` - 更新导出

- `src/models/enhanced.py` - Enhanced模型（保持不变）

### 4. 统一数据接口

#### 新增文件：
- `src/utils/data_interface.py` - 统一的数据加载和传输接口
  - `DataInterface` 类：根据模型需求选择需要的数据
  - 支持按需加载：`roi`, `mid`, `edge`, `flow`, `depth`, `normal` 等

### 5. 实验脚本更新

#### 修改文件：
- `experiments/run_pipeline.py` - 更新以适配新接口
  - 新增 `--model_type` 参数：选择重建模型类型
  - 更新传输流和重建流的初始化

## 接口变化

### 传输流接口

**之前**：
```python
transmission_pipeline = TransmissionPipeline(
    bandwidth_mbps=10,
    compression_quality_roi=95,
    ...
)
```

**现在**：
```python
transmission_pipeline = TransmissionPipeline(
    bandwidth_mbps=10,
    compression_quality_roi=95,
    required_data_types={'roi', 'mid', 'edge', 'flow'},  # 新增
    ...
)
```

### 重建流接口

**之前**：
```python
reconstruction_pipeline = ReconstructionPipeline(
    sr_model_path='...',
    flow_model_path='...',
    ...
)
```

**现在**：
```python
reconstruction_pipeline = ReconstructionPipeline(
    model_type='bicubic',  # 新增：选择模型类型
    sr_model_path='...',   # 可选（仅ESRGAN需要）
    flow_model_path='...', # 可选（时域融合）
    required_data_types={'roi', 'mid', 'edge', 'flow'},  # 新增
    ...
)
```

## 数据流变化

### 传输流输出格式

**之前**：
```python
{
    'packet': bytes,  # 单一压缩图像
    'metadata': dict,
    ...
}
```

**现在**：
```python
{
    'packet': bytes,  # 包含区域数据和光流的数据包
    'metadata': dict,
    'transmission_info': dict,
    ...
}
```

数据包内部结构：
- 区域数据：`{'roi': bytes, 'mid': bytes, 'edge': bytes}`
- 光流数据：`np.ndarray` (可选)
- 掩码数据：`{'roi_mask': np.ndarray, ...}` (可选)

### 重建流输入格式

**之前**：
```python
{
    'packet': bytes,  # 单一压缩图像
    'gt': np.ndarray,
}
```

**现在**：
```python
{
    'packet': bytes,  # 区域数据包
    'gt': np.ndarray,
}
```

重建流会自动解析区域数据和光流数据。

## 使用示例

### 使用无学习方法（双三次插值）

```bash
python experiments/run_pipeline.py \
    --data_path ./data/Sintel/training \
    --model_type bicubic \
    --num_frames 100
```

### 使用Baseline模型

```bash
python experiments/run_pipeline.py \
    --data_path ./data/Sintel/training \
    --model_type baseline \
    --num_frames 100
```

### 使用ESRGAN模型

```bash
python experiments/run_pipeline.py \
    --data_path ./data/Sintel/training \
    --model_type esrgan \
    --num_frames 100
```

## 保持的核心功能

1. **三流架构**：数据采集流 → 传输流 → 重建流的整体流程保持不变
2. **注视点渲染**：数据采集流的注视点渲染功能保持不变
3. **时域融合**：重建流的时域融合功能保持不变（可选）
4. **评估指标**：PSNR、SSIM等评估指标计算保持不变

## 后续工作

1. **注视点支持**：Baseline模型暂时不考虑注视点，后续可加入
2. **模型训练**：Baseline和Enhanced模型需要训练权重
3. **性能优化**：区域传输可以进一步优化（只传输有效区域）
4. **更多无学习方法**：可以添加更多传统超分辨率方法

## 注意事项

1. **向后兼容**：旧的数据包格式仍然支持，但建议使用新格式
2. **模型路径**：使用ESRGAN时需要提供模型路径
3. **GPU支持**：Baseline和ESRGAN模型支持GPU加速
4. **数据需求**：模型可以根据需要选择数据类型，减少不必要的数据传输

