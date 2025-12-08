# 🛠️ Project Aether: 深度注视点混合流重建系统
## 基于Sintel数据集的三流架构蓝图 | Three-Stream Architecture Blueprint

> **基于MPI-Sintel数据集，采用三个逻辑流模拟完整的数据传输与重建流程**

---

## 📋 目录

1. [系统架构概述](#1-系统架构概述)
2. [数据采集流（Data Acquisition Stream）](#2-数据采集流data-acquisition-stream)
3. [传输流（Transmission Stream）](#3-传输流transmission-stream)
4. [重建流（Reconstruction Stream）](#4-重建流reconstruction-stream)
5. [三流集成工作流](#5-三流集成工作流)
6. [数据流与接口定义](#6-数据流与接口定义)
7. [实现要点与技巧](#7-实现要点与技巧)
8. [性能优化策略](#8-性能优化策略)
9. [调试与验证](#9-调试与验证)

---

## 1. 系统架构概述

### 1.1 三流架构设计

本系统采用**三个独立的逻辑流**来模拟完整的注视点渲染与重建流程：

```
┌─────────────────────────────────────────────────────────────┐
│                    数据采集流 (Stream 1)                      │
│  从Sintel数据集读取 → 应用注视点渲染 → 生成多分辨率帧          │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                    传输流 (Stream 2)                          │
│  压缩编码 → 模拟带宽限制 → 传输数据包                          │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                    重建流 (Stream 3)                          │
│  接收数据 → 超分辨率重建 → 时域融合 → 输出最终帧               │
└─────────────────────────────────────────────────────────────┘
```

### 1.2 核心设计理念

- **流式处理**：三个流可以独立运行，通过队列/管道连接
- **模拟真实场景**：传输流模拟网络带宽限制和压缩损失
- **模块化设计**：每个流都是独立的模块，便于测试和优化
- **数据驱动**：使用Sintel数据集，无需Unity实时渲染

### 1.3 技术栈

**数据采集流：**
- Python + OpenCV（图像处理）
- NumPy（数值计算）
- 注视点渲染算法（多分辨率生成）

**传输流：**
- JPEG/PNG压缩（模拟编码）
- 队列/管道（模拟网络传输）
- 带宽限制模拟器

**重建流：**
- PyTorch（深度学习）
- RAFT（光流估计）
- ESRGAN/EDSR（超分辨率）
- 时域融合算法

---

## 2. 数据采集流（Data Acquisition Stream）

### 2.1 功能概述

**目标**：从Sintel数据集读取数据，应用注视点渲染，生成多分辨率帧序列

**输入**：
- Sintel数据集路径（`./data/Sintel/training/`）
- 注视点位置序列（可随机生成或从文件读取）

**输出**：
- 多分辨率帧序列（ROI高分辨率 + 背景低分辨率）
- 元数据（注视点位置、帧序号、场景信息）

### 2.2 核心流程

#### 步骤1：数据加载
- 读取Sintel训练集的`clean`和`final`通道
- 读取`flow`光流数据（用于后续时域融合）
- 按场景组织数据，保持帧序列连续性

**要点**：
- 使用`src/data_acquisition/loaders/sintel_loader.py`加载数据
- 支持批量加载和单帧加载两种模式
- 缓存机制：避免重复读取同一帧

#### 步骤2：注视点生成
- 生成或加载注视点序列
- 注视点轨迹应平滑，模拟真实视线移动

**要点**：
- 注视点坐标归一化到[0, 1]
- 支持固定注视点、随机注视点、轨迹文件三种模式
- 轨迹平滑：使用高斯滤波避免突变

#### 步骤3：注视点渲染
- 根据注视点位置，将图像分为三个区域：
  - **ROI区域**（焦点周围）：100%分辨率
  - **中间区域**：50%分辨率
  - **边缘区域**：25%分辨率

**要点**：
- 使用`src/data_acquisition/processors/foveation_processor.py`实现
- 区域划分使用距离阈值：0.15（中间区）、0.4（边缘区）
- 边界平滑：使用高斯模糊避免硬边界
- 保持原始分辨率输出，低分辨率区域用双三次插值上采样

#### 步骤4：元数据生成
- 生成每帧的元数据：
  - 帧序号
  - 注视点位置（归一化坐标）
  - 场景名称
  - 时间戳

**要点**：
- 元数据格式：JSON或字典
- 与帧数据同步保存，确保对应关系

### 2.3 输出格式

**帧数据**：
- 格式：NumPy数组 `(H, W, 3)`，uint8
- 分辨率：1024x436（Sintel标准分辨率）

**元数据**：
```python
{
    'frame_id': int,
    'gaze_x': float,  # [0, 1]
    'gaze_y': float,  # [0, 1]
    'scene': str,
    'timestamp': float
}
```

### 2.4 实现文件结构

```
src/data_acquisition/
├── loaders/
│   └── sintel_loader.py          # Sintel数据加载器
├── processors/
│   └── foveation_processor.py    # 注视点渲染处理器
├── generators/
│   └── gaze_generator.py         # 注视点轨迹生成器
└── pipeline.py                    # 数据采集流主流程
```

---

## 3. 传输流（Transmission Stream）

### 3.1 功能概述

**目标**：模拟网络传输过程，包括压缩编码、带宽限制、数据包传输

**输入**：
- 多分辨率帧序列（来自数据采集流）
- 元数据

**输出**：
- 压缩后的帧数据（JPEG编码）
- 传输延迟信息
- 数据包序列

### 3.2 核心流程

#### 步骤1：图像压缩
- 将多分辨率帧压缩为JPEG格式
- 不同区域使用不同质量参数：
  - ROI区域：质量90-95（高保真）
  - 中间区域：质量70-80（平衡）
  - 边缘区域：质量50-60（节省带宽）

**要点**：
- 使用`src/transmission/processors/image_compressor.py`实现
- 支持分区域压缩：先分割再压缩，最后合并
- 或者全图压缩：统一质量参数，简单但不够精细

#### 步骤2：带宽限制模拟
- 模拟固定带宽下的传输速率
- 计算每帧的传输时间

**要点**：
- 使用`src/transmission/simulators/bandwidth_simulator.py`实现
- 带宽参数：可配置（如10 Mbps、50 Mbps）
- 传输时间 = 数据大小 / 带宽
- 添加随机抖动，模拟真实网络波动

#### 步骤3：数据包封装
- 将压缩后的图像和元数据封装为数据包
- 添加包头信息：帧序号、时间戳、数据大小

**要点**：
- 数据包格式：
  ```
  [Header: 16 bytes]
  - frame_id: uint32 (4 bytes)
  - timestamp: float64 (8 bytes)
  - data_size: uint32 (4 bytes)
  [Payload: variable]
  - image_data: JPEG bytes
  - metadata: JSON bytes
  ```

#### 步骤4：队列传输
- 使用队列模拟网络传输
- 支持丢包模拟（可选）

**要点**：
- 使用Python `queue.Queue`实现
- 生产者：数据采集流
- 消费者：重建流
- 队列大小限制：模拟缓冲区溢出

### 3.3 输出格式

**压缩帧数据**：
- 格式：JPEG字节流
- 大小：可变（取决于压缩质量）

**传输信息**：
```python
{
    'frame_id': int,
    'compressed_size': int,  # bytes
    'transmission_time': float,  # seconds
    'bandwidth_used': float  # Mbps
}
```

### 3.4 实现文件结构

```
src/transmission/
├── processors/
│   └── image_compressor.py       # 图像压缩器
├── simulators/
│   └── bandwidth_simulator.py    # 带宽模拟器
├── packet/
│   └── packet_builder.py         # 数据包构建器
└── pipeline.py                    # 传输流主流程
```

---

## 4. 重建流（Reconstruction Stream）

### 4.1 功能概述

**目标**：接收压缩帧，进行超分辨率重建和时域融合，输出高质量重建帧

**输入**：
- 压缩后的帧数据（来自传输流）
- 历史帧缓存（用于时域融合）

**输出**：
- 重建后的高分辨率帧
- 质量评估指标（PSNR、SSIM）

### 4.2 核心流程

#### 步骤1：数据接收与解码
- 从传输流队列接收数据包
- 解析包头，提取图像和元数据
- JPEG解码为NumPy数组

**要点**：
- 使用`src/reconstruction/processors/data_receiver.py`实现
- 错误处理：数据损坏、丢包
- 超时处理：避免阻塞

#### 步骤2：区域分割
- 根据元数据中的注视点位置，分割不同区域
- 识别需要重建的低分辨率区域

**要点**：
- ROI区域：直接使用，无需重建
- 中间/边缘区域：需要超分辨率重建
- 使用掩码标记不同区域

#### 步骤3：超分辨率重建
- 对低分辨率区域使用ESRGAN/EDSR进行重建
- 批处理：一次处理多个区域块

**要点**：
- 使用`src/reconstruction/models/super_resolution.py`封装模型
- 输入归一化：像素值[0, 255] → [0, 1]
- 输出反归一化：[0, 1] → [0, 255]
- GPU加速：使用CUDA（如果可用）

#### 步骤4：时域重投影
- 使用RAFT估计当前帧与前一帧的光流
- 将前一帧重投影到当前帧
- 融合重投影帧和当前帧

**要点**：
- 使用`src/reconstruction/models/optical_flow.py`封装RAFT
- 光流估计：只在需要时计算（如每N帧）
- 重投影权重：根据重投影误差动态调整
- 历史帧缓存：只保留最近5帧

#### 步骤5：区域融合
- 将ROI区域、重建区域、时域增强区域融合
- 边界平滑：使用高斯模糊

**要点**：
- 融合策略：
  - ROI区域：直接使用（权重1.0）
  - 重建区域：超分辨率结果 + 时域信息（权重0.7 + 0.3）
  - 边缘区域：主要使用时域信息（权重0.5 + 0.5）
- 颜色空间：在YUV空间融合，保持颜色一致性

#### 步骤6：质量评估
- 计算PSNR和SSIM（如果有Ground Truth）
- 记录评估结果

**要点**：
- 使用`src/reconstruction/utils/metrics.py`计算指标
- 只评估重建区域，不评估ROI区域
- 保存评估结果到文件

### 4.3 输出格式

**重建帧**：
- 格式：NumPy数组 `(H, W, 3)`，uint8
- 分辨率：1024x436（与输入相同）

**评估结果**：
```python
{
    'frame_id': int,
    'psnr': float,
    'ssim': float,
    'reconstruction_time': float  # seconds
}
```

### 4.4 实现文件结构

```
src/reconstruction/
├── processors/
│   ├── data_receiver.py          # 数据接收器
│   └── region_segmenter.py       # 区域分割器
├── models/
│   ├── super_resolution.py       # 超分辨率模型封装
│   └── optical_flow.py           # 光流模型封装
├── fusion/
│   └── temporal_fusion.py        # 时域融合算法
├── utils/
│   └── metrics.py                # 质量评估指标
└── pipeline.py                    # 重建流主流程
```

---

## 5. 三流集成工作流

### 5.1 整体流程

```
1. 初始化阶段
   ├── 加载Sintel数据集
   ├── 初始化三个流的处理器
   ├── 创建队列连接（采集流 → 传输流 → 重建流）
   └── 加载预训练模型（ESRGAN、RAFT）

2. 运行阶段（循环处理每一帧）
   ├── 数据采集流：读取帧 → 注视点渲染 → 输出到队列1
   ├── 传输流：从队列1接收 → 压缩 → 传输模拟 → 输出到队列2
   └── 重建流：从队列2接收 → 解码 → 重建 → 融合 → 输出结果

3. 评估阶段
   ├── 计算质量指标（PSNR、SSIM）
   ├── 保存重建结果
   └── 生成评估报告
```

### 5.2 同步机制

**问题**：三个流运行速度不同，需要同步

**解决方案**：
- **队列缓冲**：使用有界队列，自动阻塞
- **帧序号**：每帧都有唯一ID，确保顺序
- **超时机制**：避免无限等待

### 5.3 错误处理

- **数据采集流错误**：跳过该帧，记录日志
- **传输流错误**：重传机制（可选）或跳过
- **重建流错误**：使用前一帧或双三次插值fallback

### 5.4 性能监控

- **帧率**：每个流的处理速度（fps）
- **延迟**：端到端延迟（采集 → 重建）
- **内存使用**：各流的内存占用
- **GPU使用**：重建流的GPU利用率

---

## 6. 数据流与接口定义

### 6.1 数据流格式

**采集流输出 → 传输流输入**：
```python
{
    'frame': np.ndarray,      # (H, W, 3), uint8
    'metadata': {
        'frame_id': int,
        'gaze_x': float,
        'gaze_y': float,
        'scene': str,
        'timestamp': float
    }
}
```

**传输流输出 → 重建流输入**：
```python
{
    'compressed_data': bytes,  # JPEG字节流
    'metadata': dict,          # 同上
    'transmission_info': {
        'compressed_size': int,
        'transmission_time': float
    }
}
```

**重建流输出**：
```python
{
    'reconstructed_frame': np.ndarray,  # (H, W, 3), uint8
    'metrics': {
        'psnr': float,
        'ssim': float
    },
    'frame_id': int
}
```

### 6.2 接口定义

**数据采集流接口**：
```python
class DataAcquisitionPipeline:
    def __init__(self, data_path, gaze_mode='random'):
        """初始化数据采集流"""
        pass
    
    def process_frame(self, frame_id) -> dict:
        """处理单帧，返回帧数据和元数据"""
        pass
    
    def run(self, output_queue, num_frames=None):
        """运行采集流，输出到队列"""
        pass
```

**传输流接口**：
```python
class TransmissionPipeline:
    def __init__(self, bandwidth_mbps=10, compression_quality=80):
        """初始化传输流"""
        pass
    
    def compress_frame(self, frame, metadata) -> dict:
        """压缩帧，返回压缩数据和传输信息"""
        pass
    
    def run(self, input_queue, output_queue):
        """运行传输流，从输入队列读取，输出到输出队列"""
        pass
```

**重建流接口**：
```python
class ReconstructionPipeline:
    def __init__(self, sr_model_path, flow_model_path):
        """初始化重建流"""
        pass
    
    def reconstruct_frame(self, compressed_data, metadata) -> dict:
        """重建单帧，返回重建结果和评估指标"""
        pass
    
    def run(self, input_queue, output_callback=None):
        """运行重建流，从输入队列读取，通过回调输出结果"""
        pass
```

---

## 7. 实现要点与技巧

### 7.1 数据采集流要点

**Sintel数据加载**：
- 使用现有的`sintel_io.py`读取flow和depth
- 按场景组织，保持帧序列连续性
- 缓存机制：避免重复读取

**注视点渲染**：
- 区域划分使用欧氏距离
- 边界平滑：使用高斯模糊或线性插值
- 性能优化：使用NumPy向量化操作

**内存管理**：
- 及时释放不需要的帧数据
- 使用生成器模式，避免一次性加载所有帧

### 7.2 传输流要点

**压缩策略**：
- ROI区域高质量，边缘区域低质量
- 或者全图统一质量，简单但不够精细
- JPEG质量参数：50-95范围

**带宽模拟**：
- 传输时间 = 数据大小 / 带宽
- 添加随机抖动（±10%）
- 支持可变带宽模拟

**队列管理**：
- 使用有界队列，避免内存溢出
- 队列满时阻塞生产者
- 队列空时阻塞消费者

### 7.3 重建流要点

**模型加载**：
- 预加载模型，避免每次重新加载
- 模型放到GPU（如果可用）
- 使用`torch.no_grad()`节省内存

**超分辨率重建**：
- 只对低分辨率区域重建，不要全图
- 批处理：一次处理多个区域块
- 输入归一化：确保像素值在[0, 1]

**时域融合**：
- RAFT光流估计：只在需要时计算
- 历史帧缓存：只保留最近5帧
- 重投影误差：用于调整融合权重

**性能优化**：
- 异步处理：接收和处理分离
- GPU加速：使用CUDA
- 模型量化：INT8量化加速（可选）

### 7.4 集成要点

**多进程/多线程**：
- 三个流可以运行在不同线程/进程
- 使用队列进行线程间通信
- 注意GIL限制：CPU密集型任务用多进程

**错误处理**：
- 每个流都有独立的错误处理
- 全局异常捕获：避免整个系统崩溃
- 日志记录：方便调试

**性能监控**：
- 使用`time.time()`测量处理时间
- 使用`psutil`监控内存和CPU
- 使用`nvidia-smi`监控GPU（如果可用）

---

## 8. 性能优化策略

### 8.1 数据采集流优化

- **缓存机制**：缓存已读取的帧，避免重复I/O
- **批量加载**：一次加载多帧，减少文件操作
- **向量化操作**：使用NumPy向量化，避免Python循环

### 8.2 传输流优化

- **异步压缩**：使用线程池并行压缩多帧
- **压缩参数调优**：根据区域重要性调整质量
- **队列大小**：合理设置队列大小，平衡内存和延迟

### 8.3 重建流优化

- **模型优化**：
  - 使用更轻量的模型（EDSR代替ESRGAN）
  - 模型量化（INT8）
  - TensorRT加速（可选）
  
- **批处理**：
  - 一次处理多个区域块
  - 减少GPU内存传输次数
  
- **缓存机制**：
  - 缓存历史帧，避免重复计算
  - 缓存光流结果，中间帧复用

### 8.4 系统级优化

- **多进程并行**：三个流运行在不同进程
- **GPU利用率**：确保GPU充分利用，避免空闲
- **内存管理**：及时释放不需要的数据
- **I/O优化**：使用SSD存储，减少读取延迟

---

## 9. 调试与验证

### 9.1 单元测试

**数据采集流测试**：
- 测试Sintel数据加载是否正确
- 测试注视点渲染区域划分是否正确
- 测试元数据生成是否完整

**传输流测试**：
- 测试压缩质量是否合理
- 测试带宽模拟是否准确
- 测试数据包封装/解析是否正确

**重建流测试**：
- 测试模型加载是否成功
- 测试超分辨率重建是否正常
- 测试时域融合是否正确

### 9.2 集成测试

- **端到端测试**：三个流串联运行，验证完整流程
- **性能测试**：测量帧率、延迟、内存使用
- **质量测试**：计算PSNR、SSIM，验证重建质量

### 9.3 可视化调试

**中间结果可视化**：
- 可视化注视点位置和区域划分
- 可视化压缩前后的图像
- 可视化重建前后的对比
- 可视化光流场

**性能可视化**：
- 绘制帧率曲线
- 绘制延迟分布
- 绘制内存使用曲线

### 9.4 验证检查清单

**功能验证**：
- [ ] 数据采集流能正确读取Sintel数据
- [ ] 注视点渲染能正确生成多分辨率帧
- [ ] 传输流能正确压缩和模拟传输
- [ ] 重建流能正确重建和融合
- [ ] 端到端流程能完整运行

**性能验证**：
- [ ] 帧率 > 10 fps（至少）
- [ ] 端到端延迟 < 500ms
- [ ] 内存使用 < 8GB
- [ ] GPU利用率 > 50%（如果有GPU）

**质量验证**：
- [ ] PSNR > 25 dB（重建区域）
- [ ] SSIM > 0.80（重建区域）
- [ ] 视觉质量可接受（主观评估）

---

## 10. 项目结构

### 10.1 目录结构

```
FoveaFlow/
├── BLUEPRINT_V2.md              # 本文档（新蓝图）
├── README.md                     # 项目说明
├── requirements.txt              # Python依赖
├── data/
│   └── Sintel/                   # Sintel数据集
│       ├── training/
│       └── test/
├── src/                          # 源代码（新建）
│   ├── data_acquisition/         # 数据采集流
│   │   ├── loaders/
│   │   │   └── sintel_loader.py
│   │   ├── processors/
│   │   │   └── foveation_processor.py
│   │   ├── generators/
│   │   │   └── gaze_generator.py
│   │   └── pipeline.py
│   ├── transmission/             # 传输流
│   │   ├── processors/
│   │   │   └── image_compressor.py
│   │   ├── simulators/
│   │   │   └── bandwidth_simulator.py
│   │   ├── packet/
│   │   │   └── packet_builder.py
│   │   └── pipeline.py
│   ├── reconstruction/           # 重建流
│   │   ├── processors/
│   │   │   ├── data_receiver.py
│   │   │   └── region_segmenter.py
│   │   ├── models/
│   │   │   ├── super_resolution.py
│   │   │   └── optical_flow.py
│   │   ├── fusion/
│   │   │   └── temporal_fusion.py
│   │   ├── utils/
│   │   │   └── metrics.py
│   │   └── pipeline.py
│   └── utils/                    # 共享工具
│       ├── visualization.py
│       └── config.py
├── checkpoints/                   # 模型检查点
│   ├── esrgan/
│   └── raft/
├── experiments/                  # 实验脚本
│   ├── run_pipeline.py           # 运行完整流程
│   └── evaluate.py               # 评估脚本
└── results/                      # 结果输出
    ├── reconstructed/
    └── metrics/
```

### 10.2 配置文件

创建`src/utils/config.py`统一管理配置：

```python
# 数据采集流配置
DATA_ACQUISITION = {
    'data_path': './data/Sintel/training',
    'gaze_mode': 'random',  # 'random', 'fixed', 'trajectory'
    'roi_radius': 0.15,
    'mid_radius': 0.4,
    'roi_scale': 1.0,
    'mid_scale': 0.5,
    'edge_scale': 0.25
}

# 传输流配置
TRANSMISSION = {
    'bandwidth_mbps': 10,
    'compression_quality_roi': 95,
    'compression_quality_mid': 80,
    'compression_quality_edge': 60,
    'queue_size': 10
}

# 重建流配置
RECONSTRUCTION = {
    'sr_model_path': './checkpoints/esrgan/RRDB_ESRGAN_x4.pth',
    'flow_model_path': './checkpoints/raft/raft-things.pth',
    'cache_size': 5,
    'fusion_alpha': 0.7
}
```

---

## 11. 快速开始

### 11.1 环境准备

```bash
# 创建虚拟环境
conda create -n foveaflow python=3.8
conda activate foveaflow

# 安装依赖
pip install -r requirements.txt

# 下载预训练模型
# ESRGAN: 放到 checkpoints/esrgan/
# RAFT: 放到 checkpoints/raft/
```

### 11.2 运行流程

```bash
# 运行完整三流流程
python experiments/run_pipeline.py \
    --data_path ./data/Sintel/training \
    --num_frames 100 \
    --output_dir ./results

# 评估结果
python experiments/evaluate.py \
    --results_dir ./results \
    --gt_path ./data/Sintel/training/final
```

### 11.3 开发顺序建议

1. **Phase 1: 数据采集流**
   - 实现Sintel数据加载
   - 实现注视点渲染
   - 测试单帧处理

2. **Phase 2: 传输流**
   - 实现图像压缩
   - 实现带宽模拟
   - 测试压缩和传输

3. **Phase 3: 重建流**
   - 实现超分辨率重建
   - 实现时域融合
   - 测试重建质量

4. **Phase 4: 集成**
   - 三流串联运行
   - 性能优化
   - 质量评估

---

## 12. 参考文献

1. **MPI-Sintel Dataset**
   - Butler et al., "A naturalistic open source movie for optical flow evaluation", ECCV 2012
   - 数据集：http://sintel.is.tue.mpg.de

2. **ESRGAN**
   - Wang et al., "ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks", ECCV 2018
   - 代码：https://github.com/xinntao/ESRGAN

3. **RAFT**
   - Teed & Deng, "RAFT: Recurrent All-Pairs Field Transforms for Optical Flow", ECCV 2020
   - 代码：https://github.com/princeton-vl/RAFT

4. **Foveated Rendering**
   - Patney et al., "Towards Foveated Rendering for Gaze-Tracked Virtual Reality", SIGGRAPH 2016

---

**最后更新**：2024  
**版本**：v2.0 三流架构版

---

*本蓝图专注于基于Sintel数据集的三流架构实现。代码实现请参考`src/`目录下的具体文件。*





