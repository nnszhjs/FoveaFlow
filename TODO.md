# 待办清单（基于三流架构）

按优先级列出仍需完成的实现项，勾选完成后可逐项核对。

## 1) 数据采集流 DataAcquisition
- [x] `src/data_acquisition/loaders/sintel_loader.py`
  - [x] `load_frame`: 按 frame_id 读取 clean/final/flow/depth，返回字典。
  - [x] `get_scene_name`: 从路径提取场景名。
- [x] `src/data_acquisition/generators/gaze_generator.py`
  - [x] `generate`: 随机/固定/轨迹模式输出 (gaze_x, gaze_y)。
  - [x] `_load_trajectory`: 读取轨迹文件。
- [x] `src/data_acquisition/processors/foveation_processor.py`
  - [x] `process`: 距离分区 → 缩放+上采样 → 可选边界平滑。
  - [x] `get_region_mask`: 生成 ROI/MID/EDGE 掩码。
- [x] `src/data_acquisition/pipeline.py`
  - [x] `process_frame`: 读帧 → 生成注视点 → 注视点渲染 → 元数据。
  - [x] `run`: 流式处理写入队列。

## 2) 传输流 Transmission
- [x] `src/transmission/processors/image_compressor.py`
  - [x] `compress`: 分区域或整图 JPEG 压缩。
  - [x] `_compress_region`: `cv2.imencode` 压缩。
- [x] `src/transmission/simulators/bandwidth_simulator.py`
  - [x] `calculate_transmission_time`: 带宽/抖动计算延迟。
  - [x] `simulate_packet_loss`: 按丢包率随机丢包。
- [x] `src/transmission/packet/packet_builder.py`
  - [x] `build`: 包头+JSON元数据封装，拼接载荷。
  - [x] `parse`: 解析包头，分离元数据和图像数据。
- [x] `src/transmission/pipeline.py`
  - [x] `compress_frame`: 压缩→计算传输信息→构包。
  - [x] `run`: 队列消费/生产。

## 3) 重建流 Reconstruction
- [x] `src/reconstruction/processors/data_receiver.py`
  - [x] `receive`: 解析数据包、JPEG解码、元数据解析。
  - [x] `decode_image`: `cv2.imdecode` 解码。
- [x] `src/reconstruction/processors/region_segmenter.py`
  - [x] `segment/get_masks`: 按注视点生成掩码，切出各区域。
- [x] `src/reconstruction/models/super_resolution.py`
  - [x] `_load_model`: 加载 ESRGAN/EDSR，放到 device，eval。
  - [x] `upscale/upscale_batch`: 归一化→推理→反归一化。
- [x] `src/reconstruction/models/optical_flow.py`
  - [x] `_load_model`: 加载 RAFT。
  - [x] `estimate_flow`: 推理输出 (H, W, 2) 光流。
- [x] `src/reconstruction/fusion/temporal_fusion.py`
  - [x] `add_frame`: 管理历史缓存。
  - [x] `reproject`: 用光流重投影前一帧。
  - [x] `fuse`: current 与 reprojected 融合。
- [x] `src/reconstruction/utils/metrics.py`
  - [x] `calculate_psnr/ssim/calculate_metrics`: 用 skimage 或自实现。
- [x] `src/reconstruction/pipeline.py`
  - [x] `reconstruct_frame`: 解码→分区→SR→时域融合→拼图→指标。
  - [x] `run`: 队列消费，回调输出。

## 4) 可视化与工具
- [x] `src/utils/visualization.py`
  - [x] 注视点/区域可视化，光流可视化，指标曲线绘制。

## 5) 实验脚本
- [x] `experiments/run_pipeline.py`
  - [x] 实例化三流，启动线程/进程，保存结果。
- [x] `experiments/evaluate.py`
  - [x] 读取结果与 GT，计算 PSNR/SSIM，生成报告。

## 建议执行顺序
1. 打通最小可运行链路：数据采集流 → 传输流 → 重建流（可先用双三次/简易光流占位）。  
2. 替换/接入深度模型：ESRGAN/EDSR、RAFT。  
3. 完善评估与可视化，最后做性能优化。

