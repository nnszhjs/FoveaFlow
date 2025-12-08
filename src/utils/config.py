"""
配置文件：统一管理三个流的配置参数
"""

# 数据采集流配置
DATA_ACQUISITION = {
    'data_path': './data/Sintel/training',
    'gaze_mode': 'random',  # 'random', 'fixed', 'trajectory'
    'gaze_trajectory_file': None,  # 如果使用trajectory模式，指定文件路径
    'roi_radius': 0.1,  # ROI区域半径（归一化）
    'mid_radius': 0.2,   # 中间区域半径（归一化）
    'roi_scale': 1.0,    # ROI区域分辨率缩放
    'mid_scale': 0.8,    # 中间区域分辨率缩放
    'edge_scale': 0.5,  # 边缘区域分辨率缩放
    'boundary_smooth': True,  # 是否使用边界平滑
}

# 传输流配置
TRANSMISSION = {
    'bandwidth_mbps': 10,  # 带宽（Mbps）
    'fps': 10,  # 发送帧率（用于带宽计算）
    'codec': 'h264',  # 'h264' 或 'jpeg'
    'compression_quality_roi': 95,  # ROI区域压缩质量
    'compression_quality_mid': 80,  # 中间区域压缩质量
    'compression_quality_edge': 60,  # 边缘区域压缩质量
    'queue_size': 10,  # 队列大小
    'packet_loss_rate': 0.0,  # 丢包率（0.0-1.0）
    'jitter': 0.1,  # 传输时间抖动（±10%）
}

# 重建流配置
RECONSTRUCTION = {
    'sr_model_path': './checkpoints/esrgan/RRDB_ESRGAN_x4.pth',
    'flow_model_path': './checkpoints/raft/raft-things.pth',
    'cache_size': 5,  # 历史帧缓存大小
    'fusion_alpha': 0.7,  # 时域融合权重
    'use_gpu': True,  # 是否使用GPU
    'batch_size': 4,  # 批处理大小
}

# 训练配置
TRAINING = {
    'batch_size': 4,  # 批大小
    'learning_rate': 1e-4,  # 学习率
    'epochs': 50,  # 训练轮数
    'val_split': 0.2,  # 验证集比例
    'use_gaze': True,  # 是否使用注视点条件
    'checkpoint_dir': './checkpoints/baseline',  # 检查点目录
}

# 系统配置
SYSTEM = {
    'num_workers': 1,  # 工作线程数
    'log_level': 'INFO',  # 日志级别
    'output_dir': './results',  # 输出目录
    'save_intermediate': False,  # 是否保存中间结果
}




