"""
光流模型封装
封装RAFT模型，提供光流估计接口
"""

import torch
import numpy as np
from typing import Optional, Tuple


class OpticalFlowModel:
    """光流模型"""
    
    def __init__(self, model_path: str, use_gpu: bool = True):
        """
        初始化模型
        
        Args:
            model_path: RAFT模型权重路径
            use_gpu: 是否使用GPU
        """
        self.model_path = model_path
        self.device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
        self.model = None
        
        # TODO: 加载模型
        # self._load_model()
    
    def _load_model(self):
        """加载RAFT模型"""
        # TODO: 加载RAFT预训练模型
        # 模型放到self.device
        # self.model.eval()
        pass
    
    def estimate_flow(self, img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
        """
        估计光流
        
        Args:
            img1: 第一帧 (H, W, 3), uint8
            img2: 第二帧 (H, W, 3), uint8
            
        Returns:
            光流场 (H, W, 2), float32
        """
        # TODO: 实现光流估计
        # 1. 图像归一化
        # 2. 转换为Tensor
        # 3. RAFT模型推理
        # 4. 转换为numpy数组
        # 5. 返回结果
        pass




