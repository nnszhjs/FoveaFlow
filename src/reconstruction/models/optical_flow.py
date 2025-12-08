"""
光流模型封装
封装RAFT模型，提供光流估计接口
"""

import torch
import numpy as np
import cv2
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
        try:
            from raft import RAFT
            model = RAFT()
            state = torch.load(self.model_path, map_location=self.device)
            if "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state, strict=False)
            model.to(self.device)
            model.eval()
            self.model = model
        except Exception:
            # 加载失败则保持None，后续使用OpenCV光流占位
            self.model = None
    
    def estimate_flow(self, img1: np.ndarray, img2: np.ndarray) -> np.ndarray:
        """
        估计光流
        
        Args:
            img1: 第一帧 (H, W, 3), uint8
            img2: 第二帧 (H, W, 3), uint8
            
        Returns:
            光流场 (H, W, 2), float32
        """
        if self.model is None:
            # 回退：OpenCV Farneback（仅供占位）
            gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
            gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)
            flow = cv2.calcOpticalFlowFarneback(
                gray1, gray2, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            return flow.astype(np.float32)

        # 归一化并转Tensor
        im1 = torch.from_numpy(img1.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(self.device)
        im2 = torch.from_numpy(img2.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.no_grad():
            flow_low, flow_up = self.model(im1, im2, iters=20, test_mode=True)
        flow = flow_up[0].permute(1, 2, 0).cpu().numpy()
        return flow.astype(np.float32)




