"""
注视点渲染处理器
根据注视点位置，将图像分为不同分辨率的区域
"""

import numpy as np
import cv2
from typing import Tuple, Dict


class FoveationProcessor:
    """注视点渲染处理器"""
    
    def __init__(self, roi_radius: float = 0.15, mid_radius: float = 0.4,
                 roi_scale: float = 1.0, mid_scale: float = 0.5, 
                 edge_scale: float = 0.25, boundary_smooth: bool = True):
        """
        初始化处理器
        
        Args:
            roi_radius: ROI区域半径（归一化坐标）
            mid_radius: 中间区域半径（归一化坐标）
            roi_scale: ROI区域分辨率缩放
            mid_scale: 中间区域分辨率缩放
            edge_scale: 边缘区域分辨率缩放
            boundary_smooth: 是否使用边界平滑
        """
        self.roi_radius = roi_radius
        self.mid_radius = mid_radius
        self.roi_scale = roi_scale
        self.mid_scale = mid_scale
        self.edge_scale = edge_scale
        self.boundary_smooth = boundary_smooth
    
    def process(self, frame: np.ndarray, gaze_x: float, gaze_y: float) -> np.ndarray:
        """
        应用注视点渲染
        
        Args:
            frame: 输入帧 (H, W, 3), uint8
            gaze_x: 注视点X坐标（归一化，0-1）
            gaze_y: 注视点Y坐标（归一化，0-1）
            
        Returns:
            多分辨率帧 (H, W, 3), uint8
        """
        h, w, _ = frame.shape
        masks = self.get_region_mask(h, w, gaze_x, gaze_y)

        # 预先准备不同分辨率的版本
        def resize(img, scale):
            if scale == 1.0:
                return img
            new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
            small = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)

        roi_img = resize(frame, self.roi_scale)
        mid_img = resize(frame, self.mid_scale)
        edge_img = resize(frame, self.edge_scale)

        # 可选平滑：对掩码做高斯模糊，避免硬边界
        if self.boundary_smooth:
            masks_blurred = {}
            for k, m in masks.items():
                masks_blurred[k] = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigmaX=3)
            masks = masks_blurred

        roi_mask = masks["roi"][..., None]
        mid_mask = masks["mid"][..., None]
        edge_mask = masks["edge"][..., None]

        # 按掩码融合
        out = (
            roi_img.astype(np.float32) * roi_mask +
            mid_img.astype(np.float32) * mid_mask +
            edge_img.astype(np.float32) * edge_mask
        )
        out = np.clip(out, 0, 255).astype(np.uint8)
        return out
    
    def get_region_mask(self, height: int, width: int, 
                        gaze_x: float, gaze_y: float) -> Dict[str, np.ndarray]:
        """
        获取区域掩码
        
        Returns:
            包含'roi', 'mid', 'edge'三个掩码的字典
        """
        # 生成归一化坐标网格
        xs = np.linspace(0, 1, width, endpoint=False)
        ys = np.linspace(0, 1, height, endpoint=False)
        grid_x, grid_y = np.meshgrid(xs, ys)

        dist = np.sqrt((grid_x - gaze_x) ** 2 + (grid_y - gaze_y) ** 2)

        roi_mask = (dist <= self.roi_radius).astype(np.float32)
        mid_mask = ((dist > self.roi_radius) & (dist <= self.mid_radius)).astype(np.float32)
        edge_mask = (dist > self.mid_radius).astype(np.float32)

        # 确保掩码总和为1（避免重叠/空洞导致的色偏）
        total = roi_mask + mid_mask + edge_mask + 1e-6
        roi_mask /= total
        mid_mask /= total
        edge_mask /= total

        return {"roi": roi_mask, "mid": mid_mask, "edge": edge_mask}




