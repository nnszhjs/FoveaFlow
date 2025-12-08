"""
区域分割器
根据注视点位置，分割不同区域
"""

import numpy as np
from typing import Dict, Tuple


class RegionSegmenter:
    """区域分割器"""
    
    def __init__(self, roi_radius: float = 0.15, mid_radius: float = 0.4):
        """
        初始化分割器
        
        Args:
            roi_radius: ROI区域半径（归一化）
            mid_radius: 中间区域半径（归一化）
        """
        self.roi_radius = roi_radius
        self.mid_radius = mid_radius
    
    def segment(self, frame: np.ndarray, gaze_x: float, gaze_y: float) -> Dict:
        """
        分割区域
        
        Args:
            frame: 输入帧 (H, W, 3), uint8
            gaze_x: 注视点X坐标（归一化）
            gaze_y: 注视点Y坐标（归一化）
            
        Returns:
            包含不同区域和掩码的字典
        """
        h, w, _ = frame.shape
        masks = self.get_masks(h, w, gaze_x, gaze_y)
        roi_mask = masks["roi"][..., None]
        mid_mask = masks["mid"][..., None]
        edge_mask = masks["edge"][..., None]

        return {
            "roi": frame,
            "mid": frame,
            "edge": frame,
            "masks": masks,
            # 掩码后续用于融合/重建，区域实际重建由SR决定
            "roi_mask": roi_mask,
            "mid_mask": mid_mask,
            "edge_mask": edge_mask
        }
    
    def get_masks(self, height: int, width: int, 
                  gaze_x: float, gaze_y: float) -> Dict[str, np.ndarray]:
        """获取区域掩码"""
        xs = np.linspace(0, 1, width, endpoint=False)
        ys = np.linspace(0, 1, height, endpoint=False)
        grid_x, grid_y = np.meshgrid(xs, ys)
        dist = np.sqrt((grid_x - gaze_x) ** 2 + (grid_y - gaze_y) ** 2)

        roi_mask = (dist <= self.roi_radius).astype(np.float32)
        mid_mask = ((dist > self.roi_radius) & (dist <= self.mid_radius)).astype(np.float32)
        edge_mask = (dist > self.mid_radius).astype(np.float32)

        total = roi_mask + mid_mask + edge_mask + 1e-6
        roi_mask /= total
        mid_mask /= total
        edge_mask /= total

        return {"roi": roi_mask, "mid": mid_mask, "edge": edge_mask}




