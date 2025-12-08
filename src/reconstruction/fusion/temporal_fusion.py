"""
时域融合算法
使用光流进行时域重投影和融合
"""

import numpy as np
import cv2
from typing import Optional, Dict, List
from ..models.optical_flow import OpticalFlowModel


class TemporalFusion:
    """时域融合器"""
    
    def __init__(self, cache_size: int = 5, fusion_alpha: float = 0.7):
        """
        初始化融合器
        
        Args:
            cache_size: 历史帧缓存大小
            fusion_alpha: 融合权重（当前帧权重）
        """
        self.cache_size = cache_size
        self.fusion_alpha = fusion_alpha
        self.frame_cache: List[Dict] = []  # 存储历史帧
    
    def add_frame(self, frame: np.ndarray, metadata: Dict):
        """
        添加帧到缓存
        
        Args:
            frame: 当前帧
            metadata: 元数据
        """
        self.frame_cache.append({"frame": frame, "metadata": metadata})
        if len(self.frame_cache) > self.cache_size:
            self.frame_cache.pop(0)
    
    def reproject(self, current_frame: np.ndarray, 
                  flow_model: OpticalFlowModel) -> Optional[np.ndarray]:
        """
        重投影历史帧到当前帧
        
        Args:
            current_frame: 当前帧
            flow_model: 光流模型
            
        Returns:
            重投影后的帧，如果没有历史帧则返回None
        """
        if len(self.frame_cache) < 1:
            return None
        prev = self.frame_cache[-1]["frame"]
        flow = flow_model.estimate_flow(prev, current_frame)
        h, w, _ = current_frame.shape

        # 构建采样网格，用光流将前一帧扭曲到当前帧
        grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = (grid_x + flow[..., 0]).astype(np.float32)
        map_y = (grid_y + flow[..., 1]).astype(np.float32)
        warped = cv2.remap(prev, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return warped
    
    def fuse(self, current_frame: np.ndarray, 
             reprojected_frame: Optional[np.ndarray]) -> np.ndarray:
        """
        融合当前帧和重投影帧
        
        Args:
            current_frame: 当前帧
            reprojected_frame: 重投影帧（可选）
            
        Returns:
            融合后的帧
        """
        if reprojected_frame is None:
            return current_frame
        blended = (
            self.fusion_alpha * current_frame.astype(np.float32) +
            (1.0 - self.fusion_alpha) * reprojected_frame.astype(np.float32)
        )
        return np.clip(blended, 0, 255).astype(np.uint8)




