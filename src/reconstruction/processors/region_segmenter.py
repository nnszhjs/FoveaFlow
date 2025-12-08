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
        # TODO: 实现区域分割
        # 1. 计算每个像素到注视点的距离
        # 2. 根据距离生成掩码（ROI、中间、边缘）
        # 3. 提取各区域
        # 4. 返回结果
        pass
    
    def get_masks(self, height: int, width: int, 
                  gaze_x: float, gaze_y: float) -> Dict[str, np.ndarray]:
        """获取区域掩码"""
        # TODO: 实现掩码生成
        pass




