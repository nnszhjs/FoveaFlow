"""
图像压缩器
对不同区域使用不同质量参数进行JPEG压缩
"""

import numpy as np
import cv2
from typing import Dict, Tuple


class ImageCompressor:
    """图像压缩器"""
    
    def __init__(self, quality_roi: int = 95, quality_mid: int = 80, 
                 quality_edge: int = 60, use_region_compression: bool = True):
        """
        初始化压缩器
        
        Args:
            quality_roi: ROI区域压缩质量 (0-100)
            quality_mid: 中间区域压缩质量 (0-100)
            quality_edge: 边缘区域压缩质量 (0-100)
            use_region_compression: 是否使用分区域压缩
        """
        self.quality_roi = quality_roi
        self.quality_mid = quality_mid
        self.quality_edge = quality_edge
        self.use_region_compression = use_region_compression
    
    def compress(self, frame: np.ndarray, metadata: Dict) -> bytes:
        """
        压缩图像
        
        Args:
            frame: 输入帧 (H, W, 3), uint8
            metadata: 元数据（包含注视点位置）
            
        Returns:
            JPEG压缩后的字节流
        """
        # TODO: 实现压缩逻辑
        # 如果use_region_compression=True:
        #   1. 根据注视点位置分割区域
        #   2. 对不同区域使用不同质量压缩
        #   3. 合并压缩结果
        # 否则:
        #   1. 全图统一质量压缩
        pass
    
    def _compress_region(self, region: np.ndarray, quality: int) -> bytes:
        """压缩单个区域"""
        # TODO: 使用cv2.imencode压缩
        pass




