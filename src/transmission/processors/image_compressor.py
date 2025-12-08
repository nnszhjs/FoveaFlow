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
        if not self.use_region_compression:
            # 简单模式：整图统一质量压缩（使用ROI质量作为全局质量）
            return self._compress_region(frame, self.quality_roi)

        # 分区域压缩思路：
        # 1) 这里简单实现为“整图压缩但质量按注视点距离线性衰减”，
        #    因为标准JPEG无法直接对不同区域设置不同质量。
        # 2) 我们先按三种质量生成三份JPEG，再解码并用掩码混合。
        gaze_x = metadata.get("gaze_x", 0.5)
        gaze_y = metadata.get("gaze_y", 0.5)
        h, w, _ = frame.shape

        # 构建掩码
        xs = np.linspace(0, 1, w, endpoint=False)
        ys = np.linspace(0, 1, h, endpoint=False)
        grid_x, grid_y = np.meshgrid(xs, ys)
        dist = np.sqrt((grid_x - gaze_x) ** 2 + (grid_y - gaze_y) ** 2)

        roi_mask = (dist <= 0.15).astype(np.float32)
        mid_mask = ((dist > 0.15) & (dist <= 0.4)).astype(np.float32)
        edge_mask = (dist > 0.4).astype(np.float32)
        total = roi_mask + mid_mask + edge_mask + 1e-6
        roi_mask /= total
        mid_mask /= total
        edge_mask /= total

        # 生成三份压缩后再解码的图像
        roi_dec = self._decode(self._compress_region(frame, self.quality_roi), h, w)
        mid_dec = self._decode(self._compress_region(frame, self.quality_mid), h, w)
        edge_dec = self._decode(self._compress_region(frame, self.quality_edge), h, w)

        blended = (
            roi_dec.astype(np.float32) * roi_mask[..., None] +
            mid_dec.astype(np.float32) * mid_mask[..., None] +
            edge_dec.astype(np.float32) * edge_mask[..., None]
        )
        blended = np.clip(blended, 0, 255).astype(np.uint8)
        return self._compress_region(blended, self.quality_roi)
    
    def _compress_region(self, region: np.ndarray, quality: int) -> bytes:
        """压缩单个区域"""
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        success, buf = cv2.imencode('.jpg', cv2.cvtColor(region, cv2.COLOR_RGB2BGR), encode_param)
        if not success:
            raise RuntimeError("JPEG 编码失败")
        return buf.tobytes()

    def _decode(self, data: bytes, h: int, w: int) -> np.ndarray:
        """辅助：JPEG 字节流解码为 RGB 图像"""
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.shape[0] != h or img.shape[1] != w:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
        return img




