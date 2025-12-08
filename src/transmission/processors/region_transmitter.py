"""
区域传输器
按照蓝图实现区域划分传输：ROI、中间、边缘区域分别压缩传输
"""

import numpy as np
import cv2
from typing import Dict, Set, Optional
from .image_compressor import ImageCompressor


class RegionTransmitter:
    """区域传输器 - 将图像划分为ROI、中间、边缘区域分别传输"""
    
    def __init__(self, compressor: ImageCompressor,
                 roi_radius: float = 0.15,
                 mid_radius: float = 0.4,
                 required_data_types: Optional[Set[str]] = None):
        """
        初始化区域传输器
        
        Args:
            compressor: 图像压缩器
            roi_radius: ROI区域半径（归一化）
            mid_radius: 中间区域半径（归一化）
            required_data_types: 需要传输的数据类型集合，如 {'roi', 'mid', 'edge'}
        """
        self.compressor = compressor
        self.roi_radius = roi_radius
        self.mid_radius = mid_radius
        self.required_data_types = required_data_types or {'roi', 'mid', 'edge'}
    
    def compress_regions(self, frame: np.ndarray, metadata: Dict) -> Dict[str, bytes]:
        """
        压缩各个区域
        
        Args:
            frame: 输入帧 (H, W, 3), uint8
            metadata: 元数据（包含注视点位置）
            
        Returns:
            包含各区域压缩数据的字典 {'roi': bytes, 'mid': bytes, 'edge': bytes}
        """
        gaze_x = metadata.get('gaze_x', 0.5)
        gaze_y = metadata.get('gaze_y', 0.5)
        h, w, _ = frame.shape
        
        # 获取区域掩码
        masks = self._get_region_masks(h, w, gaze_x, gaze_y)
        
        compressed_regions = {}
        
        # 压缩各个区域
        if 'roi' in self.required_data_types:
            roi_region = self._extract_region(frame, masks['roi'])
            compressed_regions['roi'] = self._compress_region(
                roi_region, self.compressor.quality_roi
            )
            compressed_regions['roi_mask'] = masks['roi']
        
        if 'mid' in self.required_data_types:
            mid_region = self._extract_region(frame, masks['mid'])
            compressed_regions['mid'] = self._compress_region(
                mid_region, self.compressor.quality_mid
            )
            compressed_regions['mid_mask'] = masks['mid']
        
        if 'edge' in self.required_data_types:
            edge_region = self._extract_region(frame, masks['edge'])
            compressed_regions['edge'] = self._compress_region(
                edge_region, self.compressor.quality_edge
            )
            compressed_regions['edge_mask'] = masks['edge']
        
        return compressed_regions
    
    def _get_region_masks(self, height: int, width: int,
                          gaze_x: float, gaze_y: float) -> Dict[str, np.ndarray]:
        """获取区域掩码"""
        xs = np.linspace(0, 1, width, endpoint=False)
        ys = np.linspace(0, 1, height, endpoint=False)
        grid_x, grid_y = np.meshgrid(xs, ys)
        dist = np.sqrt((grid_x - gaze_x) ** 2 + (grid_y - gaze_y) ** 2)
        
        roi_mask = (dist <= self.roi_radius).astype(np.float32)
        mid_mask = ((dist > self.roi_radius) & (dist <= self.mid_radius)).astype(np.float32)
        edge_mask = (dist > self.mid_radius).astype(np.float32)
        
        # 归一化掩码
        total = roi_mask + mid_mask + edge_mask + 1e-6
        roi_mask /= total
        mid_mask /= total
        edge_mask /= total
        
        return {'roi': roi_mask, 'mid': mid_mask, 'edge': edge_mask}
    
    def _extract_region(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        提取区域（使用掩码）
        
        注意：这里返回完整尺寸的图像，但非区域部分用黑色填充
        实际传输时只传输有效区域可以进一步优化
        """
        mask_3d = mask[..., None]
        region = (frame * mask_3d).astype(np.uint8)
        return region
    
    def _compress_region(self, region: np.ndarray, quality: int) -> bytes:
        """压缩单个区域"""
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        success, buf = cv2.imencode('.jpg', cv2.cvtColor(region, cv2.COLOR_RGB2BGR), encode_param)
        if not success:
            raise RuntimeError("JPEG 编码失败")
        return buf.tobytes()

