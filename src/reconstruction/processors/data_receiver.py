"""
数据接收器
从传输流接收数据包，解码为图像和元数据
支持区域数据和光流数据
"""

import cv2
import numpy as np
import json
import io
from typing import Dict, Tuple, Optional, Set

from src.transmission.packet.packet_builder import PacketBuilder


class DataReceiver:
    """数据接收器 - 支持区域数据和光流数据"""
    
    def __init__(self, required_data_types: Optional[Set[str]] = None):
        """
        初始化数据接收器
        
        Args:
            required_data_types: 需要接收的数据类型集合，如 {'roi', 'mid', 'edge', 'flow'}
        """
        self.packet_builder = PacketBuilder()
        self.required_data_types = required_data_types or {'roi', 'mid', 'edge', 'flow'}
        self.av_available = True
        try:
            import av  # noqa
        except Exception:
            self.av_available = False

    def receive(self, packet: bytes) -> Optional[Dict]:
        """
        接收并解码数据包（新版接口，支持区域数据）
        
        Args:
            packet: 数据包字节流
            
        Returns:
            包含区域数据、光流和元数据的字典，如果解码失败则返回None
            {
                'regions': {'roi': np.ndarray, 'mid': np.ndarray, 'edge': np.ndarray},
                'masks': {'roi': np.ndarray, 'mid': np.ndarray, 'edge': np.ndarray},
                'flow': np.ndarray or None,
                'metadata': Dict
            }
        """
        try:
            # 尝试解析新版区域数据包
            parsed = self.packet_builder.parse_regions(packet)
            compressed_regions = parsed['compressed_regions']
            flow = parsed.get('flow')
            metadata = parsed['metadata']
            
            # 解码各个区域
            regions = {}
            masks = {}
            
            for region_name in ['roi', 'mid', 'edge']:
                if region_name in compressed_regions:
                    region_bytes = compressed_regions[region_name]
                    decoded = self.decode_image(region_bytes)
                    if decoded is not None:
                        regions[region_name] = decoded
                    
                    # 获取掩码
                    mask_key = f'{region_name}_mask'
                    if mask_key in compressed_regions:
                        masks[region_name] = compressed_regions[mask_key]
            
            return {
                'regions': regions,
                'masks': masks,
                'flow': flow,
                'metadata': metadata
            }
        except Exception:
            # 回退到旧版格式
            try:
                metadata, img_bytes = self.packet_builder.parse(packet)
                codec = metadata.get("codec", "jpeg")
                frame = self.decode_image(img_bytes, codec=codec)
                if frame is None:
                    return None
                return {
                    'regions': {'full': frame},
                    'masks': {},
                    'flow': None,
                    'metadata': metadata
                }
            except Exception:
                return None
    
    def decode_image(self, compressed_data: bytes, codec: str = "jpeg") -> Optional[np.ndarray]:
        """
        解码JPEG图像
        
        Args:
            compressed_data: JPEG字节流
            codec: 编码格式
            
        Returns:
            解码后的图像 (H, W, 3), uint8，如果解码失败则返回None
        """
        if codec.startswith("h264") and self.av_available:
            try:
                import av  # type: ignore
                # 使用 BytesIO 包装原始 Annex-B 流，避免被当作文件路径
                container = av.open(io.BytesIO(compressed_data), format="h264", mode='r')
                for frame in container.decode(video=0):
                    img = frame.to_rgb().to_ndarray()
                    container.close()
                    return img
                container.close()
            except Exception:
                # 回退 JPEG
                pass
        # JPEG 解码
        arr = np.frombuffer(compressed_data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)




