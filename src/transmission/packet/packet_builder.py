"""
数据包构建器
将压缩后的图像和元数据封装为数据包
"""

import struct
import json
from typing import Dict, Tuple


class PacketBuilder:
    """数据包构建器"""
    
    HEADER_SIZE = 16  # 包头大小（字节）
    
    def build(self, compressed_data: bytes, metadata: Dict) -> bytes:
        """
        构建数据包
        
        数据包格式:
        [Header: 16 bytes]
        - frame_id: uint32 (4 bytes)
        - timestamp: float64 (8 bytes)
        - data_size: uint32 (4 bytes)
        [Payload: variable]
        - image_data: JPEG bytes
        - metadata: JSON bytes
        
        Args:
            compressed_data: 压缩后的图像数据
            metadata: 元数据
            
        Returns:
            完整的数据包（字节流）
        """
        # TODO: 实现数据包构建
        # 1. 序列化元数据为JSON
        # 2. 构建包头
        # 3. 拼接包头和载荷
        # 4. 返回完整数据包
        pass
    
    def parse(self, packet: bytes) -> Tuple[Dict, bytes]:
        """
        解析数据包
        
        Args:
            packet: 数据包字节流
            
        Returns:
            (metadata, compressed_data) 元数据和压缩图像数据
        """
        # TODO: 实现数据包解析
        # 1. 解析包头
        # 2. 提取元数据和图像数据
        # 3. 返回结果
        pass




