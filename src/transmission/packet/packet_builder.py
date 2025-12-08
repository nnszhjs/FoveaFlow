"""
数据包构建器
将压缩后的图像和元数据封装为数据包
"""

import struct
import json
from typing import Dict, Tuple


class PacketBuilder:
    """数据包构建器"""
    
    # 包头: frame_id(uint32) + timestamp(float64) + data_size(uint32) + meta_size(uint32)
    HEADER_SIZE = 4 + 8 + 4 + 4
    
    def build(self, compressed_data: bytes, metadata: Dict) -> bytes:
        """
        构建数据包
        
        数据包格式:
        [Header: 20 bytes]
        - frame_id: uint32 (4 bytes)
        - timestamp: float64 (8 bytes)
        - data_size: uint32 (4 bytes)  # 图像数据长度
        - meta_size: uint32 (4 bytes)  # 元数据长度
        [Payload: variable]
        - image_data: JPEG bytes
        - metadata: JSON bytes
        
        Args:
            compressed_data: 压缩后的图像数据
            metadata: 元数据
            
        Returns:
            完整的数据包（字节流）
        """
        meta_bytes = json.dumps(metadata).encode('utf-8')
        frame_id = metadata.get("frame_id", 0)
        timestamp = float(metadata.get("timestamp", 0.0))
        data_size = len(compressed_data)
        meta_size = len(meta_bytes)

        header = struct.pack('>IdII', frame_id, timestamp, data_size, meta_size)
        return header + compressed_data + meta_bytes
    
    def parse(self, packet: bytes) -> Tuple[Dict, bytes]:
        """
        解析数据包
        
        Args:
            packet: 数据包字节流
            
        Returns:
            (metadata, compressed_data) 元数据和压缩图像数据
        """
        if len(packet) < self.HEADER_SIZE:
            raise ValueError("数据包长度不足")
        frame_id, timestamp, data_size, meta_size = struct.unpack('>IdII', packet[:self.HEADER_SIZE])
        expected_len = self.HEADER_SIZE + data_size + meta_size
        if len(packet) < expected_len:
            raise ValueError("数据包内容不完整")

        img_bytes = packet[self.HEADER_SIZE:self.HEADER_SIZE + data_size]
        meta_bytes = packet[self.HEADER_SIZE + data_size:self.HEADER_SIZE + data_size + meta_size]
        metadata = json.loads(meta_bytes.decode('utf-8'))
        # 覆盖重要字段，确保一致
        metadata.update({"frame_id": frame_id, "timestamp": timestamp})
        return metadata, img_bytes




