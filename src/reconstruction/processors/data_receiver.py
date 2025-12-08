"""
数据接收器
从传输流接收数据包，解码为图像和元数据
"""

import cv2
import numpy as np
import json
import io
from typing import Dict, Tuple, Optional

from src.transmission.packet.packet_builder import PacketBuilder


class DataReceiver:
    """数据接收器"""
    
    def __init__(self):
        # 复用传输侧的打包/解析逻辑，保持一致
        self.packet_builder = PacketBuilder()
        self.av_available = True
        try:
            import av  # noqa
        except Exception:
            self.av_available = False

    def receive(self, packet: bytes) -> Optional[Tuple[np.ndarray, Dict]]:
        """
        接收并解码数据包
        
        Args:
            packet: 数据包字节流
            
        Returns:
            (frame, metadata) 解码后的帧和元数据，如果解码失败则返回None
        """
        try:
            metadata, img_bytes = self.packet_builder.parse(packet)
            codec = metadata.get("codec", "jpeg")
            frame = self.decode_image(img_bytes, codec=codec)
            if frame is None:
                return None
            return frame, metadata
        except Exception:
            return None
    
    def decode_image(self, compressed_data: bytes, codec: str = "jpeg") -> Optional[np.ndarray]:
        """
        解码JPEG图像
        
        Args:
            compressed_data: JPEG字节流
            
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




