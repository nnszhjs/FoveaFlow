"""
传输流主流程
模拟网络传输过程：压缩编码、带宽限制、数据包传输
"""

import json
import queue
from typing import Dict, Optional
from pathlib import Path

from .processors.image_compressor import ImageCompressor
from .processors.video_encoder import VideoEncoder
from .simulators.bandwidth_simulator import BandwidthSimulator
from .packet.packet_builder import PacketBuilder


class TransmissionPipeline:
    """传输流管道"""
    
    def __init__(self, bandwidth_mbps: float = 10,
                 fps: int = 30,
                 codec: str = "h264",
                 bandwidth_log_path: Optional[str] = None,
                 compression_quality_roi: int = 95,
                 compression_quality_mid: int = 80,
                 compression_quality_edge: int = 60,
                 **kwargs):
        """
        初始化传输流
        
        Args:
            bandwidth_mbps: 带宽（Mbps）
            compression_quality_roi: ROI区域压缩质量
            compression_quality_mid: 中间区域压缩质量
            compression_quality_edge: 边缘区域压缩质量
        """
        self.bandwidth_mbps = bandwidth_mbps
        self.fps = fps
        self.codec = codec
        self.bandwidth_log_path = Path(bandwidth_log_path) if bandwidth_log_path else None
        self.bandwidth_records = []
        
        # 初始化组件
        self.compressor = ImageCompressor(
            quality_roi=compression_quality_roi,
            quality_mid=compression_quality_mid,
            quality_edge=compression_quality_edge
        )
        self.video_encoder = VideoEncoder(fps=fps, gop=fps)  # 默认1秒一个GOP
        self.bandwidth_simulator = BandwidthSimulator(bandwidth_mbps, **kwargs)
        self.packet_builder = PacketBuilder()
    
    def compress_frame(self, frame: Dict, metadata: Dict) -> Dict:
        """
        压缩帧
        
        Args:
            frame: 帧数据 (numpy array)
            metadata: 元数据
            
        Returns:
            包含压缩数据和传输信息的字典
        """
        if self.codec == "h264" and self.video_encoder.available():
            compressed = self.video_encoder.encode(frame)
            # 如果编码失败，回退到JPEG
            if compressed is None:
                compressed = self.compressor.compress(frame, metadata)
                used_codec = "jpeg_fallback"
            else:
                used_codec = "h264"
        else:
            compressed = self.compressor.compress(frame, metadata)
            used_codec = "jpeg"

        transmission_time = self.bandwidth_simulator.calculate_transmission_time(len(compressed))
        lost = self.bandwidth_simulator.simulate_packet_loss()

        # 在 metadata 中写入 codec，便于接收侧解码
        meta_with_codec = dict(metadata)
        meta_with_codec["codec"] = used_codec
        packet = self.packet_builder.build(compressed, meta_with_codec)

        # 记录带宽数据（离线统计）
        if not lost:
            bw_inst_mbps = (len(compressed) * 8 * self.fps) / 1e6  # 按30Hz假设瞬时带宽
            self.bandwidth_records.append({
                "frame_id": metadata.get("frame_id", -1),
                "size_bytes": len(compressed),
                "codec": used_codec,
                "bw_inst_mbps": bw_inst_mbps,
                "transmission_time": transmission_time
            })

        return {
            "packet": packet,
            "lost": lost,
            "info": {
                "frame_id": metadata.get("frame_id", -1),
                "compressed_size": len(compressed),
                "transmission_time": transmission_time,
                "codec": used_codec
            },
            "metadata": meta_with_codec
        }
    
    def run(self, input_queue: queue.Queue, output_queue: queue.Queue):
        """
        运行传输流
        
        Args:
            input_queue: 输入队列（来自数据采集流）
            output_queue: 输出队列（发送到重建流）
        """
        while True:
            item = input_queue.get()
            if item is None:
                # 写入带宽日志与平均值
                if self.bandwidth_log_path:
                    self.bandwidth_log_path.parent.mkdir(parents=True, exist_ok=True)
                    avg_bw = 0.0
                    if len(self.bandwidth_records) > 0:
                        total_bytes = sum(r["size_bytes"] for r in self.bandwidth_records)
                        total_time = len(self.bandwidth_records) / float(self.fps)
                        avg_bw = (total_bytes * 8) / total_time / 1e6
                    summary = {"avg_bw_mbps": avg_bw, "fps": self.fps, "bandwidth_mbps": self.bandwidth_mbps}
                    with open(self.bandwidth_log_path, "w") as f:
                        json.dump({"summary": summary, "records": self.bandwidth_records}, f, indent=2)

                # 传递结束标记
                output_queue.put(None)
                break
            frame = item["frame"]
            metadata = item["metadata"]
            result = self.compress_frame(frame, metadata)
            if result["lost"]:
                # 丢包则跳过
                continue
            # 携带gt等信息以便重建评估
            output_queue.put({
                "packet": result["packet"],
                "gt": item.get("gt"),
                "scene": metadata.get("scene"),
                "orig_name": metadata.get("orig_name"),
                "frame_id": metadata.get("frame_id"),
                "metadata": result.get("metadata"),
                "info": result.get("info")
            })




