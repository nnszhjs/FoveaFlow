"""
传输流主流程
按照蓝图实现区域划分传输和光流数据传输
"""

import queue
import time
from typing import Dict, Optional, Set
import numpy as np

from .processors.image_compressor import ImageCompressor
from .simulators.bandwidth_simulator import BandwidthSimulator
from .packet.packet_builder import PacketBuilder
from .processors.region_transmitter import RegionTransmitter


class TransmissionPipeline:
    """传输流管道 - 支持区域划分传输和光流传输"""
    
    def __init__(self, bandwidth_mbps: float = 10.0,
                 compression_quality_roi: int = 95,
                 compression_quality_mid: int = 80,
                 compression_quality_edge: int = 60,
                 fps: float = 30.0,
                 codec: str = 'jpeg',
                 bandwidth_log_path: Optional[str] = None,
                 required_data_types: Optional[Set[str]] = None):
        """
        初始化传输流
        
        Args:
            bandwidth_mbps: 带宽（Mbps）
            compression_quality_roi: ROI区域压缩质量
            compression_quality_mid: 中间区域压缩质量
            compression_quality_edge: 边缘区域压缩质量
            fps: 帧率（用于带宽计算）
            codec: 编码格式 ('jpeg' 或 'h264')
            bandwidth_log_path: 带宽日志路径（可选）
            required_data_types: 模型需要的数据类型集合，如 {'roi', 'mid', 'edge', 'flow'}
                                如果为None，则传输所有数据
        """
        self.bandwidth_mbps = bandwidth_mbps
        self.fps = fps
        self.codec = codec
        self.bandwidth_log_path = bandwidth_log_path
        self.required_data_types = required_data_types or {'roi', 'mid', 'edge', 'flow'}
        
        # 初始化组件
        self.compressor = ImageCompressor(
            quality_roi=compression_quality_roi,
            quality_mid=compression_quality_mid,
            quality_edge=compression_quality_edge,
            use_region_compression=False  # 区域压缩由RegionTransmitter处理
        )
        self.bandwidth_simulator = BandwidthSimulator(bandwidth_mbps, fps)
        self.packet_builder = PacketBuilder()
        self.region_transmitter = RegionTransmitter(
            compressor=self.compressor,
            required_data_types=self.required_data_types
        )
        
        self.transmission_log = []
    
    def compress_frame(self, frame: np.ndarray, metadata: Dict) -> Dict:
        """
        压缩帧（区域划分压缩）
        
        Args:
            frame: 输入帧 (H, W, 3), uint8
            metadata: 元数据（包含注视点位置、光流等）
            
        Returns:
            包含压缩数据和传输信息的字典
        """
        # 使用RegionTransmitter进行区域划分压缩
        compressed_regions = self.region_transmitter.compress_regions(frame, metadata)
        
        # 计算总大小
        total_size = sum(len(data) for data in compressed_regions.values() if isinstance(data, bytes))
        
        # 模拟传输时间
        transmission_time = self.bandwidth_simulator.calculate_transmission_time(total_size)
        
        transmission_info = {
            'compressed_size': total_size,
            'transmission_time': transmission_time,
            'bandwidth_used': (total_size * 8) / (transmission_time * 1e6) if transmission_time > 0 else 0
        }
        
        # 记录日志
        log_entry = {
            'frame_id': metadata.get('frame_id', -1),
            **transmission_info
        }
        self.transmission_log.append(log_entry)
        
        return {
            'compressed_regions': compressed_regions,
            'metadata': metadata,
            'transmission_info': transmission_info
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
                # 结束标记
                output_queue.put(None)
                break
            
            frame = item.get('frame')
            metadata = item.get('metadata', {})
            flow = item.get('flow')  # 光流数据
            
            if frame is None:
                continue
            
            # 将光流添加到元数据中（如果存在）
            if flow is not None:
                metadata['has_flow'] = True
            else:
                metadata['has_flow'] = False
            
            # 压缩帧（区域划分）
            compressed_data = self.compress_frame(frame, metadata)
            
            # 构建数据包（包含区域数据和光流）
            packet = self.packet_builder.build_regions(
                compressed_regions=compressed_data['compressed_regions'],
                flow=flow,
                metadata=metadata
            )
            
            # 输出到队列
            output_queue.put({
                'packet': packet,
                'metadata': metadata,
                'transmission_info': compressed_data['transmission_info'],
                'gt': item.get('gt')  # 传递GT用于评估
            })
        
        # 保存带宽日志
        if self.bandwidth_log_path:
            import json
            with open(self.bandwidth_log_path, 'w') as f:
                json.dump(self.transmission_log, f, indent=2)

