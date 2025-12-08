"""
带宽模拟器
模拟固定带宽下的传输速率和延迟
"""

import numpy as np
from typing import Optional


class BandwidthSimulator:
    """带宽模拟器"""
    
    def __init__(self, bandwidth_mbps: float, jitter: float = 0.1,
                 packet_loss_rate: float = 0.0):
        """
        初始化模拟器
        
        Args:
            bandwidth_mbps: 带宽（Mbps）
            jitter: 传输时间抖动（±百分比，如0.1表示±10%）
            packet_loss_rate: 丢包率 (0.0-1.0)
        """
        self.bandwidth_mbps = bandwidth_mbps
        self.bandwidth_bytes_per_sec = bandwidth_mbps * 1e6 / 8  # 转换为字节/秒
        self.jitter = jitter
        self.packet_loss_rate = packet_loss_rate
    
    def calculate_transmission_time(self, data_size_bytes: int) -> float:
        """
        计算传输时间
        
        Args:
            data_size_bytes: 数据大小（字节）
            
        Returns:
            传输时间（秒）
        """
        # TODO: 实现传输时间计算
        # 1. 基础时间 = 数据大小 / 带宽
        # 2. 添加随机抖动
        # 3. 返回结果
        pass
    
    def simulate_packet_loss(self) -> bool:
        """
        模拟丢包
        
        Returns:
            True表示丢包，False表示正常传输
        """
        # TODO: 根据packet_loss_rate随机决定是否丢包
        pass




