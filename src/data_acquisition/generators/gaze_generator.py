"""
注视点轨迹生成器
生成或加载注视点位置序列
"""

import numpy as np
from typing import Tuple, Optional


class GazeGenerator:
    """注视点生成器"""
    
    def __init__(self, mode: str = 'random', **kwargs):
        """
        初始化生成器
        
        Args:
            mode: 生成模式 ('random', 'fixed', 'trajectory')
            **kwargs: 其他参数
                - fixed_gaze: (x, y) 固定注视点位置（fixed模式）
                - trajectory_file: 轨迹文件路径（trajectory模式）
        """
        self.mode = mode
        self.kwargs = kwargs
        
        if mode == 'fixed':
            self.fixed_gaze = kwargs.get('fixed_gaze', (0.5, 0.5))
        elif mode == 'trajectory':
            self.trajectory = self._load_trajectory(kwargs.get('trajectory_file'))
        elif mode == 'random':
            # 随机模式，每帧生成
            pass
        else:
            raise ValueError(f"未知的注视点模式: {mode}")
    
    def generate(self, frame_id: int) -> Tuple[float, float]:
        """
        生成注视点位置
        
        Args:
            frame_id: 帧序号
            
        Returns:
            (gaze_x, gaze_y) 归一化坐标 (0-1)
        """
        # TODO: 根据模式生成注视点
        # random: 随机生成
        # fixed: 返回固定位置
        # trajectory: 从轨迹文件读取
        pass
    
    def _load_trajectory(self, trajectory_file: Optional[str]) -> np.ndarray:
        """加载轨迹文件"""
        # TODO: 从文件加载轨迹数据
        pass




