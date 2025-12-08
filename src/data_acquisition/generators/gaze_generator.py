"""
注视点轨迹生成器
生成或加载注视点位置序列
"""

import os
import numpy as np
from typing import Tuple, Optional, Dict


class GazeGenerator:
    """注视点生成器"""
    
    def __init__(self, mode: str = 'random', seed: Optional[int] = None, **kwargs):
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
        self.rng = np.random.default_rng(seed)
        
        if mode == 'fixed':
            self.fixed_gaze = kwargs.get('fixed_gaze', (0.5, 0.5))
        elif mode == 'trajectory':
            self.trajectory = self._load_trajectory(kwargs.get('trajectory_file'))
        elif mode == 'random':
            # 随机模式，每帧生成
            pass
        elif mode in ('saliency', 'flow'):
            # 需要在generate时传入frame或flow
            pass
        else:
            raise ValueError(f"未知的注视点模式: {mode}")
    
    def generate(self, frame_id: int, frame: Optional[np.ndarray] = None, flow: Optional[np.ndarray] = None) -> Tuple[float, float]:
        """
        生成注视点位置
        
        Args:
            frame_id: 帧序号
            
        Returns:
            (gaze_x, gaze_y) 归一化坐标 (0-1)
        """
        if self.mode == 'fixed':
            return self._clamp(*self.fixed_gaze)
        elif self.mode == 'trajectory':
            if self.trajectory is None or len(self.trajectory) == 0:
                return 0.5, 0.5
            idx = min(frame_id, len(self.trajectory) - 1)
            return self._clamp(*self.trajectory[idx])
        elif self.mode == 'random':
            # 随机生成并做轻微平滑，避免跳变过大
            x = np.clip(self.rng.normal(0.5, 0.15), 0.0, 1.0)
            y = np.clip(self.rng.normal(0.5, 0.15), 0.0, 1.0)
            return self._clamp(x, y)
        elif self.mode == 'saliency':
            # 简易显著性：使用灰度梯度幅值最大的位置
            if frame is None:
                return 0.5, 0.5
            gray = np.mean(frame.astype(np.float32), axis=2)
            gx = np.gradient(gray, axis=1)
            gy = np.gradient(gray, axis=0)
            mag = gx ** 2 + gy ** 2
            idx = np.unravel_index(np.argmax(mag), mag.shape)
            y, x = idx
            h, w = gray.shape
            return self._clamp(x / w, y / h)
        elif self.mode == 'flow':
            # 使用光流幅值最大处
            if flow is None:
                return 0.5, 0.5
            mag = np.sum(flow.astype(np.float32) ** 2, axis=2)
            idx = np.unravel_index(np.argmax(mag), mag.shape)
            y, x = idx
            h, w = mag.shape
            return self._clamp(x / w, y / h)
        else:
            raise ValueError(f"未知的注视点模式: {self.mode}")
    
    def _load_trajectory(self, trajectory_file: Optional[str]) -> np.ndarray:
        """加载轨迹文件"""
        if trajectory_file is None:
            return np.empty((0, 2))
        if not os.path.exists(trajectory_file):
            return np.empty((0, 2))
        try:
            # 期待格式：每行 "x,y" 或以空格分隔
            data = []
            with open(trajectory_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if ',' in line:
                        xs, ys = line.split(',')[:2]
                    else:
                        parts = line.split()
                        if len(parts) < 2:
                            continue
                        xs, ys = parts[:2]
                    data.append((float(xs), float(ys)))
            return np.array(data, dtype=np.float32)
        except Exception:
            return np.empty((0, 2))

    @staticmethod
    def _clamp(x: float, y: float) -> Tuple[float, float]:
        """确保坐标落在[0,1]"""
        return float(np.clip(x, 0.0, 1.0)), float(np.clip(y, 0.0, 1.0))




