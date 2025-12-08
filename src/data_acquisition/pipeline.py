"""
数据采集流主流程
从Sintel数据集读取数据，应用注视点渲染，生成多分辨率帧序列
"""

import os
import queue
from typing import Dict, Optional
import numpy as np

from .loaders.sintel_loader import SintelLoader
from .processors.foveation_processor import FoveationProcessor
from .generators.gaze_generator import GazeGenerator


class DataAcquisitionPipeline:
    """数据采集流管道"""
    
    def __init__(self, data_path: str, gaze_mode: str = 'random', 
                 scene: Optional[str] = None, scenes: Optional[list] = None,
                 gaze_seed: Optional[int] = None, **kwargs):
        """
        初始化数据采集流
        
        Args:
            data_path: Sintel数据集路径
            gaze_mode: 注视点生成模式 ('random', 'fixed', 'trajectory')
            scene: 单个场景名（向后兼容）
            scenes: 多个场景名列表（优先于scene）
            **kwargs: 其他配置参数
        """
        self.data_path = data_path
        self.gaze_mode = gaze_mode
        
        # 初始化组件
        self.loader = SintelLoader(data_path, scene=scene, scenes=scenes)
        self.foveation_processor = FoveationProcessor(**kwargs)
        self.gaze_generator = GazeGenerator(mode=gaze_mode, seed=gaze_seed, **kwargs)
        
        self.frame_count = 0
    
    def process_frame(self, frame_id: int) -> Optional[Dict]:
        """
        处理单帧
        
        Args:
            frame_id: 帧序号
            
        Returns:
            包含帧数据和元数据的字典，如果帧不存在则返回None
        """
        raw = self.loader.load_frame(frame_id)
        if raw is None:
            return None

        # 生成注视点
        gaze_x, gaze_y = self.gaze_generator.generate(frame_id, frame=raw["clean"], flow=raw.get("flow"))

        # 注视点渲染（多分辨率）
        foveated = self.foveation_processor.process(raw["clean"], gaze_x, gaze_y)

        orig_name = os.path.basename(raw["path"])  # 如 frame_0001.png
        metadata = {
            "frame_id": frame_id,
            "gaze_x": float(gaze_x),
            "gaze_y": float(gaze_y),
            "scene": raw["scene"],
            "timestamp": frame_id / 30.0,  # 默认以30fps估计时间戳
            "orig_name": orig_name,
            "clean_path": raw["path"],
        }

        return {
            "frame": foveated,
            "gt": raw["final"],
            "flow": raw["flow"],
            "depth": raw["depth"],
            "metadata": metadata
        }
    
    def run(self, output_queue: queue.Queue, num_frames: Optional[int] = None):
        """
        运行采集流，输出到队列
        
        Args:
            output_queue: 输出队列
            num_frames: 处理的帧数，None表示处理所有帧
        """
        total = num_frames if num_frames is not None else len(self.loader)
        for fid in range(total):
            item = self.process_frame(fid)
            if item is None:
                continue
            output_queue.put(item)
        # 结束标记
        output_queue.put(None)




