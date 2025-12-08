"""
Sintel数据集加载器
"""

import os
import glob
import numpy as np
import cv2
from typing import Dict, Optional, Tuple


class SintelLoader:
    """Sintel数据集加载器"""
    
    def __init__(self, data_path: str):
        """
        初始化加载器
        
        Args:
            data_path: Sintel训练集路径（如 './data/Sintel/training'）
        """
        self.data_path = data_path
        self.clean_paths = sorted(glob.glob(os.path.join(data_path, 'clean', '*', '*.png')))
        
        if len(self.clean_paths) == 0:
            raise ValueError(f"在 {data_path} 下没找到数据")
        
        print(f"已加载 {len(self.clean_paths)} 帧数据")
    
    def load_frame(self, frame_id: int) -> Optional[Dict]:
        """
        加载单帧数据
        
        Args:
            frame_id: 帧序号（0-based）
            
        Returns:
            包含RGB、光流、深度等数据的字典，如果帧不存在则返回None
        """
        # TODO: 实现帧加载逻辑
        # 1. 根据frame_id获取文件路径
        # 2. 读取clean和final通道
        # 3. 读取flow和depth（如果存在）
        # 4. 返回数据字典
        pass
    
    def get_scene_name(self, frame_id: int) -> Optional[str]:
        """获取帧所属的场景名称"""
        # TODO: 从文件路径提取场景名称
        pass
    
    def __len__(self) -> int:
        """返回总帧数"""
        return len(self.clean_paths)




