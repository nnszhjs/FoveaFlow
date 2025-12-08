"""
Sintel数据集加载器
"""

import os
import glob
import cv2
from typing import Dict, Optional, Tuple

from sintel_io import read_flow, read_depth


class SintelLoader:
    """Sintel数据集加载器"""
    
    def __init__(self, data_path: str, scene: Optional[str] = None):
        """
        初始化加载器
        
        Args:
            data_path: Sintel训练集路径（如 './data/Sintel/training'）
            scene: 可选，指定场景名，只加载该场景
        """
        self.data_path = data_path
        pattern = os.path.join(data_path, 'clean', scene, '*.png') if scene else os.path.join(data_path, 'clean', '*', '*.png')
        self.clean_paths = sorted(glob.glob(pattern))
        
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
        if frame_id < 0 or frame_id >= len(self.clean_paths):
            return None

        clean_path = self.clean_paths[frame_id]

        # 构造其他通道的路径
        final_path = clean_path.replace(os.sep + "clean" + os.sep, os.sep + "final" + os.sep)
        flow_path = clean_path.replace(os.sep + "clean" + os.sep, os.sep + "flow" + os.sep).replace(".png", ".flo")
        depth_path = clean_path.replace(os.sep + "clean" + os.sep, os.sep + "depth" + os.sep).replace(".png", ".dpt")

        # 读取 clean / final
        clean_img = cv2.imread(clean_path, cv2.IMREAD_COLOR)
        final_img = cv2.imread(final_path, cv2.IMREAD_COLOR) if os.path.exists(final_path) else None

        if clean_img is None:
            return None

        # 转为 RGB
        clean_img = cv2.cvtColor(clean_img, cv2.COLOR_BGR2RGB)
        if final_img is not None:
            final_img = cv2.cvtColor(final_img, cv2.COLOR_BGR2RGB)

        # 读取光流与深度（可能不存在）
        flow = read_flow(flow_path) if os.path.exists(flow_path) else None
        depth = read_depth(depth_path) if os.path.exists(depth_path) else None

        return {
            "clean": clean_img,
            "final": final_img if final_img is not None else clean_img,
            "flow": flow,
            "depth": depth,
            "path": clean_path,
            "scene": self.get_scene_name(frame_id)
        }
    
    def get_scene_name(self, frame_id: int) -> Optional[str]:
        """获取帧所属的场景名称"""
        if frame_id < 0 or frame_id >= len(self.clean_paths):
            return None
        # 路径形如 .../clean/<scene>/frame_XXXX.png
        parts = self.clean_paths[frame_id].split(os.sep)
        try:
            scene_idx = parts.index("clean") + 1
            return parts[scene_idx]
        except ValueError:
            return None
    
    def __len__(self) -> int:
        """返回总帧数"""
        return len(self.clean_paths)




