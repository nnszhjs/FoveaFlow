"""
场景工具函数
用于列出和管理Sintel数据集的场景
"""

from pathlib import Path
from typing import List, Optional


def list_available_scenes(data_path: str) -> List[str]:
    """
    列出可用的场景
    
    Args:
        data_path: Sintel数据集路径（如 ./data/Sintel/training）
        
    Returns:
        场景名称列表
    """
    clean_root = Path(data_path) / "clean"
    if not clean_root.exists():
        return []
    
    scenes = sorted([p.name for p in clean_root.iterdir() if p.is_dir()])
    return scenes


def get_scene_info(data_path: str, scene: Optional[str] = None) -> dict:
    """
    获取场景信息
    
    Args:
        data_path: Sintel数据集路径
        scene: 场景名，None表示所有场景
        
    Returns:
        包含场景信息的字典
    """
    if scene:
        scenes = [scene]
    else:
        scenes = list_available_scenes(data_path)
    
    info = {}
    for scene_name in scenes:
        clean_dir = Path(data_path) / "clean" / scene_name
        if clean_dir.exists():
            frame_count = len(list(clean_dir.glob("*.png")))
            info[scene_name] = {
                "frame_count": frame_count,
                "exists": True
            }
        else:
            info[scene_name] = {
                "frame_count": 0,
                "exists": False
            }
    
    return info


def validate_scenes(data_path: str, scenes: List[str]) -> tuple[List[str], List[str]]:
    """
    验证场景是否存在
    
    Args:
        data_path: Sintel数据集路径
        scenes: 场景名称列表
        
    Returns:
        (有效场景列表, 无效场景列表)
    """
    available_scenes = list_available_scenes(data_path)
    valid = [s for s in scenes if s in available_scenes]
    invalid = [s for s in scenes if s not in available_scenes]
    return valid, invalid


def parse_scene_list(scene_arg: Optional[str]) -> Optional[List[str]]:
    """
    解析场景参数（支持逗号分隔的多个场景）
    
    Args:
        scene_arg: 场景参数，可以是单个场景名或逗号分隔的多个场景
        
    Returns:
        场景列表，如果为None则返回None（表示使用所有场景）
    """
    if scene_arg is None or scene_arg.strip() == "":
        return None
    
    # 支持逗号分隔的多个场景
    scenes = [s.strip() for s in scene_arg.split(",") if s.strip()]
    return scenes if scenes else None

