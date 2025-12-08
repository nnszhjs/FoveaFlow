"""
Sintel数据集文件格式读取工具
支持读取 .flo (光流) 和 .dpt (深度) 文件
"""

import numpy as np
from typing import Optional


def read_flow(filename: str) -> Optional[np.ndarray]:
    """
    读取 Sintel 的 .flo 光流文件
    
    Args:
        filename: .flo 文件路径
        
    Returns:
        光流数组，shape (H, W, 2), float32，如果读取失败则返回None
    """
    try:
        with open(filename, 'rb') as f:
            magic = np.fromfile(f, np.float32, count=1)
            if 202021.25 != magic:
                print(f'警告: Magic number不正确，无效的.flo文件: {filename}')
                return None
            
            w = np.fromfile(f, np.int32, count=1)[0]
            h = np.fromfile(f, np.int32, count=1)[0]
            
            data = np.fromfile(f, np.float32, count=2 * w * h)
            # Reshape data into 3D array (H, W, 2)
            flow = np.reshape(data, (h, w, 2))
            return flow.astype(np.float32)
    except (IOError, OSError) as e:
        print(f'错误: 无法读取光流文件 {filename}: {e}')
        return None
    except Exception as e:
        print(f'错误: 解析光流文件失败 {filename}: {e}')
        return None


def read_depth(filename: str) -> Optional[np.ndarray]:
    """
    读取 Sintel 的 .dpt 深度文件
    
    Args:
        filename: .dpt 文件路径
        
    Returns:
        深度数组，shape (H, W), float32，如果读取失败则返回None
    """
    try:
        with open(filename, 'rb') as f:
            magic = np.fromfile(f, np.float32, count=1)
            if 202021.25 != magic:
                print(f'警告: Magic number不正确，无效的.dpt文件: {filename}')
                return None
            
            w = np.fromfile(f, np.int32, count=1)[0]
            h = np.fromfile(f, np.int32, count=1)[0]
            
            data = np.fromfile(f, np.float32, count=w * h)
            depth = np.resize(data, (h, w))
            return depth.astype(np.float32)
    except (IOError, OSError) as e:
        print(f'错误: 无法读取深度文件 {filename}: {e}')
        return None
    except Exception as e:
        print(f'错误: 解析深度文件失败 {filename}: {e}')
        return None

