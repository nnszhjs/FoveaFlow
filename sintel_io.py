import numpy as np
import os

def read_flow(filename):
    """
    读取 Sintel 的 .flo 光流文件
    返回: np.array, shape (H, W, 2), float32
    """
    with open(filename, 'rb') as f:
        magic = np.fromfile(f, np.float32, count=1)
        if 202021.25 != magic:
            print('Magic number incorrect. Invalid .flo file')
            return None
        
        w = np.fromfile(f, np.int32, count=1)[0]
        h = np.fromfile(f, np.int32, count=1)[0]
        
        data = np.fromfile(f, np.float32, count=2*w*h)
        # Reshape data into 3D array (2, H, W) -> 转置为 (H, W, 2)
        flow = np.reshape(data, (h, w, 2))
        return flow

def read_depth(filename):
    """
    读取 Sintel 的 .dpt 深度文件
    返回: np.array, shape (H, W), float32
    """
    with open(filename, 'rb') as f:
        magic = np.fromfile(f, np.float32, count=1)
        if 202021.25 != magic:
            print('Magic number incorrect. Invalid .dpt file')
            return None
        
        w = np.fromfile(f, np.int32, count=1)[0]
        h = np.fromfile(f, np.int32, count=1)[0]
        
        data = np.fromfile(f, np.float32, count=w*h)
        depth = np.resize(data, (h, w))
        return depth