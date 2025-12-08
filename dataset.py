import os
import glob
import torch
import numpy as np
import cv2
import kornia
from torch.utils.data import Dataset
from sintel_io import read_flow, read_depth # 导入刚才写的工具

class SintelStreamingDataset(Dataset):
    def __init__(self, root_dir, mode='train'):
        """
        root_dir: 指向 'MPI-Sintel-complete/training'
        """
        self.root_dir = root_dir
        
        # 1. 收集所有图片的路径
        # Sintel 结构是: training/clean/场景名/frame_XXXX.png
        self.clean_paths = sorted(glob.glob(os.path.join(root_dir, 'clean', '*', '*.png')))
        
        # 2. 检查数据是否找到
        if len(self.clean_paths) == 0:
            raise ValueError(f"在 {root_dir} 下没找到数据，请检查路径！")
        print(f"已加载 {len(self.clean_paths)} 帧数据")

    def __len__(self):
        return len(self.clean_paths)

    def __getitem__(self, idx):
        # --- A. 获取文件路径 ---
        clean_path = self.clean_paths[idx]
        
        # 通过字符串替换找到对应的 Flow 和 Depth 路径
        # clean/alley_1/frame_0001.png -> flow/alley_1/frame_0001.flo
        # 注意：Flow 也是 .flo 格式，Depth 是 .dpt 格式
        flow_path = clean_path.replace('clean', 'flow').replace('.png', '.flo')
        depth_path = clean_path.replace('clean', 'depth').replace('.png', '.dpt')
        gt_path = clean_path.replace('clean', 'final') # GT 是带特效的图

        # --- B. 读取数据 ---
        
        # 1. RGB (H, W, 3)
        img = cv2.imread(clean_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(img / 255.0).permute(2, 0, 1).float() # [3, H, W]
        
        # GT (Target)
        gt = cv2.imread(gt_path)
        gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
        gt_tensor = torch.from_numpy(gt / 255.0).permute(2, 0, 1).float()

        # 2. Flow (H, W, 2)
        if os.path.exists(flow_path):
            flow = read_flow(flow_path) # 返回 Numpy
            flow_tensor = torch.from_numpy(flow).permute(2, 0, 1).float() # [2, H, W]
        else:
            # 第一帧可能没有光流，给个 0
            flow_tensor = torch.zeros(2, img_tensor.shape[1], img_tensor.shape[2])

        # 3. Depth (H, W)
        if os.path.exists(depth_path):
            depth = read_depth(depth_path)
            # Sintel 深度值很大，建议归一化一下方便网络训练 (比如除以 50)
            depth_tensor = torch.from_numpy(depth).unsqueeze(0).float() # [1, H, W]
        else:
            depth_tensor = torch.zeros(1, img_tensor.shape[1], img_tensor.shape[2])

        # --- C. 实时计算法线 (Normal) ---
        # 利用 Kornia 从深度图生成法线 [1, 3, H, W]
        # 注意：这里需要一个假的内参矩阵，或者直接用 spatial_gradient 近似
        normal_tensor = kornia.filters.spatial_gradient(depth_tensor.unsqueeze(0)) # 梯度近似
        # 简单拼凑梯度作为法线 (dx, dy, 1)
        dx = normal_tensor[:, 0, 0, :, :]
        dy = normal_tensor[:, 0, 1, :, :]
        normal_map = torch.stack((-dx, -dy, torch.ones_like(dx)), dim=1)
        normal_map = torch.nn.functional.normalize(normal_map, dim=1).squeeze(0) # [3, H, W]

        # --- D. 返回大礼包 ---
        return {
            'input_rgb': img_tensor,     # 你的输入 (Clean Pass)
            'gt_rgb': gt_tensor,         # 你的真值 (Final Pass)
            'motion_vector': flow_tensor,# 运动矢量
            'depth': depth_tensor,       # 深度
            'normal': normal_map,        # 算出来的法线
            'path': clean_path           # 方便调试
        }