"""
注视点渲染数据集
从results目录加载训练数据
支持多模态输入：图像 + 注视点 + 光流 + 法线 + 深度
"""

import json
import os
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# 导入sintel_io用于读取光流和深度
from src.utils.sintel_io import read_flow, read_depth


class FoveatedDataset(Dataset):
    """
    注视点渲染数据集
    从results目录加载：
    - 输入：低分辨率注视点渲染图像（来自reconstructed目录）
    - 目标：高分辨率GT图像（来自Sintel final）
    - 条件：注视点位置（来自metrics.json）
    """
    
    def __init__(self, results_dir, gt_root, scene=None, transform=None, 
                 use_gaze=True, use_flow=False, use_normal=False, use_depth=False,
                 normalize=True, sintel_root=None):
        """
        Args:
            results_dir: results根目录，包含各场景的运行结果
            gt_root: GT根目录（如 ./data/Sintel/training/final）
            scene: 场景名，None表示加载所有场景
            transform: 数据增强变换
            use_gaze: 是否使用注视点条件
            use_flow: 是否使用光流
            use_normal: 是否使用法线
            use_depth: 是否使用深度
            normalize: 是否归一化到[-1, 1]（用于tanh输出）
            sintel_root: Sintel数据集根目录（用于加载flow/depth/normal）
        """
        self.results_dir = Path(results_dir)
        self.gt_root = Path(gt_root)
        self.sintel_root = Path(sintel_root) if sintel_root else None
        self.use_gaze = use_gaze
        self.use_flow = use_flow
        self.use_normal = use_normal
        self.use_depth = use_depth
        self.normalize = normalize
        self.transform = transform
        
        # 收集所有训练样本
        self.samples = []
        self._collect_samples(scene)
        
        print(f"数据集加载完成：共 {len(self.samples)} 个样本")
        print(f"  使用注视点: {use_gaze}, 光流: {use_flow}, 法线: {use_normal}, 深度: {use_depth}")
    
    def _collect_samples(self, scene_filter=None):
        """收集所有训练样本"""
        # 遍历results目录下的所有场景运行结果
        for run_dir in self.results_dir.iterdir():
            if not run_dir.is_dir():
                continue
            
            # 解析目录名：scene_track_timestamp
            parts = run_dir.name.split('_')
            if len(parts) < 2:
                continue
            
            scene_name = parts[0]
            # 如果指定了场景过滤，跳过不匹配的
            if scene_filter and scene_name != scene_filter:
                continue
            
            # 检查必要文件
            recon_dir = run_dir / "reconstructed"
            metrics_file = run_dir / "metrics.json"
            
            if not recon_dir.exists() or not metrics_file.exists():
                continue
            
            # 加载metrics.json获取注视点信息
            try:
                with open(metrics_file, 'r') as f:
                    metrics = json.load(f)
            except Exception as e:
                print(f"警告：无法加载 {metrics_file}: {e}")
                continue
            
            # 构建GT路径
            gt_dir = self.gt_root / scene_name
            
            # 遍历重建帧
            for metric in metrics:
                orig_name = metric.get("orig_name")
                if not orig_name:
                    continue
                
                recon_path = recon_dir / orig_name
                gt_path = gt_dir / orig_name
                
                # 检查文件是否存在
                if recon_path.exists() and gt_path.exists():
                    sample = {
                        "recon_path": recon_path,
                        "gt_path": gt_path,
                        "gaze_x": metric.get("gaze_x", 0.5),
                        "gaze_y": metric.get("gaze_y", 0.5),
                        "scene": scene_name,
                        "frame_id": metric.get("frame_id", -1),
                        "orig_name": orig_name
                    }
                    
                    # 如果需要多模态数据，记录路径
                    if self.sintel_root:
                        # 构造光流、深度、法线路径
                        # orig_name形如 frame_0001.png
                        frame_num = orig_name.replace("frame_", "").replace(".png", "")
                        scene_path = self.sintel_root / "training"
                        
                        if self.use_flow:
                            flow_path = scene_path / "flow" / scene_name / f"frame_{frame_num}.flo"
                            sample["flow_path"] = flow_path if flow_path.exists() else None
                        
                        if self.use_depth:
                            depth_path = scene_path / "depth" / scene_name / f"frame_{frame_num}.dpt"
                            sample["depth_path"] = depth_path if depth_path.exists() else None
                        
                        if self.use_normal:
                            # 法线需要从深度计算，或从albedo估算，这里先标记
                            sample["normal_available"] = self.use_depth  # 如果有深度可以计算法线
                    
                    self.samples.append(sample)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 加载图像
        recon = cv2.imread(str(sample["recon_path"]))
        gt = cv2.imread(str(sample["gt_path"]))
        
        if recon is None or gt is None:
            # 如果加载失败，返回第一个样本
            return self.__getitem__(0)
        
        # BGR -> RGB
        recon = cv2.cvtColor(recon, cv2.COLOR_BGR2RGB)
        gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
        
        # 转换为float32，归一化到[0, 1]
        recon = recon.astype(np.float32) / 255.0
        gt = gt.astype(np.float32) / 255.0
        
        # 数据增强
        if self.transform:
            # 这里可以添加随机翻转、旋转等
            pass
        
        # 转换为tensor [H, W, C] -> [C, H, W]
        recon = torch.from_numpy(recon).permute(2, 0, 1).float()
        gt = torch.from_numpy(gt).permute(2, 0, 1).float()
        
        # 归一化到[-1, 1]（用于tanh输出）
        if self.normalize:
            recon = recon * 2.0 - 1.0
            gt = gt * 2.0 - 1.0
        
        result = {
            "input": recon,
            "target": gt,
            "scene": sample["scene"],
            "frame_id": sample["frame_id"]
        }
        
        # 添加注视点条件
        if self.use_gaze:
            gaze = torch.tensor([sample["gaze_x"], sample["gaze_y"]], dtype=torch.float32)
            result["gaze"] = gaze
        
        # 加载光流
        if self.use_flow and "flow_path" in sample and sample["flow_path"]:
            try:
                flow = read_flow(str(sample["flow_path"]))
                if flow is not None:
                    # 归一化光流（Sintel光流范围较大，需要归一化）
                    flow_max = np.abs(flow).max()
                    if flow_max > 0:
                        flow = flow / (flow_max + 1e-8) * 2.0 - 1.0  # 归一化到[-1, 1]
                    flow = torch.from_numpy(flow).permute(2, 0, 1).float()  # [H, W, 2] -> [2, H, W]
                    # 调整尺寸匹配输入图像
                    if flow.shape[1] != recon.shape[1] or flow.shape[2] != recon.shape[2]:
                        flow = torch.nn.functional.interpolate(
                            flow.unsqueeze(0), 
                            size=(recon.shape[1], recon.shape[2]), 
                            mode='bilinear', 
                            align_corners=False
                        ).squeeze(0)
                    result["flow"] = flow
            except Exception as e:
                # 如果加载失败，创建零光流
                result["flow"] = torch.zeros(2, recon.shape[1], recon.shape[2], dtype=torch.float32)
        
        # 加载深度
        if self.use_depth and "depth_path" in sample and sample["depth_path"]:
            try:
                depth = read_depth(str(sample["depth_path"]))
                if depth is not None:
                    # 归一化深度
                    depth_max = depth.max()
                    if depth_max > 0:
                        depth = depth / depth_max  # 归一化到[0, 1]
                    depth = torch.from_numpy(depth).unsqueeze(0).float()  # [H, W] -> [1, H, W]
                    # 调整尺寸
                    if depth.shape[1] != recon.shape[1] or depth.shape[2] != recon.shape[2]:
                        depth = torch.nn.functional.interpolate(
                            depth.unsqueeze(0), 
                            size=(recon.shape[1], recon.shape[2]), 
                            mode='bilinear', 
                            align_corners=False
                        ).squeeze(0)
                    result["depth"] = depth
                    
                    # 如果使用法线，从深度计算法线
                    if self.use_normal:
                        # 使用梯度计算法线（简化版）
                        depth_np = depth.squeeze(0).numpy()
                        grad_x = np.gradient(depth_np, axis=1)
                        grad_y = np.gradient(depth_np, axis=0)
                        # 构造法线向量 [dx, dy, 1]
                        normal = np.stack([-grad_x, -grad_y, np.ones_like(depth_np)], axis=0)
                        # 归一化
                        norm = np.linalg.norm(normal, axis=0, keepdims=True)
                        normal = normal / (norm + 1e-8)
                        # 映射到[0, 1]用于可视化
                        normal = (normal + 1.0) / 2.0
                        normal = torch.from_numpy(normal).float()  # [3, H, W]
                        # 调整尺寸
                        if normal.shape[1] != recon.shape[1] or normal.shape[2] != recon.shape[2]:
                            normal = torch.nn.functional.interpolate(
                                normal.unsqueeze(0), 
                                size=(recon.shape[1], recon.shape[2]), 
                                mode='bilinear', 
                                align_corners=False
                            ).squeeze(0)
                        result["normal"] = normal
            except Exception as e:
                # 如果加载失败，创建零深度
                result["depth"] = torch.zeros(1, recon.shape[1], recon.shape[2], dtype=torch.float32)
                if self.use_normal:
                    result["normal"] = torch.zeros(3, recon.shape[1], recon.shape[2], dtype=torch.float32)
        
        return result

