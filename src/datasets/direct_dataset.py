"""
直接从三流数据采集流获取训练数据
不需要经过传输流和重建流，直接从数据采集流获取注视点渲染图像
"""

import os
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Optional, Dict, Any

from src.data_acquisition.pipeline import DataAcquisitionPipeline
from src.utils.sintel_io import read_flow, read_depth


class DirectFoveatedDataset(Dataset):
    """
    直接从数据采集流获取训练数据
    - 输入：注视点渲染的低分辨率图像（来自数据采集流）
    - 目标：高分辨率GT图像（来自Sintel final）
    - 条件：注视点位置、光流、深度等
    """
    
    def __init__(self, 
                 data_path: str,
                 gt_root: str,
                 scene: Optional[str] = None,
                 scenes: Optional[list] = None,
                 gaze_mode: str = 'random',
                 num_frames: Optional[int] = None,
                 use_gaze: bool = True,
                 use_flow: bool = False,
                 use_normal: bool = False,
                 use_depth: bool = False,
                 normalize: bool = True,
                 transform: Optional[Any] = None,
                 **kwargs):
        """
        Args:
            data_path: Sintel数据集路径（如 ./data/Sintel/training）
            gt_root: GT根目录（如 ./data/Sintel/training/final）
            scene: 单个场景名，None表示使用所有场景（向后兼容）
            scenes: 多个场景名列表（优先于scene）
            gaze_mode: 注视点生成模式
            num_frames: 处理的帧数，None表示处理所有帧
            use_gaze: 是否使用注视点条件
            use_flow: 是否使用光流
            use_normal: 是否使用法线
            use_depth: 是否使用深度
            normalize: 是否归一化到[-1, 1]
            transform: 数据增强变换
            **kwargs: 传递给DataAcquisitionPipeline的其他参数
        """
        self.data_path = data_path
        self.gt_root = Path(gt_root)
        self.scene = scene
        self.scenes = scenes
        self.gaze_mode = gaze_mode
        self.use_gaze = use_gaze
        self.use_flow = use_flow
        self.use_normal = use_normal
        self.use_depth = use_depth
        self.normalize = normalize
        self.transform = transform
        
        # 初始化数据采集流
        self.acquisition_pipeline = DataAcquisitionPipeline(
            data_path=data_path,
            scene=scene,
            scenes=scenes,
            gaze_mode=gaze_mode,
            **kwargs
        )
        
        # 收集所有训练样本（直接从数据采集流获取）
        self.samples = []
        self._collect_samples(num_frames)
        
        print(f"数据集加载完成：共 {len(self.samples)} 个样本")
        print(f"  使用注视点: {use_gaze}, 光流: {use_flow}, 法线: {use_normal}, 深度: {use_depth}")
    
    def _collect_samples(self, num_frames: Optional[int] = None):
        """直接从数据采集流收集训练样本"""
        total = num_frames if num_frames is not None else len(self.acquisition_pipeline.loader)
        
        for frame_id in range(total):
            # 直接从数据采集流获取数据
            item = self.acquisition_pipeline.process_frame(frame_id)
            if item is None:
                continue
            
            # 获取GT路径
            metadata = item.get('metadata', {})
            scene_name = metadata.get('scene')
            orig_name = metadata.get('orig_name', f'frame_{frame_id:05d}.png')
            
            gt_path = self.gt_root / scene_name / orig_name
            if not gt_path.exists():
                continue
            
            # 构建样本
            sample = {
                'frame_id': frame_id,
                'scene': scene_name,
                'orig_name': orig_name,
                'foveated_frame': item['frame'],  # 注视点渲染的低分辨率图像
                'gt_path': gt_path,
                'gaze_x': metadata.get('gaze_x', 0.5),
                'gaze_y': metadata.get('gaze_y', 0.5),
                'flow': item.get('flow'),  # 光流数据（如果存在）
                'depth': item.get('depth'),  # 深度数据（如果存在）
            }
            
            self.samples.append(sample)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 获取输入图像（注视点渲染的低分辨率图像）
        foveated = sample['foveated_frame'].copy()  # 避免修改原始数据
        
        # 加载GT图像
        gt = cv2.imread(str(sample['gt_path']))
        if gt is None:
            # 如果加载失败，返回第一个样本
            return self.__getitem__(0)
        
        # foveated已经是RGB格式（来自数据采集流），gt需要BGR->RGB
        if len(foveated.shape) == 3 and foveated.shape[2] == 3:
            # 确保foveated是RGB格式（数据采集流已经返回RGB）
            pass  # foveated已经是RGB
        gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
        
        # 确保尺寸匹配（如果foveated和GT尺寸不一致，调整foveated）
        if foveated.shape[:2] != gt.shape[:2]:
            foveated = cv2.resize(foveated, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
        
        # 转换为float32，归一化到[0, 1]
        foveated = foveated.astype(np.float32) / 255.0
        gt = gt.astype(np.float32) / 255.0
        
        # 数据增强
        if self.transform:
            # 这里可以添加随机翻转、旋转等
            pass
        
        # 转换为tensor [H, W, C] -> [C, H, W]
        foveated = torch.from_numpy(foveated).permute(2, 0, 1).float()
        gt = torch.from_numpy(gt).permute(2, 0, 1).float()
        
        # 归一化到[-1, 1]（用于tanh输出）
        if self.normalize:
            foveated = foveated * 2.0 - 1.0
            gt = gt * 2.0 - 1.0
        
        result = {
            "input": foveated,
            "target": gt,
            "scene": sample["scene"],
            "frame_id": sample["frame_id"]
        }
        
        # 添加注视点条件
        if self.use_gaze:
            gaze = torch.tensor([sample["gaze_x"], sample["gaze_y"]], dtype=torch.float32)
            result["gaze"] = gaze
        
        # 添加光流
        if self.use_flow and sample.get("flow") is not None:
            flow = sample["flow"].copy()
            # 归一化光流
            flow_max = np.abs(flow).max()
            if flow_max > 0:
                flow = flow / (flow_max + 1e-8) * 2.0 - 1.0  # 归一化到[-1, 1]
            flow = torch.from_numpy(flow).permute(2, 0, 1).float()  # [H, W, 2] -> [2, H, W]
            # 调整尺寸匹配输入图像
            if flow.shape[1] != foveated.shape[1] or flow.shape[2] != foveated.shape[2]:
                flow = torch.nn.functional.interpolate(
                    flow.unsqueeze(0),
                    size=(foveated.shape[1], foveated.shape[2]),
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0)
            result["flow"] = flow
        
        # 添加深度
        if self.use_depth and sample.get("depth") is not None:
            depth = sample["depth"].copy()
            # 归一化深度
            depth_max = depth.max()
            if depth_max > 0:
                depth = depth / depth_max  # 归一化到[0, 1]
            depth = torch.from_numpy(depth).unsqueeze(0).float()  # [H, W] -> [1, H, W]
            # 调整尺寸
            if depth.shape[1] != foveated.shape[1] or depth.shape[2] != foveated.shape[2]:
                depth = torch.nn.functional.interpolate(
                    depth.unsqueeze(0),
                    size=(foveated.shape[1], foveated.shape[2]),
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0)
            result["depth"] = depth
            
            # 如果使用法线，从深度计算法线
            if self.use_normal:
                depth_np = depth.squeeze(0).numpy()
                grad_x = np.gradient(depth_np, axis=1)
                grad_y = np.gradient(depth_np, axis=0)
                # 构造法线向量 [dx, dy, 1]
                normal = np.stack([-grad_x, -grad_y, np.ones_like(depth_np)], axis=0)
                # 归一化
                norm = np.linalg.norm(normal, axis=0, keepdims=True)
                normal = normal / (norm + 1e-8)
                # 映射到[0, 1]
                normal = (normal + 1.0) / 2.0
                normal = torch.from_numpy(normal).float()  # [3, H, W]
                # 调整尺寸
                if normal.shape[1] != foveated.shape[1] or normal.shape[2] != foveated.shape[2]:
                    normal = torch.nn.functional.interpolate(
                        normal.unsqueeze(0),
                        size=(foveated.shape[1], foveated.shape[2]),
                        mode='bilinear',
                        align_corners=False
                    ).squeeze(0)
                result["normal"] = normal
        
        return result

