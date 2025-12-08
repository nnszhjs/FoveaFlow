"""
Baseline注视点超分辨率模型
输入：低分辨率注视点渲染图像 + 注视点位置
输出：高分辨率重建图像
通用接口，暂时不考虑注视点（后续可加入）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Dict, Any, Tuple

from .base import ReconstructionModel


class GazeConditionalSR(nn.Module):
    """
    基于注视点条件的超分辨率网络
    使用U-Net架构，将注视点位置编码为空间特征图
    """
    
    def __init__(self, in_channels=3, out_channels=3, base_channels=64, 
                 gaze_dim=2, use_gaze=True):
        """
        Args:
            in_channels: 输入图像通道数（RGB=3）
            out_channels: 输出图像通道数（RGB=3）
            base_channels: 基础通道数
            gaze_dim: 注视点维度（x, y = 2）
            use_gaze: 是否使用注视点条件
        """
        super().__init__()
        self.use_gaze = use_gaze
        
        # 编码器（下采样）
        self.enc1 = self._conv_block(in_channels, base_channels)
        self.enc2 = self._conv_block(base_channels, base_channels * 2)
        self.enc3 = self._conv_block(base_channels * 2, base_channels * 4)
        self.enc4 = self._conv_block(base_channels * 4, base_channels * 8)
        
        # 如果使用注视点，在瓶颈层融合注视点特征
        if use_gaze:
            # 注视点位置编码：将(x,y)扩展为空间特征图
            self.gaze_encoder = nn.Sequential(
                nn.Linear(gaze_dim, base_channels * 4),
                nn.ReLU(inplace=True),
                nn.Linear(base_channels * 4, base_channels * 8),
                nn.ReLU(inplace=True)
            )
            # 融合注视点特征
            bottleneck_in = base_channels * 8 * 2  # 图像特征 + 注视点特征
        else:
            bottleneck_in = base_channels * 8
        
        # 瓶颈层
        self.bottleneck = self._conv_block(bottleneck_in, base_channels * 8)
        
        # 解码器（上采样）
        self.dec4 = self._conv_block(base_channels * 16, base_channels * 4)
        self.dec3 = self._conv_block(base_channels * 8, base_channels * 2)
        self.dec2 = self._conv_block(base_channels * 4, base_channels)
        self.dec1 = self._conv_block(base_channels * 2, base_channels)
        
        # 输出层
        self.final = nn.Conv2d(base_channels, out_channels, kernel_size=1)
        
        # 池化和上采样
        self.pool = nn.MaxPool2d(2, 2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
    
    def _conv_block(self, in_channels, out_channels):
        """卷积块：Conv2d + BatchNorm + ReLU"""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def _create_gaze_map(self, gaze, h, w, device):
        """
        将注视点位置(x,y)扩展为空间特征图
        使用高斯分布模拟注视点影响范围
        """
        batch_size = gaze.shape[0]
        # 创建坐标网格
        y_coords, x_coords = torch.meshgrid(
            torch.linspace(0, 1, h, device=device),
            torch.linspace(0, 1, w, device=device),
            indexing='ij'
        )
        # 计算每个像素到注视点的距离
        gaze_x = gaze[:, 0:1].unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1, 1]
        gaze_y = gaze[:, 1:2].unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1, 1]
        
        # 高斯权重（sigma=0.1，模拟注视点影响范围）
        sigma = 0.1
        dist_sq = (x_coords - gaze_x) ** 2 + (y_coords - gaze_y) ** 2
        gaze_map = torch.exp(-dist_sq / (2 * sigma ** 2))  # [B, H, W]
        gaze_map = gaze_map.unsqueeze(1)  # [B, 1, H, W]
        
        return gaze_map
    
    def forward(self, x, gaze=None):
        """
        Args:
            x: 输入低分辨率图像 [B, 3, H, W]
            gaze: 注视点位置 [B, 2] (x, y 归一化到0-1)，如果use_gaze=False可为None
        Returns:
            重建的高分辨率图像 [B, 3, H, W]
        """
        # 编码器
        e1 = self.enc1(x)  # [B, 64, H, W]
        e2 = self.enc2(self.pool(e1))  # [B, 128, H/2, W/2]
        e3 = self.enc3(self.pool(e2))  # [B, 256, H/4, W/4]
        e4 = self.enc4(self.pool(e3))  # [B, 512, H/8, W/8]
        
        # 瓶颈层：融合注视点特征
        if self.use_gaze and gaze is not None:
            # 获取瓶颈层空间尺寸
            _, _, h_bn, w_bn = e4.shape
            # 编码注视点
            gaze_feat = self.gaze_encoder(gaze)  # [B, 512]
            # 扩展为空间特征图
            gaze_feat = gaze_feat.unsqueeze(-1).unsqueeze(-1)  # [B, 512, 1, 1]
            gaze_feat = gaze_feat.expand(-1, -1, h_bn, w_bn)  # [B, 512, H/8, W/8]
            # 拼接图像特征和注视点特征
            bottleneck_input = torch.cat([e4, gaze_feat], dim=1)  # [B, 1024, H/8, W/8]
        else:
            bottleneck_input = e4
        
        bottleneck = self.bottleneck(bottleneck_input)  # [B, 512, H/8, W/8]
        
        # 解码器（带跳跃连接）
        d4 = self.upsample(bottleneck)  # [B, 512, H/4, W/4]
        d4 = torch.cat([d4, e3], dim=1)  # [B, 768, H/4, W/4]
        d4 = self.dec4(d4)  # [B, 256, H/4, W/4]
        
        d3 = self.upsample(d4)  # [B, 256, H/2, W/2]
        d3 = torch.cat([d3, e2], dim=1)  # [B, 384, H/2, W/2]
        d3 = self.dec3(d3)  # [B, 128, H/2, W/2]
        
        d2 = self.upsample(d3)  # [B, 128, H, W]
        d2 = torch.cat([d2, e1], dim=1)  # [B, 192, H, W]
        d2 = self.dec2(d2)  # [B, 64, H, W]
        
        d1 = self.upsample(d2)  # [B, 64, H, W]
        d1 = self.dec1(d1)  # [B, 64, H, W]
        
        # 输出层
        out = self.final(d1)  # [B, 3, H, W]
        
        # 使用tanh激活，输出范围[-1, 1]，训练时需要归一化到[0, 1]
        out = torch.tanh(out)
        
        return out


class BaselineSRWrapper(nn.Module, ReconstructionModel):
    """
    Baseline模型的包装器，实现ReconstructionModel接口
    继承nn.Module以支持训练时的.to(device)等方法
    """
    
    def __init__(self, model: GazeConditionalSR, use_gpu: bool = True):
        """
        初始化包装器
        
        Args:
            model: GazeConditionalSR模型实例
            use_gpu: 是否使用GPU
        """
        super().__init__()
        self.model = model
        self.device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        # 注意：不在这里设置eval()，让训练脚本控制train/eval模式
        self.scale = 4  # 默认4倍超分辨率
    
    def forward(self, x, gaze=None):
        """
        前向传播（用于训练）
        
        Args:
            x: 输入图像 [B, 3, H, W]，已归一化到[-1, 1]
            gaze: 注视点位置 [B, 2]，可选
            
        Returns:
            重建图像 [B, 3, H, W]，范围[-1, 1]
        """
        return self.model(x, gaze)
    
    def train(self, mode: bool = True):
        """设置训练/评估模式"""
        super().train(mode)
        self.model.train(mode)
        return self
    
    def eval(self):
        """设置评估模式"""
        return self.train(False)
    
    def upscale(self, lr_image: np.ndarray,
                mask: Optional[np.ndarray] = None,
                **kwargs) -> np.ndarray:
        """
        超分辨率重建
        
        Args:
            lr_image: 低分辨率图像 (H, W, 3), uint8
            mask: 可选掩码
            **kwargs: 其他参数（如gaze）
            
        Returns:
            高分辨率图像
        """
        # 转换为tensor
        img_tensor = torch.from_numpy(lr_image.astype(np.float32) / 255.0)
        img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)
        img_tensor = img_tensor * 2.0 - 1.0  # [0, 1] -> [-1, 1]
        
        # 获取gaze（如果提供）
        gaze = kwargs.get('gaze')
        if gaze is not None:
            gaze_tensor = torch.tensor(gaze, dtype=torch.float32).unsqueeze(0).to(self.device)
        else:
            gaze_tensor = None
        
        # 前向传播
        with torch.no_grad():
            output = self.model(img_tensor, gaze_tensor)
        
        # 转换回numpy
        output = (output + 1.0) / 2.0  # [-1, 1] -> [0, 1]
        output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
        output = np.clip(output * 255.0, 0, 255).astype(np.uint8)
        
        return output
    
    def upscale_region(self, region: np.ndarray,
                      target_size: Optional[Tuple[int, int]] = None,
                      **kwargs) -> np.ndarray:
        """
        重建区域到目标尺寸
        
        Args:
            region: 区域图像 (H, W, 3), uint8
            target_size: 目标尺寸 (H, W)
            **kwargs: 其他参数
            
        Returns:
            重建后的区域图像
        """
        # 先超分辨率
        upscaled = self.upscale(region, **kwargs)
        
        # 如果指定了目标尺寸，调整大小
        if target_size is not None:
            import cv2
            upscaled = cv2.resize(upscaled, (target_size[1], target_size[0]), interpolation=cv2.INTER_CUBIC)
        
        return upscaled


def create_model(use_gaze=True, use_gpu=True, **kwargs):
    """
    创建模型实例
    
    Args:
        use_gaze: 是否使用注视点（暂时不考虑）
        use_gpu: 是否使用GPU
        **kwargs: 其他参数
        
    Returns:
        BaselineSRWrapper包装的模型
    """
    model = GazeConditionalSR(use_gaze=use_gaze, **kwargs)
    return BaselineSRWrapper(model, use_gpu=use_gpu)

