"""
增强版注视点超分辨率模型
支持多模态输入：图像 + 注视点 + 光流 + 法线 + 深度
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EnhancedGazeSR(nn.Module):
    """
    增强版注视点超分辨率网络
    支持多模态输入：
    - RGB图像（3通道）
    - 注视点位置（2维）
    - 光流（2通道，可选）
    - 法线（3通道，可选）
    - 深度（1通道，可选）
    """
    
    def __init__(self, in_channels=3, out_channels=3, base_channels=64,
                 use_gaze=True, use_flow=False, use_normal=False, use_depth=False):
        """
        Args:
            in_channels: 输入图像通道数（RGB=3）
            out_channels: 输出图像通道数（RGB=3）
            base_channels: 基础通道数
            use_gaze: 是否使用注视点条件
            use_flow: 是否使用光流（2通道）
            use_normal: 是否使用法线（3通道）
            use_depth: 是否使用深度（1通道）
        """
        super().__init__()
        self.use_gaze = use_gaze
        self.use_flow = use_flow
        self.use_normal = use_normal
        self.use_depth = use_depth
        
        # 计算总输入通道数
        total_input_channels = in_channels
        if use_flow:
            total_input_channels += 2  # 光流2通道
        if use_normal:
            total_input_channels += 3  # 法线3通道
        if use_depth:
            total_input_channels += 1  # 深度1通道
        
        # 编码器（下采样）
        self.enc1 = self._conv_block(total_input_channels, base_channels)
        self.enc2 = self._conv_block(base_channels, base_channels * 2)
        self.enc3 = self._conv_block(base_channels * 2, base_channels * 4)
        self.enc4 = self._conv_block(base_channels * 4, base_channels * 8)
        
        # 多模态特征融合
        bottleneck_in = base_channels * 8
        
        # 注视点编码器
        if use_gaze:
            self.gaze_encoder = nn.Sequential(
                nn.Linear(2, base_channels * 4),
                nn.ReLU(inplace=True),
                nn.Linear(base_channels * 4, base_channels * 8),
                nn.ReLU(inplace=True)
            )
            bottleneck_in = base_channels * 8 * 2  # 图像特征 + 注视点特征
        
        # 光流编码器（如果使用）
        if use_flow:
            self.flow_encoder = nn.Sequential(
                nn.Conv2d(2, base_channels // 2, kernel_size=3, padding=1),
                nn.BatchNorm2d(base_channels // 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(base_channels // 2, base_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(base_channels),
                nn.ReLU(inplace=True)
            )
            # 在瓶颈层融合光流特征
            bottleneck_in += base_channels
        
        # 法线编码器（如果使用）
        if use_normal:
            self.normal_encoder = nn.Sequential(
                nn.Conv2d(3, base_channels // 2, kernel_size=3, padding=1),
                nn.BatchNorm2d(base_channels // 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(base_channels // 2, base_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(base_channels),
                nn.ReLU(inplace=True)
            )
            bottleneck_in += base_channels
        
        # 深度编码器（如果使用）
        if use_depth:
            self.depth_encoder = nn.Sequential(
                nn.Conv2d(1, base_channels // 2, kernel_size=3, padding=1),
                nn.BatchNorm2d(base_channels // 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(base_channels // 2, base_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(base_channels),
                nn.ReLU(inplace=True)
            )
            bottleneck_in += base_channels
        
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
    
    def forward(self, x, gaze=None, flow=None, normal=None, depth=None):
        """
        Args:
            x: 输入低分辨率图像 [B, 3, H, W]
            gaze: 注视点位置 [B, 2] (x, y归一化到0-1)
            flow: 光流 [B, 2, H, W] (可选)
            normal: 法线 [B, 3, H, W] (可选)
            depth: 深度 [B, 1, H, W] (可选)
        Returns:
            重建的高分辨率图像 [B, 3, H, W]
        """
        # 拼接多模态输入
        inputs = [x]
        if self.use_flow and flow is not None:
            inputs.append(flow)
        if self.use_normal and normal is not None:
            inputs.append(normal)
        if self.use_depth and depth is not None:
            inputs.append(depth)
        
        # 如果有多模态输入，拼接通道
        if len(inputs) > 1:
            x_multi = torch.cat(inputs, dim=1)
        else:
            x_multi = x
        
        # 编码器
        e1 = self.enc1(x_multi)  # [B, 64, H, W]
        e2 = self.enc2(self.pool(e1))  # [B, 128, H/2, W/2]
        e3 = self.enc3(self.pool(e2))  # [B, 256, H/4, W/4]
        e4 = self.enc4(self.pool(e3))  # [B, 512, H/8, W/8]
        
        # 瓶颈层：融合多模态特征
        bottleneck_features = [e4]
        
        # 注视点特征
        if self.use_gaze and gaze is not None:
            _, _, h_bn, w_bn = e4.shape
            gaze_feat = self.gaze_encoder(gaze)  # [B, 512]
            gaze_feat = gaze_feat.unsqueeze(-1).unsqueeze(-1)  # [B, 512, 1, 1]
            gaze_feat = gaze_feat.expand(-1, -1, h_bn, w_bn)  # [B, 512, H/8, W/8]
            bottleneck_features.append(gaze_feat)
        
        # 光流特征（需要下采样到瓶颈层尺寸）
        if self.use_flow and flow is not None:
            flow_down = F.interpolate(flow, size=(h_bn, w_bn), mode='bilinear', align_corners=False)
            flow_feat = self.flow_encoder(flow_down)  # [B, 64, H/8, W/8]
            bottleneck_features.append(flow_feat)
        
        # 法线特征
        if self.use_normal and normal is not None:
            normal_down = F.interpolate(normal, size=(h_bn, w_bn), mode='bilinear', align_corners=False)
            normal_feat = self.normal_encoder(normal_down)  # [B, 64, H/8, W/8]
            bottleneck_features.append(normal_feat)
        
        # 深度特征
        if self.use_depth and depth is not None:
            depth_down = F.interpolate(depth, size=(h_bn, w_bn), mode='bilinear', align_corners=False)
            depth_feat = self.depth_encoder(depth_down)  # [B, 64, H/8, W/8]
            bottleneck_features.append(depth_feat)
        
        # 拼接所有特征
        bottleneck_input = torch.cat(bottleneck_features, dim=1)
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
        
        # 使用tanh激活，输出范围[-1, 1]
        out = torch.tanh(out)
        
        return out


def create_enhanced_model(use_gaze=True, use_flow=False, use_normal=False, use_depth=False, **kwargs):
    """创建增强版模型实例"""
    return EnhancedGazeSR(
        use_gaze=use_gaze,
        use_flow=use_flow,
        use_normal=use_normal,
        use_depth=use_depth,
        **kwargs
    )

