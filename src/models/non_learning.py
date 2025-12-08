"""
无学习方法的超分辨率重建
包括双三次插值、Lanczos插值等传统方法
"""

import cv2
import numpy as np
from typing import Optional, Tuple, Dict, Any

from .base import ReconstructionModel


class BicubicUpscaler(ReconstructionModel):
    """
    双三次插值超分辨率
    通用接口，暂时不考虑注视点
    """
    
    def __init__(self, scale: int = 4):
        """
        初始化
        
        Args:
            scale: 超分辨率倍数
        """
        self.scale = scale
    
    def upscale(self, lr_image: np.ndarray, 
                mask: Optional[np.ndarray] = None,
                **kwargs) -> np.ndarray:
        """
        超分辨率重建
        
        Args:
            lr_image: 低分辨率图像 (H, W, 3), uint8
            mask: 可选掩码，指示需要重建的区域
            **kwargs: 其他参数（保持接口一致性）
            
        Returns:
            高分辨率图像 (H*scale, W*scale, 3), uint8
        """
        h, w = lr_image.shape[:2]
        target_h, target_w = h * self.scale, w * self.scale
        
        upscaled = cv2.resize(
            lr_image,
            (target_w, target_h),
            interpolation=cv2.INTER_CUBIC
        )
        
        return upscaled
    
    def upscale_region(self, region: np.ndarray,
                      target_size: Optional[Tuple[int, int]] = None,
                      **kwargs) -> np.ndarray:
        """
        重建区域到目标尺寸
        
        Args:
            region: 区域图像 (H, W, 3), uint8
            target_size: 目标尺寸 (H, W)，如果为None则使用scale倍数
            **kwargs: 其他参数（保持接口一致性，忽略未使用的参数）
            
        Returns:
            重建后的区域图像
        """
        if target_size is None:
            h, w = region.shape[:2]
            target_size = (h * self.scale, w * self.scale)
        
        return cv2.resize(
            region,
            (target_size[1], target_size[0]),
            interpolation=cv2.INTER_CUBIC
        )


class LanczosUpscaler(ReconstructionModel):
    """
    Lanczos插值超分辨率
    通用接口，暂时不考虑注视点
    """
    
    def __init__(self, scale: int = 4, lanczos_kernel: int = 3):
        """
        初始化
        
        Args:
            scale: 超分辨率倍数
            lanczos_kernel: Lanczos核大小（通常为2或3）
        """
        self.scale = scale
        self.lanczos_kernel = lanczos_kernel
    
    def upscale(self, lr_image: np.ndarray,
                mask: Optional[np.ndarray] = None,
                **kwargs) -> np.ndarray:
        """
        超分辨率重建
        
        Args:
            lr_image: 低分辨率图像 (H, W, 3), uint8
            mask: 可选掩码，指示需要重建的区域
            **kwargs: 其他参数（保持接口一致性）
            
        Returns:
            高分辨率图像 (H*scale, W*scale, 3), uint8
        """
        h, w = lr_image.shape[:2]
        target_h, target_w = h * self.scale, w * self.scale
        
        # OpenCV的INTER_LANCZOS4对应Lanczos-4核
        interpolation = cv2.INTER_LANCZOS4 if self.lanczos_kernel == 4 else cv2.INTER_CUBIC
        
        upscaled = cv2.resize(
            lr_image,
            (target_w, target_h),
            interpolation=interpolation
        )
        
        return upscaled
    
    def upscale_region(self, region: np.ndarray,
                      target_size: Optional[Tuple[int, int]] = None,
                      **kwargs) -> np.ndarray:
        """
        重建区域到目标尺寸
        
        Args:
            region: 区域图像 (H, W, 3), uint8
            target_size: 目标尺寸 (H, W)，如果为None则使用scale倍数
            **kwargs: 其他参数（保持接口一致性，忽略未使用的参数）
            
        Returns:
            重建后的区域图像
        """
        if target_size is None:
            h, w = region.shape[:2]
            target_size = (h * self.scale, w * self.scale)
        
        interpolation = cv2.INTER_LANCZOS4 if self.lanczos_kernel == 4 else cv2.INTER_CUBIC
        
        return cv2.resize(
            region,
            (target_size[1], target_size[0]),
            interpolation=interpolation
        )


class BilinearUpscaler(ReconstructionModel):
    """
    双线性插值超分辨率（快速但质量较低）
    """
    
    def __init__(self, scale: int = 4):
        """
        初始化
        
        Args:
            scale: 超分辨率倍数
        """
        self.scale = scale
    
    def upscale(self, lr_image: np.ndarray,
                mask: Optional[np.ndarray] = None,
                **kwargs) -> np.ndarray:
        """
        超分辨率重建
        
        Args:
            lr_image: 低分辨率图像 (H, W, 3), uint8
            mask: 可选掩码，指示需要重建的区域
            **kwargs: 其他参数（保持接口一致性）
            
        Returns:
            高分辨率图像 (H*scale, W*scale, 3), uint8
        """
        h, w = lr_image.shape[:2]
        target_h, target_w = h * self.scale, w * self.scale
        
        upscaled = cv2.resize(
            lr_image,
            (target_w, target_h),
            interpolation=cv2.INTER_LINEAR
        )
        
        return upscaled
    
    def upscale_region(self, region: np.ndarray,
                      target_size: Optional[Tuple[int, int]] = None,
                      **kwargs) -> np.ndarray:
        """
        重建区域到目标尺寸
        
        Args:
            region: 区域图像 (H, W, 3), uint8
            target_size: 目标尺寸 (H, W)，如果为None则使用scale倍数
            **kwargs: 其他参数（保持接口一致性，忽略未使用的参数）
            
        Returns:
            重建后的区域图像
        """
        if target_size is None:
            h, w = region.shape[:2]
            target_size = (h * self.scale, w * self.scale)
        
        return cv2.resize(
            region,
            (target_size[1], target_size[0]),
            interpolation=cv2.INTER_LINEAR
        )

