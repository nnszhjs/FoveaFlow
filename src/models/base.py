"""
重建模型基类
定义统一的接口，支持无学习方法和学习型模型
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
import numpy as np


class ReconstructionModel(ABC):
    """
    重建模型基类
    所有重建模型（无学习方法、baseline、enhanced）都应实现此接口
    """
    
    @abstractmethod
    def upscale(self, lr_image: np.ndarray, 
                mask: Optional[np.ndarray] = None,
                **kwargs) -> np.ndarray:
        """
        超分辨率重建
        
        Args:
            lr_image: 低分辨率图像 (H, W, 3), uint8
            mask: 可选掩码，指示需要重建的区域
            **kwargs: 其他参数（如gaze、flow等）
            
        Returns:
            高分辨率图像 (H*scale, W*scale, 3), uint8
        """
        pass
    
    @abstractmethod
    def upscale_region(self, region: np.ndarray,
                      target_size: Optional[tuple] = None,
                      **kwargs) -> np.ndarray:
        """
        重建区域到目标尺寸
        
        Args:
            region: 区域图像 (H, W, 3), uint8
            target_size: 目标尺寸 (H, W)，如果为None则使用默认scale倍数
            **kwargs: 其他参数
            
        Returns:
            重建后的区域图像
        """
        pass
    
    def reconstruct_frame(self, regions: Dict[str, np.ndarray],
                         masks: Dict[str, np.ndarray],
                         metadata: Dict[str, Any],
                         **kwargs) -> np.ndarray:
        """
        重建完整帧（默认实现）
        
        Args:
            regions: 区域图像字典 {'roi': np.ndarray, 'mid': np.ndarray, 'edge': np.ndarray}
            masks: 区域掩码字典 {'roi': np.ndarray, 'mid': np.ndarray, 'edge': np.ndarray}
            metadata: 元数据
            **kwargs: 其他参数（如flow等）
            
        Returns:
            重建后的完整帧
        """
        import cv2
        
        # 获取参考尺寸（使用ROI区域，如果没有则使用mid或edge）
        if 'roi' in regions:
            ref_h, ref_w = regions['roi'].shape[:2]
        elif 'mid' in regions:
            ref_h, ref_w = regions['mid'].shape[:2]
        elif 'edge' in regions:
            ref_h, ref_w = regions['edge'].shape[:2]
        else:
            raise ValueError("没有可用的区域数据")
        
        # 创建输出帧
        output = np.zeros((ref_h, ref_w, 3), dtype=np.float32)
        weight_sum = np.zeros((ref_h, ref_w, 1), dtype=np.float32)
        
        # 重建各个区域并融合
        for region_name in ['roi', 'mid', 'edge']:
            if region_name in regions:
                region = regions[region_name]
                mask = masks.get(region_name)
                
                # 重建区域到目标尺寸
                reconstructed = self.upscale_region(region, target_size=(ref_h, ref_w), **kwargs)
                
                # 处理掩码
                if mask is not None:
                    # 确保mask尺寸匹配
                    if mask.shape[:2] != (ref_h, ref_w):
                        mask = cv2.resize(mask, (ref_w, ref_h), interpolation=cv2.INTER_LINEAR)
                    mask_3d = mask[..., None] if len(mask.shape) == 2 else mask
                    # 累加加权结果
                    output += reconstructed.astype(np.float32) * mask_3d
                    weight_sum += mask_3d
                else:
                    # 如果没有掩码，使用整个区域（这种情况不应该发生，但作为fallback）
                    output += reconstructed.astype(np.float32)
                    weight_sum += 1.0
        
        # 归一化（避免权重和不为1的情况）
        weight_sum = np.maximum(weight_sum, 1e-6)  # 避免除零
        output = output / weight_sum
        
        return np.clip(output, 0, 255).astype(np.uint8)

