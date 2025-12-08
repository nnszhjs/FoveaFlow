"""
超分辨率模型封装
封装ESRGAN或EDSR模型，提供统一的接口
"""

import torch
import numpy as np
import cv2
from typing import Optional, Dict, Any, Tuple

from src.models.base import ReconstructionModel


class SuperResolutionModel(ReconstructionModel):
    """超分辨率模型 - 实现ReconstructionModel接口"""
    
    def __init__(self, model_path: str, model_type: str = 'esrgan',
                 use_gpu: bool = True, scale: int = 4):
        """
        初始化模型
        
        Args:
            model_path: 模型权重路径
            model_type: 模型类型 ('esrgan', 'edsr')
            use_gpu: 是否使用GPU
            scale: 超分辨率倍数
        """
        self.model_path = model_path
        self.model_type = model_type
        self.device = torch.device('cuda' if use_gpu and torch.cuda.is_available() else 'cpu')
        self.scale = scale
        self.model = None
        
        # TODO: 加载模型
        # self._load_model()
    
    def _load_model(self):
        """加载模型"""
        try:
            if self.model_type.lower() in ["esrgan", "rrdb"]:
                from basicsr.archs.rrdbnet_arch import RRDBNet
                model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                                num_block=23, num_grow_ch=32, scale=self.scale)
            elif self.model_type.lower() == "edsr":
                # 简化版EDSR结构
                from torchvision.models.video import r3d_18  # 占位，不是真实EDSR
                model = r3d_18()  # 仅占位，避免依赖缺失
            else:
                model = None

            if model is not None:
                state = torch.load(self.model_path, map_location=self.device)
                # state 可能包含 'params_ema' / 'state_dict'
                if "params_ema" in state:
                    state = state["params_ema"]
                elif "state_dict" in state:
                    state = state["state_dict"]
                model.load_state_dict(state, strict=False)
                model.to(self.device)
                model.eval()
                self.model = model
        except Exception:
            # 如果加载失败，保持None，后续使用双三次作为fallback
            self.model = None
    
    def upscale(self, lr_image: np.ndarray,
                mask: Optional[np.ndarray] = None,
                **kwargs) -> np.ndarray:
        """
        超分辨率重建
        
        Args:
            lr_image: 低分辨率图像 (H, W, 3), uint8
            mask: 可选掩码（忽略，保持接口一致性）
            **kwargs: 其他参数（忽略）
            
        Returns:
            高分辨率图像 (H*scale, W*scale, 3), uint8
        """
        if self.model is None:
            # 回退：双三次插值
            h, w, _ = lr_image.shape
            return cv2.resize(lr_image, (w * self.scale, h * self.scale), interpolation=cv2.INTER_CUBIC)

        img = lr_image.astype(np.float32) / 255.0
        tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.no_grad():
            sr = self.model(tensor)
        sr = sr.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        sr = (sr * 255.0).round().astype(np.uint8)
        return sr
    
    def upscale_region(self, region: np.ndarray,
                      target_size: Optional[Tuple[int, int]] = None,
                      **kwargs) -> np.ndarray:
        """
        重建区域到目标尺寸
        
        Args:
            region: 区域图像 (H, W, 3), uint8
            target_size: 目标尺寸 (H, W)，如果为None则使用scale倍数
            **kwargs: 其他参数（忽略）
            
        Returns:
            重建后的区域图像
        """
        # 先超分辨率
        upscaled = self.upscale(region, **kwargs)
        
        # 如果指定了目标尺寸，调整大小
        if target_size is not None:
            upscaled = cv2.resize(upscaled, (target_size[1], target_size[0]), interpolation=cv2.INTER_CUBIC)
        
        return upscaled
    
    def upscale_batch(self, lr_images: np.ndarray) -> np.ndarray:
        """批量超分辨率重建"""
        outputs = []
        for img in lr_images:
            outputs.append(self.upscale(img))
        return np.stack(outputs, axis=0)




