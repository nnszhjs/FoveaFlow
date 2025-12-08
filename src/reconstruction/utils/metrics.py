"""
质量评估指标
计算PSNR、SSIM等指标
"""

import numpy as np
from typing import Optional


def calculate_psnr(img1: np.ndarray, img2: np.ndarray, 
                   data_range: float = 255.0) -> float:
    """
    计算PSNR
    
    Args:
        img1: 图像1 (H, W, 3), uint8
        img2: 图像2 (H, W, 3), uint8
        data_range: 数据范围（通常为255）
        
    Returns:
        PSNR值（dB）
    """
    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 10 * np.log10((data_range ** 2) / mse)
    return float(psnr)


def calculate_ssim(img1: np.ndarray, img2: np.ndarray,
                  data_range: float = 255.0) -> float:
    """
    计算SSIM
    
    Args:
        img1: 图像1 (H, W, 3), uint8
        img2: 图像2 (H, W, 3), uint8
        data_range: 数据范围
        
    Returns:
        SSIM值（0-1）
    """
    try:
        from skimage.metrics import structural_similarity
        ssim, _ = structural_similarity(
            img1, img2, channel_axis=2, data_range=data_range, full=True)
        return float(ssim)
    except Exception:
        # 简化回退：使用亮度/对比度近似，范围0-1
        mu1, mu2 = img1.mean(), img2.mean()
        sigma1, sigma2 = img1.std(), img2.std()
        cov = ((img1 - mu1) * (img2 - mu2)).mean()
        C1 = (0.01 * data_range) ** 2
        C2 = (0.03 * data_range) ** 2
        ssim = ((2 * mu1 * mu2 + C1) * (2 * cov + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (sigma1 ** 2 + sigma2 ** 2 + C2))
        return float(np.clip(ssim, 0, 1))


def calculate_metrics(img1: np.ndarray, img2: np.ndarray,
                      gt: Optional[np.ndarray] = None) -> dict:
    """
    计算所有评估指标
    
    Args:
        img1: 重建图像
        img2: 参考图像（或压缩后的图像）
        gt: Ground Truth（可选）
        
    Returns:
        包含所有指标的字典
    """
    metrics = {
        "psnr": calculate_psnr(img1, img2),
        "ssim": calculate_ssim(img1, img2)
    }
    if gt is not None:
        metrics["psnr_gt"] = calculate_psnr(img1, gt)
        metrics["ssim_gt"] = calculate_ssim(img1, gt)
    return metrics




