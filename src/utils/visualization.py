"""
可视化工具
可视化中间结果和性能指标
"""

import numpy as np
import matplotlib.pyplot as plt
import cv2
from typing import List, Dict, Optional


def visualize_gaze_and_regions(frame: np.ndarray, gaze_x: float, gaze_y: float,
                               masks: Dict[str, np.ndarray]) -> np.ndarray:
    """
    可视化注视点位置和区域划分
    
    Args:
        frame: 输入帧
        gaze_x: 注视点X坐标
        gaze_y: 注视点Y坐标
        masks: 区域掩码字典
        
    Returns:
        可视化图像
    """
    vis = frame.copy()
    h, w, _ = frame.shape
    cx, cy = int(gaze_x * w), int(gaze_y * h)

    # 叠加半透明区域
    colors = {
        "roi": (0, 255, 0),
        "mid": (255, 255, 0),
        "edge": (255, 0, 0)
    }
    for name, color in colors.items():
        mask = masks.get(name)
        if mask is None:
            continue
        overlay = np.zeros_like(vis, dtype=np.uint8)
        overlay[..., 0] = color[0]
        overlay[..., 1] = color[1]
        overlay[..., 2] = color[2]
        alpha = (mask[..., None] * 0.2).astype(np.float32)
        vis = (vis * (1 - alpha) + overlay * alpha).astype(np.uint8)

    # 画注视点
    cv2.circle(vis, (cx, cy), 6, (0, 0, 255), thickness=-1)
    return vis


def visualize_flow(flow: np.ndarray) -> np.ndarray:
    """
    可视化光流场
    
    Args:
        flow: 光流场 (H, W, 2)
        
    Returns:
        可视化图像
    """
    h, w, _ = flow.shape
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv[..., 0] = ang * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip((mag / (mag.max() + 1e-6) * 255), 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def plot_metrics(metrics_list: List[Dict], save_path: Optional[str] = None):
    """
    绘制性能指标曲线
    
    Args:
        metrics_list: 指标列表
        save_path: 保存路径（可选）
    """
    if len(metrics_list) == 0:
        return
    frames = [m["frame_id"] for m in metrics_list]
    psnr = [m.get("psnr_gt", m.get("psnr", 0)) for m in metrics_list]
    ssim = [m.get("ssim_gt", m.get("ssim", 0)) for m in metrics_list]

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.plot(frames, psnr, label="PSNR")
    plt.xlabel("Frame")
    plt.ylabel("PSNR (dB)")
    plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.plot(frames, ssim, label="SSIM", color="orange")
    plt.xlabel("Frame")
    plt.ylabel("SSIM")
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close()




