"""
重建流主流程
接收压缩帧，进行超分辨率重建和时域融合，输出高质量重建帧
"""

import queue
from typing import Dict, Optional, Callable
import cv2
import numpy as np

from .processors.data_receiver import DataReceiver
from .processors.region_segmenter import RegionSegmenter
from .models.super_resolution import SuperResolutionModel
from .models.optical_flow import OpticalFlowModel
from .fusion.temporal_fusion import TemporalFusion
from .utils.metrics import calculate_metrics


class ReconstructionPipeline:
    """重建流管道"""
    
    def __init__(self, sr_model_path: str, flow_model_path: str,
                 cache_size: int = 5, fusion_alpha: float = 0.7,
                 use_gpu: bool = True, **kwargs):
        """
        初始化重建流
        
        Args:
            sr_model_path: 超分辨率模型路径
            flow_model_path: 光流模型路径
            cache_size: 历史帧缓存大小
            fusion_alpha: 时域融合权重
            use_gpu: 是否使用GPU
        """
        # 初始化组件
        self.receiver = DataReceiver()
        self.segmenter = RegionSegmenter()
        self.sr_model = SuperResolutionModel(sr_model_path, use_gpu=use_gpu)
        self.flow_model = OpticalFlowModel(flow_model_path, use_gpu=use_gpu)
        self.temporal_fusion = TemporalFusion(cache_size, fusion_alpha)
        
        self.frame_count = 0
    
    def reconstruct_frame(self, compressed_data: Dict, metadata: Dict) -> Dict:
        """
        重建单帧
        
        Args:
            compressed_data: 压缩数据（来自传输流）
            metadata: 元数据（包含 scene/orig_name/gt 等）
            
        Returns:
            包含重建帧和评估指标的字典
        """
        frame, parsed_meta = self.receiver.receive(compressed_data)
        if frame is None:
            raise RuntimeError("解码失败")

        gaze_x = parsed_meta.get("gaze_x", 0.5)
        gaze_y = parsed_meta.get("gaze_y", 0.5)

        # 区域分割
        seg = self.segmenter.segment(frame, gaze_x, gaze_y)
        masks = seg["masks"]

        # 对中间/边缘区域做超分辨率，ROI直接保留
        output = frame.astype(np.float32)
        for region_name in ["mid", "edge"]:
            mask = masks[region_name]
            if mask.sum() < 1:
                continue
            ys, xs = np.nonzero(mask > 0)
            y1, y2 = ys.min(), ys.max()
            x1, x2 = xs.min(), xs.max()
            patch = frame[y1:y2 + 1, x1:x2 + 1]
            sr_patch = self.sr_model.upscale(patch)
            sr_patch = cv2.resize(sr_patch, (patch.shape[1], patch.shape[0]), interpolation=cv2.INTER_CUBIC)
            # 融合回输出
            region_mask = mask[y1:y2 + 1, x1:x2 + 1][..., None]
            output[y1:y2 + 1, x1:x2 + 1] = (
                output[y1:y2 + 1, x1:x2 + 1] * (1 - region_mask) +
                sr_patch.astype(np.float32) * region_mask
            )

        output = np.clip(output, 0, 255).astype(np.uint8)

        # 时域融合
        warped = self.temporal_fusion.reproject(output, self.flow_model)
        fused = self.temporal_fusion.fuse(output, warped)
        self.temporal_fusion.add_frame(fused, parsed_meta)

        metrics = {}
        if metadata.get("gt") is not None:
            # 仅与 Ground Truth 对比，计算 PSNR/SSIM
            metrics = calculate_metrics(fused, metadata["gt"])

        return {
            "frame_id": parsed_meta.get("frame_id", -1),
            "scene": parsed_meta.get("scene"),
            "orig_name": parsed_meta.get("orig_name"),
            "gaze_x": parsed_meta.get("gaze_x"),
            "gaze_y": parsed_meta.get("gaze_y"),
            "reconstructed": fused,
            "metrics": metrics
        }
    
    def run(self, input_queue: queue.Queue, 
            output_callback: Optional[Callable] = None):
        """
        运行重建流
        
        Args:
            input_queue: 输入队列（来自传输流）
            output_callback: 输出回调函数，接收重建结果
        """
        while True:
            item = input_queue.get()
            if item is None:
                break
            packet = item["packet"]
            result = self.reconstruct_frame(packet, {"gt": item.get("gt")})
            if output_callback:
                output_callback(result)




