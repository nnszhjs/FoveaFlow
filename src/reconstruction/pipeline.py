"""
重建流主流程
接收压缩帧，进行超分辨率重建和时域融合，输出高质量重建帧
支持无学习方法和baseline模型
"""

import queue
from typing import Dict, Optional, Callable, Union
import cv2
import numpy as np

from .processors.data_receiver import DataReceiver
from .processors.region_segmenter import RegionSegmenter
from .models.super_resolution import SuperResolutionModel
from .models.optical_flow import OpticalFlowModel
from .fusion.temporal_fusion import TemporalFusion
from .utils.metrics import calculate_metrics
from src.models.base import ReconstructionModel
from src.models.non_learning import BicubicUpscaler, LanczosUpscaler
from src.models.baseline import GazeConditionalSR
from src.utils.data_interface import DataInterface


class ReconstructionPipeline:
    """重建流管道 - 支持无学习方法和baseline模型"""
    
    def __init__(self, 
                 model: Optional[Union[ReconstructionModel, str]] = None,
                 sr_model_path: Optional[str] = None,
                 flow_model_path: Optional[str] = None,
                 model_type: str = 'bicubic',  # 'bicubic', 'lanczos', 'baseline', 'enhanced', 'esrgan'
                 cache_size: int = 5,
                 fusion_alpha: float = 0.7,
                 use_gpu: bool = True,
                 required_data_types: Optional[set] = None,
                 **kwargs):
        """
        初始化重建流
        
        Args:
            model: 重建模型实例（如果提供则直接使用）
            sr_model_path: 超分辨率模型路径（用于ESRGAN等）
            flow_model_path: 光流模型路径（用于时域融合）
            model_type: 模型类型
                - 'bicubic': 双三次插值（无学习）
                - 'lanczos': Lanczos插值（无学习）
                - 'baseline': Baseline模型（需要训练）
                - 'enhanced': Enhanced模型（需要训练）
                - 'esrgan': ESRGAN模型（预训练）
            cache_size: 历史帧缓存大小
            fusion_alpha: 时域融合权重
            use_gpu: 是否使用GPU
            required_data_types: 需要的数据类型集合
        """
        # 初始化数据接收器和接口
        self.receiver = DataReceiver(required_data_types=required_data_types)
        self.data_interface = DataInterface(required_data_types=required_data_types)
        
        # 初始化重建模型
        if model is not None:
            self.reconstruction_model = model
        elif model_type == 'bicubic':
            self.reconstruction_model = BicubicUpscaler(scale=4)
        elif model_type == 'lanczos':
            self.reconstruction_model = LanczosUpscaler(scale=4)
        elif model_type == 'baseline':
            # Baseline模型（使用包装器）
            from src.models.baseline import create_model
            self.reconstruction_model = create_model(use_gaze=False, use_gpu=use_gpu)
        elif model_type == 'esrgan' and sr_model_path:
            # ESRGAN模型
            self.reconstruction_model = SuperResolutionModel(sr_model_path, use_gpu=use_gpu)
        else:
            # 默认使用双三次插值
            self.reconstruction_model = BicubicUpscaler(scale=4)
        
        # 初始化时域融合组件（可选）
        self.use_temporal_fusion = flow_model_path is not None
        if self.use_temporal_fusion:
            self.flow_model = OpticalFlowModel(flow_model_path, use_gpu=use_gpu)
            self.temporal_fusion = TemporalFusion(cache_size, fusion_alpha)
        else:
            self.flow_model = None
            self.temporal_fusion = None
        
        self.frame_count = 0
    
    def reconstruct_frame(self, packet: bytes, metadata: Dict) -> Dict:
        """
        重建单帧
        
        Args:
            packet: 数据包字节流（来自传输流）
            metadata: 元数据（包含 scene/orig_name/gt 等）
            
        Returns:
            包含重建帧和评估指标的字典
        """
        # 接收并解码数据包
        received_data = self.receiver.receive(packet)
        if received_data is None:
            raise RuntimeError("解码失败")
        
        # 直接使用接收到的数据，不通过data_interface过滤（因为需要所有区域）
        regions = received_data.get('regions', {})
        masks = received_data.get('masks', {})
        flow = received_data.get('flow')
        parsed_meta = received_data.get('metadata', {})
        
        # 如果没有区域数据，尝试使用完整帧
        if not regions:
            if 'full' in received_data.get('regions', {}):
                # 旧版格式：完整帧
                full_frame = received_data['regions']['full']
                output = self.reconstruction_model.upscale(full_frame)
            else:
                raise RuntimeError("没有可用的图像数据")
        else:
            # 使用模型重建完整帧
            # 检查模型是否实现了reconstruct_frame方法
            if hasattr(self.reconstruction_model, 'reconstruct_frame'):
                output = self.reconstruction_model.reconstruct_frame(
                    regions=regions,
                    masks=masks,
                    metadata=parsed_meta,
                    flow=flow
                )
            else:
                # 如果模型没有实现reconstruct_frame，使用默认实现
                # 先合并所有区域
                if 'roi' in regions:
                    ref_h, ref_w = regions['roi'].shape[:2]
                elif 'mid' in regions:
                    ref_h, ref_w = regions['mid'].shape[:2]
                elif 'edge' in regions:
                    ref_h, ref_w = regions['edge'].shape[:2]
                else:
                    raise RuntimeError("没有可用的区域数据")
                
                # 创建输出帧
                output = np.zeros((ref_h, ref_w, 3), dtype=np.float32)
                
                # 重建各个区域
                for region_name in ['roi', 'mid', 'edge']:
                    if region_name in regions:
                        region = regions[region_name]
                        mask = masks.get(region_name)
                        
                        # 重建区域
                        reconstructed = self.reconstruction_model.upscale_region(
                            region, target_size=(ref_h, ref_w), flow=flow
                        )
                        
                        # 融合到输出
                        if mask is not None:
                            # 确保mask尺寸匹配
                            if mask.shape[:2] != (ref_h, ref_w):
                                import cv2
                                mask = cv2.resize(mask, (ref_w, ref_h), interpolation=cv2.INTER_LINEAR)
                            mask_3d = mask[..., None] if len(mask.shape) == 2 else mask
                            output = output * (1 - mask_3d) + reconstructed.astype(np.float32) * mask_3d
                        else:
                            # 如果没有掩码，直接覆盖（这种情况不应该发生）
                            output = reconstructed.astype(np.float32)
                
                output = np.clip(output, 0, 255).astype(np.uint8)
        
        # 时域融合（如果启用）
        if self.use_temporal_fusion and self.temporal_fusion is not None:
            warped = self.temporal_fusion.reproject(output, self.flow_model)
            fused = self.temporal_fusion.fuse(output, warped)
            self.temporal_fusion.add_frame(fused, parsed_meta)
            output = fused

        # 计算评估指标
        metrics = {}
        if metadata.get("gt") is not None:
            metrics = calculate_metrics(output, metadata["gt"])

        return {
            "frame_id": parsed_meta.get("frame_id", -1),
            "scene": parsed_meta.get("scene"),
            "orig_name": parsed_meta.get("orig_name"),
            "gaze_x": parsed_meta.get("gaze_x"),
            "gaze_y": parsed_meta.get("gaze_y"),
            "reconstructed": output,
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




