"""
统一的数据加载和传输接口
模型根据需要选择需要什么数据
"""

from typing import Dict, Set, Optional, Any
import numpy as np


class DataInterface:
    """
    统一的数据接口
    提供可复用的数据加载和传输接口，模型根据需要选择数据
    """
    
    def __init__(self, required_data_types: Optional[Set[str]] = None):
        """
        初始化数据接口
        
        Args:
            required_data_types: 需要的数据类型集合
                - 'roi': ROI区域图像
                - 'mid': 中间区域图像
                - 'edge': 边缘区域图像
                - 'flow': 光流数据
                - 'depth': 深度数据（可选）
                - 'normal': 法线数据（可选）
        """
        self.required_data_types = required_data_types or set()
    
    def get_data(self, data_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        根据需求从数据字典中提取需要的数据
        
        Args:
            data_dict: 包含所有可用数据的字典
            
        Returns:
            只包含需要数据的字典
        """
        result = {}
        
        # 提取区域数据
        if 'roi' in self.required_data_types:
            if 'regions' in data_dict and 'roi' in data_dict['regions']:
                result['roi'] = data_dict['regions']['roi']
            if 'masks' in data_dict and 'roi' in data_dict['masks']:
                result['roi_mask'] = data_dict['masks']['roi']
        
        if 'mid' in self.required_data_types:
            if 'regions' in data_dict and 'mid' in data_dict['regions']:
                result['mid'] = data_dict['regions']['mid']
            if 'masks' in data_dict and 'mid' in data_dict['masks']:
                result['mid_mask'] = data_dict['masks']['mid']
        
        if 'edge' in self.required_data_types:
            if 'regions' in data_dict and 'edge' in data_dict['regions']:
                result['edge'] = data_dict['regions']['edge']
            if 'masks' in data_dict and 'edge' in data_dict['masks']:
                result['edge_mask'] = data_dict['masks']['edge']
        
        # 提取光流数据
        if 'flow' in self.required_data_types:
            if 'flow' in data_dict and data_dict['flow'] is not None:
                result['flow'] = data_dict['flow']
        
        # 提取其他数据
        if 'depth' in self.required_data_types:
            if 'depth' in data_dict:
                result['depth'] = data_dict['depth']
        
        if 'normal' in self.required_data_types:
            if 'normal' in data_dict:
                result['normal'] = data_dict['normal']
        
        # 总是包含元数据
        if 'metadata' in data_dict:
            result['metadata'] = data_dict['metadata']
        
        return result
    
    def set_required_data_types(self, data_types: Set[str]):
        """设置需要的数据类型"""
        self.required_data_types = data_types
    
    def add_required_data_type(self, data_type: str):
        """添加需要的数据类型"""
        self.required_data_types.add(data_type)
    
    def remove_required_data_type(self, data_type: str):
        """移除不需要的数据类型"""
        self.required_data_types.discard(data_type)

