"""
数据包构建器
将压缩后的图像和元数据封装为数据包
支持区域划分传输和光流数据传输
"""

import struct
import json
import pickle
import numpy as np
from typing import Dict, Tuple, Optional


class PacketBuilder:
    """数据包构建器 - 支持区域数据和光流数据"""
    
    # 新版包头: frame_id(uint32) + timestamp(float64) + flags(uint32) + num_regions(uint8) + flow_size(uint32) + meta_size(uint32)
    # flags: bit0=has_flow, bit1-7保留
    HEADER_SIZE = 4 + 8 + 4 + 1 + 4 + 4
    
    def build(self, compressed_data: bytes, metadata: Dict) -> bytes:
        """
        构建数据包（旧版接口，保持兼容）
        
        Args:
            compressed_data: 压缩后的图像数据
            metadata: 元数据
            
        Returns:
            完整的数据包（字节流）
        """
        meta_bytes = json.dumps(metadata).encode('utf-8')
        frame_id = metadata.get("frame_id", 0)
        timestamp = float(metadata.get("timestamp", 0.0))
        data_size = len(compressed_data)
        meta_size = len(meta_bytes)

        header = struct.pack('>IdII', frame_id, timestamp, data_size, meta_size)
        return header + compressed_data + meta_bytes
    
    def build_regions(self, compressed_regions: Dict[str, bytes],
                     flow: Optional[np.ndarray],
                     metadata: Dict) -> bytes:
        """
        构建区域数据包（新版接口）
        
        数据包格式:
        [Header: 25 bytes]
        - frame_id: uint32 (4 bytes)
        - timestamp: float64 (8 bytes)
        - flags: uint32 (4 bytes) - bit0=has_flow
        - num_regions: uint8 (1 byte) - 区域数量
        - flow_size: uint32 (4 bytes) - 光流数据大小（如果有）
        - meta_size: uint32 (4 bytes) - 元数据大小
        [Payload: variable]
        - region_data: 各区域压缩数据（按顺序：roi, mid, edge）
          - region_type: uint8 (1 byte) - 区域类型标识
          - region_size: uint32 (4 bytes) - 区域数据大小
          - region_data: bytes - 压缩图像数据
          - mask_size: uint32 (4 bytes) - 掩码大小（如果存在）
          - mask_data: bytes - 掩码数据（如果存在）
        - flow_data: 光流数据（pickle序列化，如果flags指示存在）
        - metadata: JSON bytes
        
        Args:
            compressed_regions: 压缩后的区域数据字典 {'roi': bytes, 'mid': bytes, 'edge': bytes, ...}
            flow: 光流数据 (H, W, 2), float32，可选
            metadata: 元数据
            
        Returns:
            完整的数据包（字节流）
        """
        frame_id = metadata.get("frame_id", 0)
        timestamp = float(metadata.get("timestamp", 0.0))
        
        # 序列化光流
        flow_bytes = b''
        flags = 0
        if flow is not None:
            flags |= 0x01  # has_flow
            flow_bytes = pickle.dumps(flow)
        
        # 构建区域数据
        region_data_list = []
        region_types = {'roi': 0, 'mid': 1, 'edge': 2}
        
        for region_name in ['roi', 'mid', 'edge']:
            if region_name in compressed_regions:
                region_bytes = compressed_regions[region_name]
                mask_key = f'{region_name}_mask'
                mask = compressed_regions.get(mask_key)
                
                # 区域类型
                region_type = region_types.get(region_name, 255)
                region_data_list.append(struct.pack('>B', region_type))
                
                # 区域数据大小
                region_data_list.append(struct.pack('>I', len(region_bytes)))
                region_data_list.append(region_bytes)
                
                # 掩码（如果存在）
                if mask is not None:
                    mask_bytes = pickle.dumps(mask)
                    region_data_list.append(struct.pack('>I', len(mask_bytes)))
                    region_data_list.append(mask_bytes)
                else:
                    region_data_list.append(struct.pack('>I', 0))
        
        num_regions = len([r for r in ['roi', 'mid', 'edge'] if r in compressed_regions])
        all_region_data = b''.join(region_data_list)
        
        # 元数据
        meta_bytes = json.dumps(metadata).encode('utf-8')
        
        # 构建包头
        header = struct.pack('>IdIBII',
                            frame_id,
                            timestamp,
                            flags,
                            num_regions,
                            len(flow_bytes),
                            len(meta_bytes))
        
        return header + all_region_data + flow_bytes + meta_bytes
    
    def parse(self, packet: bytes) -> Tuple[Dict, bytes]:
        """
        解析数据包（旧版接口，保持兼容）
        
        Args:
            packet: 数据包字节流
            
        Returns:
            (metadata, compressed_data) 元数据和压缩图像数据
        """
        if len(packet) < self.HEADER_SIZE:
            raise ValueError("数据包长度不足")
        frame_id, timestamp, data_size, meta_size = struct.unpack('>IdII', packet[:self.HEADER_SIZE])
        expected_len = self.HEADER_SIZE + data_size + meta_size
        if len(packet) < expected_len:
            raise ValueError("数据包内容不完整")

        img_bytes = packet[self.HEADER_SIZE:self.HEADER_SIZE + data_size]
        meta_bytes = packet[self.HEADER_SIZE + data_size:self.HEADER_SIZE + data_size + meta_size]
        metadata = json.loads(meta_bytes.decode('utf-8'))
        # 覆盖重要字段，确保一致
        metadata.update({"frame_id": frame_id, "timestamp": timestamp})
        return metadata, img_bytes
    
    def parse_regions(self, packet: bytes) -> Dict:
        """
        解析区域数据包（新版接口）
        
        Args:
            packet: 数据包字节流
            
        Returns:
            包含区域数据、光流和元数据的字典
        """
        if len(packet) < self.HEADER_SIZE:
            raise ValueError("数据包长度不足")
        
        # 解析包头
        frame_id, timestamp, flags, num_regions, flow_size, meta_size = struct.unpack(
            '>IdIBII', packet[:self.HEADER_SIZE]
        )
        
        has_flow = (flags & 0x01) != 0
        
        offset = self.HEADER_SIZE
        
        # 解析区域数据
        compressed_regions = {}
        region_types = {0: 'roi', 1: 'mid', 2: 'edge'}
        
        for _ in range(num_regions):
            if offset + 1 > len(packet):
                break
            
            region_type = struct.unpack('>B', packet[offset:offset+1])[0]
            offset += 1
            
            if offset + 4 > len(packet):
                break
            
            region_size = struct.unpack('>I', packet[offset:offset+4])[0]
            offset += 4
            
            if offset + region_size > len(packet):
                break
            
            region_name = region_types.get(region_type, f'unknown_{region_type}')
            compressed_regions[region_name] = packet[offset:offset+region_size]
            offset += region_size
            
            # 解析掩码
            if offset + 4 > len(packet):
                break
            
            mask_size = struct.unpack('>I', packet[offset:offset+4])[0]
            offset += 4
            
            if mask_size > 0 and offset + mask_size <= len(packet):
                mask = pickle.loads(packet[offset:offset+mask_size])
                compressed_regions[f'{region_name}_mask'] = mask
                offset += mask_size
        
        # 解析光流
        flow = None
        if has_flow and flow_size > 0:
            if offset + flow_size <= len(packet):
                flow = pickle.loads(packet[offset:offset+flow_size])
                offset += flow_size
        
        # 解析元数据
        if offset + meta_size <= len(packet):
            meta_bytes = packet[offset:offset+meta_size]
            metadata = json.loads(meta_bytes.decode('utf-8'))
            metadata.update({"frame_id": frame_id, "timestamp": timestamp})
        else:
            metadata = {"frame_id": frame_id, "timestamp": timestamp}
        
        return {
            'compressed_regions': compressed_regions,
            'flow': flow,
            'metadata': metadata
        }




