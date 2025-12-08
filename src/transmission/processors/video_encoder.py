"""
视频编码器：尝试使用 H.264 帧间压缩（GOP）以节省带宽。
若环境无可用 H.264 编码器，则返回 None，由上层回退 JPEG。
"""

from typing import Optional, List
from fractions import Fraction

import numpy as np


class VideoEncoder:
    """基于 PyAV 的 H.264 编码器，支持简单 GOP（P/B 帧由编码器内部决定）"""

    def __init__(self, fps: int = 30, gop: int = 30):
        self.fps = fps
        # 传输侧按帧独立传输，强制全 I 帧，避免解码端缺失参考帧
        self.gop = 1
        self.av = None
        self.codec = None
        self.opened = False
        self.frame_count = 0
        # 依次尝试的编码器名称（包含软件与可能的硬件后端）
        # 增加 openh264 以适配部分系统仅内置的编码器
        self.candidate_codecs: List[str] = [
            "libx264", "h264", "libx264rgb", "h264_nvenc", "h264_qsv",
            "libopenh264", "openh264"
        ]
        self.last_error: Optional[str] = None
        try:
            import av  # type: ignore
            self.av = av
        except Exception:
            return

        # 逐个尝试创建编码器
        for name in self.candidate_codecs:
            try:
                self.codec = self.av.CodecContext.create(name, 'w')
                self.last_error = None
                break
            except Exception as e:
                self.codec = None
                self.last_error = str(e)
        # 若全部失败，available() 将返回 False；打印一次提示方便排查环境缺少编码器
        if self.codec is None and self.last_error:
            print(f"[VideoEncoder] H.264 编码器不可用，最后错误: {self.last_error}")

    def available(self) -> bool:
        return self.av is not None and self.codec is not None

    def _ensure_open(self, h: int, w: int):
        """首次编码时设置参数并 open。"""
        if self.codec is None or self.opened:
            return
        try:
            self.codec.width = w
            self.codec.height = h
            self.codec.framerate = Fraction(self.fps, 1)
            self.codec.time_base = Fraction(1, self.fps)
            self.codec.pix_fmt = 'yuv420p'
            self.codec.gop_size = self.gop
            self.codec.max_b_frames = 0  # 低延迟场景，禁用 B 帧
            # 适度的比特率（可按需调整）
            # 粗略码率估计，设一个下限避免过低导致编码失败
            self.codec.bit_rate = max(int(w * h * self.fps * 0.07), 100_000)
            # 兼容老版本 PyAV：options 属性若可写则更新；open() 不传 keyword
            opts = getattr(self.codec, "options", None)
            if isinstance(opts, dict):
                opts.update({"preset": "veryfast", "tune": "zerolatency"})
            self.codec.open()
            self.opened = True
        except Exception as e:
            # 打开失败则标记不可用，后续回退 JPEG
            self.codec = None
            self.last_error = str(e)
            print(f"[VideoEncoder] 打开 H.264 编码器失败: {self.last_error}")

    def encode(self, frame: np.ndarray) -> Optional[bytes]:
        """
        编码单帧为 H.264 码流（未封装容器）
        Args:
            frame: RGB uint8, shape (H, W, 3)
        Returns:
            bytes 或 None（失败）
        """
        if not self.available():
            return None
        try:
            h, w, _ = frame.shape
            self._ensure_open(h, w)
            self.frame_count += 1

            video_frame = self.av.VideoFrame.from_ndarray(frame, format='rgb24').reformat(format='yuv420p')
            # 显式设置时间戳，避免部分后端不产出包
            video_frame.pts = self.frame_count
            video_frame.time_base = Fraction(1, self.fps)
            # 让编码器自行决定 I/P 帧（gop_size=1 已全 I 帧）
            packets = self.codec.encode(video_frame)
            if not packets:
                packets = self.codec.encode(None)
            if not packets:
                return None
            # PyAV 16 移除了 Packet.to_bytes，直接使用 bytes(packet)
            header = bytes(getattr(self.codec, "extradata", b"") or b"")
            return header + b"".join(bytes(p) for p in packets)
        except Exception as e:
            self.last_error = str(e)
            return None

