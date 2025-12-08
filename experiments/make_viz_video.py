"""
将重建序列与GT序列可视化为视频：
- 上方：重建帧 + 注视点白点
- 下方：GT帧 + 注视点白点
可指定帧率，未指定则使用 TRANSMISSION 配置的 fps。
"""

import argparse
from pathlib import Path
import cv2
import numpy as np

from src.utils.config import TRANSMISSION


def draw_gaze_dot(img: np.ndarray, gaze_x: float, gaze_y: float, color=(255, 255, 255)) -> np.ndarray:
    h, w = img.shape[:2]
    cx, cy = int(gaze_x * w), int(gaze_y * h)
    out = img.copy()
    cv2.circle(out, (cx, cy), 5, color, thickness=-1, lineType=cv2.LINE_AA)
    return out


def main():
    parser = argparse.ArgumentParser(description="将重建与GT合成对比视频，标注注视点")
    parser.add_argument("--results_dir", type=str, default="./results", help="结果根目录")
    parser.add_argument("--scene", type=str, required=True, help="场景名，例如 alley_1")
    parser.add_argument("--track", type=str, default=None, help="轨道名，可用于过滤输出目录")
    parser.add_argument("--run_dir", type=str, default=None,
                        help="指定具体运行目录（包含 reconstructed/ 和 metrics.json）。若未指定，将在 results_dir 下自动匹配 scene(+track) 的最新目录。")
    parser.add_argument("--gt_path", type=str, default="./data/Sintel/training/final", help="GT路径根目录（final）")
    parser.add_argument("--fps", type=float, default=None, help="输出视频帧率，未指定则用配置 fps")
    parser.add_argument("--output", type=str, default=None, help="输出视频路径，默认 results/<scene>/viz.mp4")
    parser.add_argument("--smooth", type=float, default=0.7, help="注视点平滑系数(0-1, 越大越平滑)")
    args = parser.parse_args()

    fps = args.fps if args.fps is not None else TRANSMISSION.get("fps", 30)

    # 解析运行目录
    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        # 自动匹配 results_dir 下 scene 开头的目录，若提供 track 则过滤包含 _track_
        candidates = []
        for p in Path(args.results_dir).iterdir():
            if not p.is_dir():
                continue
            name = p.name
            if not name.startswith(args.scene):
                continue
            if args.track and (f"_{args.track}_" not in name):
                continue
            candidates.append(p)
        if not candidates:
            raise FileNotFoundError(f"未找到匹配的运行目录，scene={args.scene}, track={args.track}")
        # 选最新修改时间
        run_dir = sorted(candidates, key=lambda x: x.stat().st_mtime, reverse=True)[0]

    recon_dir = run_dir / "reconstructed"
    meta_file = run_dir / "metrics.json"  # 包含 gaze 和 orig_name
    gt_dir = Path(args.gt_path) / args.scene
    out_path = Path(args.output) if args.output else run_dir / "viz.mp4"

    # 收集重建帧列表（按文件名排序）
    frames = sorted(recon_dir.glob("*.png"))
    if not frames:
        raise FileNotFoundError(f"未找到重建帧: {recon_dir}")

    # 尝试加载 metrics.json 获取 gaze
    gaze_map = {}
    if meta_file.exists():
        import json
        data = json.loads(meta_file.read_text())
        for m in data:
            name = m.get("orig_name", f"frame_{m.get('frame_id', 0):05d}.png")
            gaze_map[name] = (m.get("gaze_x", 0.5), m.get("gaze_y", 0.5))

    # 确定尺寸
    sample = cv2.imread(str(frames[0]))
    h, w = sample.shape[:2]
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h * 2),  # 上下拼接
    )

    prev_gaze = (0.5, 0.5)
    alpha = float(args.smooth)

    for f in frames:
        name = f.name
        rec = cv2.imread(str(f))
        if rec is None:
            continue
        rec = cv2.cvtColor(rec, cv2.COLOR_BGR2RGB)
        raw_gaze = gaze_map.get(name, prev_gaze)
        gx = alpha * prev_gaze[0] + (1 - alpha) * raw_gaze[0]
        gy = alpha * prev_gaze[1] + (1 - alpha) * raw_gaze[1]
        prev_gaze = (gx, gy)
        rec = draw_gaze_dot(rec, gx, gy)

        gt_path = gt_dir / name
        gt = cv2.imread(str(gt_path))
        if gt is None:
            # 尝试四位编号
            try:
                fid = int(Path(name).stem.split("_")[1])
                alt = gt_dir / f"frame_{fid:04d}.png"
                gt = cv2.imread(str(alt))
            except Exception:
                gt = None
        if gt is None:
            gt = np.zeros_like(rec)
        else:
            gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
            gt = draw_gaze_dot(gt, gx, gy)

        # 拼接并写入
        stacked = np.concatenate([rec, gt], axis=0)
        stacked_bgr = cv2.cvtColor(stacked, cv2.COLOR_RGB2BGR)
        writer.write(stacked_bgr)

    writer.release()
    print(f"可视化视频已输出：{out_path}，fps={fps}")


if __name__ == "__main__":
    main()

