"""
评估脚本
计算重建质量指标
"""

import argparse
from pathlib import Path
import json
import cv2
import numpy as np

from src.reconstruction.utils.metrics import calculate_metrics


def main():
    parser = argparse.ArgumentParser(description='评估重建结果')
    parser.add_argument('--results_dir', type=str, default='./results',
                       help='结果目录')
    parser.add_argument('--gt_path', type=str, default='./data/Sintel/training/final',
                       help='Ground Truth路径')
    parser.add_argument('--scene', type=str, default=None,
                       help='指定场景名，不指定则遍历结果目录下的所有场景子目录')
    
    args = parser.parse_args()
    
    results_root = Path(args.results_dir)
    gt_root = Path(args.gt_path)

    # 场景列表
    if args.scene:
        scenes = [args.scene]
    else:
        scenes = sorted([p.name for p in results_root.iterdir() if p.is_dir()])

    all_metrics = []

    for scene in scenes:
        scene_metrics = []
        recon_dir = results_root / scene / "reconstructed"
        if not recon_dir.exists():
            continue
        gt_scene_dir = gt_root / scene
        for img_path in sorted(recon_dir.glob("frame_*.png")):
            # 直接使用重建帧文件名与 GT 对齐
            fname = img_path.name
            # 如果命名仍是 frame_00000 这种，可以回退解析数字，否则直接匹配文件名
            try:
                frame_id = int(img_path.stem.split("_")[1])
            except Exception:
                frame_id = None
            recon = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            gt_path = gt_scene_dir / fname
            if not gt_path.exists() and frame_id is not None:
                gt_path = gt_scene_dir / f"frame_{frame_id:04d}.png"
            if not gt_path.exists():
                continue
            gt = cv2.cvtColor(cv2.imread(str(gt_path)), cv2.COLOR_BGR2RGB)
            m = calculate_metrics(recon, gt)
            if frame_id is not None:
                m["frame_id"] = frame_id
            m["scene"] = scene
            scene_metrics.append(m)
            all_metrics.append(m)

        if scene_metrics:
            report_path = results_root / scene / "metrics_eval.json"
            with open(report_path, "w") as f:
                json.dump(scene_metrics, f, indent=2)

    if all_metrics:
        def avg(key):
            vals = [m[key] for m in all_metrics if key in m]
            return sum(vals) / len(vals) if vals else None
        summary = {
            "num_frames": len(all_metrics),
            "psnr_avg": avg("psnr"),
            "ssim_avg": avg("ssim"),
        }
        summary_path = results_root / "metrics_eval_summary.json"
        with open(summary_path, "w") as f:
            json.dump({"summary": summary, "metrics": all_metrics}, f, indent=2)
        print(f"评估完成！共评估 {len(all_metrics)} 帧，汇总保存在 {summary_path}")
    else:
        print("未找到可评估的重建结果。")


if __name__ == '__main__':
    main()




