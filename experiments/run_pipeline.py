"""
运行完整的三流流程
主入口脚本
"""

import argparse
import queue
import threading
from pathlib import Path
import json

import cv2

from src.data_acquisition.pipeline import DataAcquisitionPipeline
from src.transmission.pipeline import TransmissionPipeline
from src.reconstruction.pipeline import ReconstructionPipeline
from src.utils.config import TRANSMISSION

def main():
    parser = argparse.ArgumentParser(description='运行三流流程')
    parser.add_argument('--data_path', type=str, default='./data/Sintel/training',
                       help='Sintel数据集路径')
    parser.add_argument('--num_frames', type=int, default=None,
                       help='处理的帧数（默认全帧）')
    parser.add_argument('--scene', type=str, default=None,
                       help='指定场景名或场景路径（如 alley_1 或 data/.../alley_1），不指定则遍历全部场景')
    parser.add_argument('--output_dir', type=str, default='./results',
                       help='输出目录')
    parser.add_argument('--bandwidth', type=float, default=10,
                       help='带宽（Mbps）')
    parser.add_argument('--gaze_track', type=str, default="track",
                       help='轨道基名（单一模式下多次模拟将加上序号）')
    parser.add_argument('--sim_count', type=int, default=1,
                       help='同一 gaze 模式下模拟次数（>1 将生成多套结果）')
    parser.add_argument('--gaze_mode', type=str, default='random',
                       help='注视点模式：random/fixed/trajectory/saliency/flow')
    parser.add_argument('--gaze_seed_base', type=int, default=42,
                       help='随机模式的基准种子，每个轨道会加上轨道索引')
    parser.add_argument('--model_type', type=str, default='bicubic',
                       choices=['bicubic', 'lanczos', 'baseline', 'esrgan'],
                       help='重建模型类型：bicubic/lanczos/baseline/esrgan')
    
    args = parser.parse_args()
    
    # 创建输出目录
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # 解析场景列表
    if args.scene:
        scene_name = Path(args.scene).name
        scenes = [scene_name]
    else:
        clean_root = Path(args.data_path) / "clean"
        scenes = sorted([p.name for p in clean_root.iterdir() if p.is_dir()])

    all_metrics = []

    for scene in scenes:
        for idx in range(args.sim_count):
            track = f"{args.gaze_track}{idx+1 if args.sim_count > 1 else ''}"
            print(f"===== 处理场景: {scene} | 轨道: {track} =====")
            # 创建队列（顺序执行用无界队列，避免阻塞）
            queue1 = queue.Queue(maxsize=0)  # 采集流 -> 传输流
            queue2 = queue.Queue(maxsize=0)  # 传输流 -> 重建流

            # 输出目录按场景_轨道_时间戳
            from datetime import datetime
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            scene_out = Path(args.output_dir) / f"{scene}_{track}_{stamp}"
            scene_out.mkdir(parents=True, exist_ok=True)

            acquisition_pipeline = DataAcquisitionPipeline(
                args.data_path,
                scene=scene,
                gaze_mode=args.gaze_mode,
                gaze_seed=args.gaze_seed_base + idx,
            )
            transmission_pipeline = TransmissionPipeline(
                bandwidth_mbps=args.bandwidth,
                fps=TRANSMISSION.get("fps", 30),
                codec=TRANSMISSION.get("codec", "jpeg"),
                bandwidth_log_path=str(scene_out / "bandwidth_log.json"),
                compression_quality_roi=TRANSMISSION.get("compression_quality_roi", 95),
                compression_quality_mid=TRANSMISSION.get("compression_quality_mid", 80),
                compression_quality_edge=TRANSMISSION.get("compression_quality_edge", 60),
                required_data_types={'roi', 'mid', 'edge', 'flow'}  # 传输所有区域和光流
            )
            
            # 重建流：支持无学习方法和baseline模型
            # 可以通过model_type参数选择：'bicubic', 'lanczos', 'baseline', 'esrgan'
            reconstruction_pipeline = ReconstructionPipeline(
                model_type=args.model_type,
                sr_model_path='./checkpoints/esrgan/RRDB_ESRGAN_x4.pth' if args.model_type == 'esrgan' else None,
                flow_model_path='./checkpoints/raft/raft-things.pth',
                use_gpu=True,
                required_data_types={'roi', 'mid', 'edge', 'flow'}  # 模型需要的数据类型
            )

            # 回调：保存重建结果
            save_dir = scene_out / "reconstructed"
            save_dir.mkdir(parents=True, exist_ok=True)
            metrics_list = []

            def on_frame(result):
                frame_id = result["frame_id"]
                orig_name = result.get("orig_name", f"frame_{frame_id:05d}.png")
                out_path = save_dir / orig_name
                cv2.imwrite(str(out_path), cv2.cvtColor(result["reconstructed"], cv2.COLOR_RGB2BGR))
                if result.get("metrics"):
                    m = {
                        "frame_id": frame_id,
                        "scene": scene,
                        "track": track,
                        "gaze_x": result.get("gaze_x"),
                        "gaze_y": result.get("gaze_y"),
                        "orig_name": orig_name,
                    }
                    m.update(result["metrics"])
                    metrics_list.append(m)

            # 顺序执行三段流水（简化，不启动线程），使用队列保持接口一致
            print("开始采集流...")
            acquisition_pipeline.run(queue1, num_frames=args.num_frames)
            print("采集完成，开始传输流...")
            transmission_pipeline.run(queue1, queue2)
            print("传输完成，开始重建流...")
            reconstruction_pipeline.run(queue2, output_callback=on_frame)

            # 保存场景+轨道指标
            if metrics_list:
                with open(scene_out / "metrics.json", "w") as f:
                    json.dump(metrics_list, f, indent=2)
                all_metrics.extend(metrics_list)

    # 汇总平均结果（跨场景）
    if all_metrics:
        def avg(key):
            vals = [m[key] for m in all_metrics if key in m]
            return sum(vals) / len(vals) if vals else None
        summary = {
            "num_frames": len(all_metrics),
            "psnr_avg": avg("psnr"),
            "ssim_avg": avg("ssim"),
        }
        with open(Path(args.output_dir) / "metrics_summary.json", "w") as f:
            json.dump({"summary": summary, "metrics": all_metrics}, f, indent=2)

    print("流程运行完成！结果保存在:", args.output_dir)


if __name__ == '__main__':
    main()




