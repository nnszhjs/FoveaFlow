"""
训练baseline注视点超分辨率模型
"""

import argparse
import json
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np

from src.models.baseline import create_model
from src.models.enhanced import create_enhanced_model
from src.datasets.foveated_dataset import FoveatedDataset
from src.datasets.direct_dataset import DirectFoveatedDataset
from src.reconstruction.utils.metrics import calculate_psnr, calculate_ssim
from src.utils.scene_utils import list_available_scenes, parse_scene_list, validate_scenes


def train_epoch(model, dataloader, criterion, optimizer, device, use_gaze=True):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for batch in dataloader:
        input_img = batch["input"].to(device)
        target_img = batch["target"].to(device)
        gaze = batch.get("gaze", None)
        flow = batch.get("flow", None)
        normal = batch.get("normal", None)
        depth = batch.get("depth", None)
        
        if gaze is not None:
            gaze = gaze.to(device)
        if flow is not None:
            flow = flow.to(device)
        if normal is not None:
            normal = normal.to(device)
        if depth is not None:
            depth = depth.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        
        # 根据模型类型调用
        if hasattr(model, 'use_flow'):  # enhanced模型
            output = model(input_img, gaze=gaze, flow=flow, normal=normal, depth=depth)
        elif hasattr(model, 'model'):  # BaselineSRWrapper包装器
            # 包装器内部有model属性
            if use_gaze and gaze is not None:
                output = model(input_img, gaze)
            else:
                output = model(input_img, None)
        else:  # 直接的baseline模型
            if use_gaze and gaze is not None:
                output = model(input_img, gaze)
            else:
                output = model(input_img, None)
        
        # 计算损失
        loss = criterion(output, target_img)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    return avg_loss


def validate(model, dataloader, criterion, device, use_gaze=True):
    """验证"""
    model.eval()
    total_loss = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    num_samples = 0
    
    with torch.no_grad():
        for batch in dataloader:
            input_img = batch["input"].to(device)
            target_img = batch["target"].to(device)
            gaze = batch.get("gaze", None)
            flow = batch.get("flow", None)
            normal = batch.get("normal", None)
            depth = batch.get("depth", None)
            
            if gaze is not None:
                gaze = gaze.to(device)
            if flow is not None:
                flow = flow.to(device)
            if normal is not None:
                normal = normal.to(device)
            if depth is not None:
                depth = depth.to(device)
            
            # 前向传播
            if hasattr(model, 'use_flow'):  # enhanced模型
                output = model(input_img, gaze=gaze, flow=flow, normal=normal, depth=depth)
            elif hasattr(model, 'model'):  # BaselineSRWrapper包装器
                if use_gaze and gaze is not None:
                    output = model(input_img, gaze)
                else:
                    output = model(input_img, None)
            else:  # 直接的baseline模型
                if use_gaze and gaze is not None:
                    output = model(input_img, gaze)
                else:
                    output = model(input_img, None)
            
            # 计算损失
            loss = criterion(output, target_img)
            total_loss += loss.item()
            
            # 计算PSNR和SSIM（需要反归一化到[0, 1]）
            output_np = (output.cpu().numpy() + 1.0) / 2.0  # [-1, 1] -> [0, 1]
            target_np = (target_img.cpu().numpy() + 1.0) / 2.0
            
            # 转换为uint8
            output_np = np.clip(output_np * 255, 0, 255).astype(np.uint8)
            target_np = np.clip(target_np * 255, 0, 255).astype(np.uint8)
            
            batch_size = output_np.shape[0]
            for i in range(batch_size):
                psnr = calculate_psnr(output_np[i].transpose(1, 2, 0), 
                                     target_np[i].transpose(1, 2, 0))
                ssim = calculate_ssim(output_np[i].transpose(1, 2, 0), 
                                     target_np[i].transpose(1, 2, 0))
                total_psnr += psnr
                total_ssim += ssim
                num_samples += 1
    
    avg_loss = total_loss / len(dataloader) if len(dataloader) > 0 else 0.0
    avg_psnr = total_psnr / num_samples if num_samples > 0 else 0.0
    avg_ssim = total_ssim / num_samples if num_samples > 0 else 0.0
    
    return avg_loss, avg_psnr, avg_ssim


def main():
    parser = argparse.ArgumentParser(description='训练注视点超分辨率模型')
    parser.add_argument('--data_path', type=str, default='./data/Sintel/training',
                       help='Sintel数据集路径（用于直接数据采集）')
    parser.add_argument('--results_dir', type=str, default=None,
                       help='results根目录（如果使用已处理的数据）')
    parser.add_argument('--gt_root', type=str, default='./data/Sintel/training/final',
                       help='GT根目录')
    parser.add_argument('--scene', type=str, default=None,
                       help='场景名（单个场景或逗号分隔的多个场景，如 "alley_1" 或 "alley_1,bamboo_1"），None表示使用所有场景')
    parser.add_argument('--list_scenes', action='store_true',
                       help='列出所有可用场景并退出')
    parser.add_argument('--use_direct', action='store_true', default=True,
                       help='直接从数据采集流获取数据（推荐）')
    parser.add_argument('--gaze_mode', type=str, default='random',
                       help='注视点生成模式（仅用于use_direct模式）')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='批大小')
    parser.add_argument('--epochs', type=int, default=50,
                       help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='学习率')
    parser.add_argument('--use_gaze', action='store_true', default=True,
                       help='是否使用注视点条件')
    parser.add_argument('--no_gaze', dest='use_gaze', action='store_false',
                       help='不使用注视点条件')
    parser.add_argument('--use_flow', action='store_true', default=False,
                       help='是否使用光流')
    parser.add_argument('--use_normal', action='store_true', default=False,
                       help='是否使用法线')
    parser.add_argument('--use_depth', action='store_true', default=False,
                       help='是否使用深度')
    parser.add_argument('--model_type', type=str, default='baseline',
                       choices=['baseline', 'enhanced'],
                       help='模型类型：baseline或enhanced')
    parser.add_argument('--sintel_root', type=str, default='./data/Sintel',
                       help='Sintel数据集根目录（用于加载flow/depth/normal，仅用于results_dir模式）')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints/baseline',
                       help='检查点保存目录')
    parser.add_argument('--resume', type=str, default=None,
                       help='恢复训练的检查点路径')
    parser.add_argument('--val_split', type=float, default=0.2,
                       help='验证集比例')
    
    args = parser.parse_args()
    
    # 列出可用场景
    if args.list_scenes:
        scenes = list_available_scenes(args.data_path)
        print(f"\n可用场景（共 {len(scenes)} 个）：")
        for i, scene in enumerate(scenes, 1):
            print(f"  {i}. {scene}")
        print()
        return
    
    # 解析场景列表
    scenes = parse_scene_list(args.scene)
    
    # 验证场景（如果指定了场景）
    if scenes:
        valid_scenes, invalid_scenes = validate_scenes(args.data_path, scenes)
        if invalid_scenes:
            available = list_available_scenes(args.data_path)
            print(f"警告：以下场景不存在: {', '.join(invalid_scenes)}")
            print(f"可用场景: {', '.join(available)}")
            if not valid_scenes:
                print("错误：没有有效的场景，退出")
                return
            scenes = valid_scenes
            print(f"使用场景: {', '.join(scenes)}")
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建数据集
    print("加载数据集...")
    if args.use_direct:
        # 直接从数据采集流获取数据（推荐）
        print("使用直接数据采集模式...")
        full_dataset = DirectFoveatedDataset(
            data_path=args.data_path,
            gt_root=args.gt_root,
            scene=args.scene if scenes is None else None,  # 向后兼容
            scenes=scenes,  # 使用解析后的场景列表
            gaze_mode=args.gaze_mode,
            use_gaze=args.use_gaze,
            use_flow=args.use_flow,
            use_normal=args.use_normal,
            use_depth=args.use_depth,
        )
    else:
        # 从results目录加载已处理的数据（旧方式）
        if args.results_dir is None:
            raise ValueError("使用results_dir模式时必须指定--results_dir")
        print("使用results目录模式...")
        full_dataset = FoveatedDataset(
            results_dir=args.results_dir,
            gt_root=args.gt_root,
            scene=args.scene,
            use_gaze=args.use_gaze,
            use_flow=args.use_flow,
            use_normal=args.use_normal,
            use_depth=args.use_depth,
            sintel_root=args.sintel_root
        )
    
    # 划分训练集和验证集
    dataset_size = len(full_dataset)
    val_size = int(args.val_split * dataset_size)
    train_size = dataset_size - val_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )
    
    print(f"训练集: {train_size} 样本, 验证集: {val_size} 样本")
    
    # 数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2
    )
    
    # 创建模型
    print("创建模型...")
    if args.model_type == 'enhanced':
        model = create_enhanced_model(
            use_gaze=args.use_gaze,
            use_flow=args.use_flow,
            use_normal=args.use_normal,
            use_depth=args.use_depth
        ).to(device)
    else:
        # Baseline模型：创建包装器（已经继承nn.Module，支持to()方法）
        model = create_model(use_gaze=args.use_gaze, use_gpu=(device.type == 'cuda'))
        model.to(device)  # 移动到设备
        model.train()  # 设置为训练模式
    print(f"模型类型: {args.model_type}")
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    # 损失函数和优化器
    criterion = nn.L1Loss()  # L1损失，对超分辨率任务效果好
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    
    # 恢复训练
    start_epoch = 0
    best_psnr = 0.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        # 处理BaselineSRWrapper的state_dict（需要从model.model加载）
        if hasattr(model, 'model'):
            # 如果是包装器，需要从model.model加载
            model.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        else:
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        best_psnr = checkpoint.get('best_psnr', 0.0)
        print(f"从epoch {start_epoch}恢复训练")
    
    # TensorBoard
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(checkpoint_dir / "logs"))
    
    # 训练循环
    print("开始训练...")
    for epoch in range(start_epoch, args.epochs):
        # 训练
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, args.use_gaze)
        
        # 验证
        val_loss, val_psnr, val_ssim = validate(model, val_loader, criterion, device, args.use_gaze)
        
        # 学习率调度
        scheduler.step()
        
        # 记录
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Val', val_loss, epoch)
        writer.add_scalar('PSNR/Val', val_psnr, epoch)
        writer.add_scalar('SSIM/Val', val_ssim, epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
        
        print(f"Epoch {epoch+1}/{args.epochs}: "
              f"Train Loss: {train_loss:.4f}, "
              f"Val Loss: {val_loss:.4f}, "
              f"Val PSNR: {val_psnr:.2f}dB, "
              f"Val SSIM: {val_ssim:.4f}")
        
        # 保存检查点
        # 处理BaselineSRWrapper的state_dict
        if hasattr(model, 'model'):
            # 如果是包装器，保存内部模型的state_dict
            model_state_dict = model.model.state_dict()
        else:
            model_state_dict = model.state_dict()
        
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model_state_dict,
            'optimizer_state_dict': optimizer.state_dict(),
            'best_psnr': best_psnr,
            'val_psnr': val_psnr,
            'val_ssim': val_ssim
        }
        
        # 保存最新检查点
        torch.save(checkpoint, checkpoint_dir / "latest.pth")
        
        # 保存最佳模型
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            checkpoint['best_psnr'] = best_psnr
            torch.save(checkpoint, checkpoint_dir / "best.pth")
            print(f"保存最佳模型 (PSNR: {best_psnr:.2f}dB)")
    
    writer.close()
    print("训练完成！")


if __name__ == '__main__':
    main()

