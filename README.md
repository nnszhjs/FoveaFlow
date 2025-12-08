# 🏛️ Project Aether: 深度注视点混合流重建系统
## Deep Hybrid-Foveated Video Reconstruction System

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Unity 2021.3+](https://img.shields.io/badge/Unity-2021.3+-black.svg)](https://unity.com/)

## 📖 项目简介

受 Steam VR 头显的注视点渲染（Foveated Rendering）技术启发，本项目旨在解决**有限带宽环境下的高质量视频串流**问题。通过深度学习技术，实现基于视线焦点的自适应分辨率分配与重建系统。

### ✨ 核心特性

- 🎯 **动态分辨率分配**：根据视线焦点（鼠标位置）动态调整画面不同区域的分辨率
- 📡 **带宽约束优化**：在固定码率限制下，最大化视觉质量
- 🔄 **时域一致性**：利用时域重投影技术，保证帧间平滑过渡
- 🤖 **深度学习重建**：使用神经网络重建低分辨率区域，恢复细节
- 🔮 **视线预测**：预测未来帧的焦点位置，提前优化资源分配

### 🏗️ 技术架构

- **混合流传输（Hybrid Stream）**：ROI（感兴趣区域）高分辨率 + 背景低分辨率
- **时域重投影（Temporal Reprojection）**：利用历史帧信息提升质量
- **端到端优化**：从编码到重建的完整深度学习流水线

## 📚 文档

- **[快速开始 (QUICKSTART.md)](./QUICKSTART.md)** - 5分钟快速上手
- **[使用指南 (USAGE.md)](./USAGE.md)** - 完整的使用指南，包括训练、推理、评估等
- **[完整技术蓝图 (BLUEPRINT_V2.md)](./BLUEPRINT_V2.md)** - 详细的技术架构、算法设计和实现方案（三流架构版）
- **[改动说明 (CHANGES.md)](./CHANGES.md)** - 重构改动说明
- **[修复说明 (FIXES.md)](./FIXES.md)** - 代码修复总结

## 🚀 快速开始

### 环境要求

- **Python**: 3.8+
- **PyTorch**: 1.12+
- **CUDA**: 11.6+ (可选，用于 GPU 加速)

### 安装步骤

```bash
# 克隆仓库
git clone https://github.com/yourusername/FoveaFlow.git
cd FoveaFlow

# 创建虚拟环境（推荐）
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# 或 .venv\Scripts\activate  # Windows

# 安装 Python 依赖
pip install torch torchvision opencv-python numpy tensorboard tqdm
```

### 快速测试（无学习方法）

```bash
# 使用双三次插值快速测试
python experiments/run_pipeline.py \
  --data_path ./data/Sintel/training \
  --scene alley_1 \
  --num_frames 10 \
  --model_type bicubic \
  --output_dir ./results
```

**详细使用指南请查看 [USAGE.md](./USAGE.md)**

## 📁 项目结构

```
FoveaFlow/
├── BLUEPRINT_V2.md      # 完整技术蓝图文档（三流架构版）
├── CHANGES.md            # 重构改动说明
├── README.md             # 项目说明
├── requirements.txt      # Python 依赖
├── unity/                # Unity 项目
├── python/               # Python 深度学习端
├── data/                 # 数据集
├── checkpoints/          # 模型检查点
└── experiments/          # 实验脚本
```

## 🎯 使用场景

- VR/AR 头显串流优化
- 云游戏低延迟传输
- 视频会议带宽优化
- 远程桌面高质量传输

## 📊 性能目标

- **PSNR**: > 30 dB
- **SSIM**: > 0.90
- **实时性能**: > 50 FPS
- **码率节省**: > 60%

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](./LICENSE) 文件

## 👥 作者

Project Aether Team

---

**注意**: 本项目为深度学习课程期末大作业，详细的技术实现方案请参考 [BLUEPRINT_V2.md](./BLUEPRINT_V2.md)