import matplotlib.pyplot as plt
from dataset import SintelStreamingDataset
import numpy as np

# 1. 实例化 Dataset
# 这里的路径改成你实际解压的路径
dataset = SintelStreamingDataset(root_dir='./data/Sintel/training')

# 2. 读取一个样本
sample = dataset[100] # 随便取第100帧

# 3. 可视化
rgb = sample['input_rgb'].permute(1, 2, 0).numpy()
normal = sample['normal'].permute(1, 2, 0).numpy()
# 法线有负数，可视化时转到 0-1
normal_vis = (normal * 0.5 + 0.5)

plt.figure(figsize=(10, 5))

plt.subplot(1, 3, 1)
plt.title("RGB Input")
plt.imshow(rgb)

plt.subplot(1, 3, 2)
plt.title("Calculated Normal")
plt.imshow(normal_vis)

plt.subplot(1, 3, 3)
plt.title("Depth (Log scale)")
# 深度图通常太暗，取个对数看清楚点
plt.imshow(np.log1p(sample['depth'].squeeze().numpy()), cmap='plasma')

plt.show()