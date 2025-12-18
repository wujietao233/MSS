"""
已知同级文件夹下有csv文件：results_train.csv，该文件如下所示：

train_time,iter,total_loss,time,last_time,data_time,last_data_time,lr,max_mem_MB
2025-11-21_03:59:09,19,0.1804,0.2922,0.298,0.0138,0.002,0.0002,16831
2025-11-21_03:59:09,39,0.0916,0.292,0.2907,0.002,0.0024,0.0002,16831
2025-11-21_03:59:09,59,0.05894,0.2922,0.2917,0.0021,0.0021,0.0002,16831

请你编写代码，绘制1行2列的训练图像，两张图的横坐标都是iter，纵坐标分别是total_loss和lr，在全图标题处（非子图标题）应指明模型的train_time和max_mem_MB，结果保存为图片，文件名为image_results_train1.png

使用以下设置：

home = os.path.expanduser("~")
font_path = os.path.join(home, ".fonts", "Times New Roman.ttf")
fm.fontManager.addfont(font_path)
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams['figure.dpi'] = 300  # 设置全局DPI
plt.rcParams['axes.unicode_minus'] = False  # 显示负号

plt.tight_layout()
"""

import os
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import pandas as pd

# 字体设置
home = os.path.expanduser("~")
font_path = os.path.join(home, ".fonts", "Times New Roman.ttf")
fm.fontManager.addfont(font_path)
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams['figure.dpi'] = 300
plt.rcParams['axes.unicode_minus'] = False

# 读取 CSV
df = pd.read_csv("results_train.csv")

# 取第一行的 train_time 和 max_mem_MB，用于标题
train_time = df.iloc[0]["train_time"]
max_mem_MB = df.iloc[0]["max_mem_MB"]

# 创建图像（1 行 2 列）
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# ------------ 子图 1：total_loss ------------
axes[0].plot(df["iter"], df["total_loss"])
axes[0].set_title("Total Loss")
axes[0].set_xlabel("iter")
axes[0].set_ylabel("total_loss")
axes[0].grid(True, linestyle="--", alpha=0.5)

# ------------ 子图 2：learning rate ------------
axes[1].plot(df["iter"], df["lr"])
axes[1].set_title("Learning Rate")
axes[1].set_xlabel("iter")
axes[1].set_ylabel("lr")
axes[1].grid(True, linestyle="--", alpha=0.5)

# 全图标题
fig.suptitle(f"Train Time: {train_time}   |   Max Memory: {max_mem_MB} MB", fontsize=14)

plt.tight_layout()

# 保存图片
plt.savefig("image_results_train1.png")
plt.close()

print("图像已保存为 image_results_train1.png")
