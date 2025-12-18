"""
已知同级文件夹下有csv文件：results_train.csv，该文件如下所示：

train_time,iter,total_loss,time,last_time,data_time,last_data_time,lr,max_mem_MB
2025-11-21_03:59:09,19,0.1804,0.2922,0.298,0.0138,0.002,0.0002,16831
2025-11-21_03:59:09,39,0.0916,0.292,0.2907,0.002,0.0024,0.0002,16831
2025-11-21_03:59:09,59,0.05894,0.2922,0.2917,0.0021,0.0021,0.0002,16831

请你编写代码，绘制1行2列的训练图像，两张图的横坐标都是iter，纵坐标分别是total_loss和lr，在全图标题处（非子图标题）应指明模型的train_time和max_mem_MB，
对于图1，应在右上角（x0、y0、width、height分别是0.55、0.45、0.38、0.45）绘制训练曲线的细节图，控制纵坐标范围在“均值±2方差”的范围内，
此外，图1不仅要绘制损失曲线，还要绘制损失曲线的平滑曲线，每20个点取一个平均值。损失曲线用蓝色标注，平滑损失曲线用黄色标注。不管是图1主体还是右上角的细节图都要绘制损失曲线和平滑损失曲线。
图1的legend设置在右上角。使用tight_layout()。
结果保存为图片，文件名为image_results_train3.png

使用以下设置：

home = os.path.expanduser("~")
font_path = os.path.join(home, ".fonts", "Times New Roman.ttf")
fm.fontManager.addfont(font_path)
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams['figure.dpi'] = 300  # 设置全局DPI
plt.rcParams['axes.unicode_minus'] = False  # 显示负号
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ======================
# 字体设置
# ======================
home = os.path.expanduser("~")
font_path = os.path.join(home, ".fonts", "Times New Roman.ttf")
fm.fontManager.addfont(font_path)
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams['figure.dpi'] = 300
plt.rcParams['axes.unicode_minus'] = False

# ======================
# 读取 CSV
# ======================
df = pd.read_csv("results_train.csv")

iters = df["iter"].values
loss = df["total_loss"].values
lr = df["lr"].values

train_time = df["train_time"].iloc[0]
max_mem = df["max_mem_MB"].iloc[0]

# ======================
# 计算平滑曲线（每 20 个点取平均）
# ======================
window = 20
smooth_loss = pd.Series(loss).rolling(window=window).mean().values

# ======================
# 图 1 细节范围：均值 ± 2 方差
# ======================
mean_loss = np.mean(loss)
std_loss = np.std(loss)
detail_min = mean_loss - 2 * std_loss
detail_max = mean_loss + 2 * std_loss

# ======================
# 创建 1 行 2 列的大图
# ======================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f"Train Time: {train_time} | Max Mem: {max_mem} MB", fontsize=14)

# ====================================================
# 图 1：loss 曲线 + 平滑曲线 + 手动位置 inset 细节图
# ====================================================
ax1 = axes[0]

ax1.plot(iters, loss, label="Loss", color="blue")
ax1.plot(iters, smooth_loss, label=f"Smooth Loss ({window})", color="yellow")

ax1.set_xlabel("iter")
ax1.set_ylabel("total_loss")
ax1.set_title("Training Loss")
ax1.legend(loc="upper right")

# ---------- 手动控制 inset 位置及大小 ----------
# [x0, y0, width, height] (全部是 0~1 的相对尺寸)
axins = ax1.inset_axes([0.60, 0.35, 0.38, 0.45])

# 绘制 inset 内容
axins.plot(iters, loss, color="blue")
axins.plot(iters, smooth_loss, color="yellow")
axins.set_ylim(detail_min, detail_max)
axins.set_title("Detail", fontsize=8)
axins.tick_params(labelsize=6)

# ====================================================
# 图 2：学习率曲线
# ====================================================
ax2 = axes[1]
ax2.plot(iters, lr, color="green")
ax2.set_xlabel("iter")
ax2.set_ylabel("lr")
ax2.set_title("Learning Rate")

# ======================
# 保存图像
# ======================
plt.tight_layout()
plt.savefig("image_results_train3.png")
plt.close()

print("已保存为 image_results_train3.png")
