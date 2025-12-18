"""
已知同级文件夹下有csv文件：results_train.csv，该文件如下所示：

train_time,iter,total_loss,time,last_time,data_time,last_data_time,lr,max_mem_MB
2025-11-21_03:59:09,19,0.1804,0.2922,0.298,0.0138,0.002,0.0002,16831
2025-11-21_03:59:09,39,0.0916,0.292,0.2907,0.002,0.0024,0.0002,16831
2025-11-21_03:59:09,59,0.05894,0.2922,0.2917,0.0021,0.0021,0.0002,16831

请你编写代码，绘制1行2列的训练图像，两张图的横坐标都是iter，纵坐标分别是total_loss和lr，在全图标题处（非子图标题）应指明模型的train_time和max_mem_MB，
对于图1，应在右上角绘制训练曲线的细节图，控制纵坐标范围在“均值±2方差”的范围内
结果保存为图片，文件名为image_results_train2.png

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
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ==== 字体设置 ====
home = os.path.expanduser("~")
font_path = os.path.join(home, ".fonts", "Times New Roman.ttf")
fm.fontManager.addfont(font_path)

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams['figure.dpi'] = 300
plt.rcParams['axes.unicode_minus'] = False

# ==== 读取 CSV ====
df = pd.read_csv("results_train.csv")

# 取整体标题的参数
train_time = df["train_time"].iloc[0]
max_mem = df["max_mem_MB"].iloc[0]

iters = df["iter"]
loss = df["total_loss"]
lr = df["lr"]

# ==== 创建图像 ====
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle(f"Train Time: {train_time} | Max Memory: {max_mem} MB", fontsize=14)

# ========== 图 1：loss 训练曲线 ==========
ax1 = axes[0]
ax1.plot(iters, loss, linewidth=1)
ax1.set_xlabel("iter")
ax1.set_ylabel("total_loss")
ax1.set_title("Training Loss Curve")

# ---- 小窗细节图 ----
mean_loss = loss.mean()
std_loss = loss.std()
ymin = mean_loss - 2 * std_loss
ymax = mean_loss + 2 * std_loss

# 添加 inset axes（右上角）
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
axins = inset_axes(ax1, width="40%", height="40%", loc="upper right")
axins.plot(iters, loss, linewidth=0.8)
axins.set_ylim(ymin, ymax)
axins.set_title("Detail", fontsize=8)
axins.tick_params(labelsize=6)

# ========== 图 2：Learning Rate ==========
ax2 = axes[1]
ax2.plot(iters, lr, linewidth=1)
ax2.set_xlabel("iter")
ax2.set_ylabel("lr")
ax2.set_title("Learning Rate Curve")

plt.tight_layout(rect=[0, 0, 1, 0.92])

# ==== 保存图像 ====
plt.savefig("image_results_train2.png")
plt.close()

print("图像已保存为 image_results_train2.png")
