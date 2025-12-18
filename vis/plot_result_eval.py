"""
请你编写代码：
已知同级文件夹下有csv文件results_eval.csv，该文件如下所示：

model_name,dataset,mIoU,fwIoU,mACC,pACC
2025-11-21_03:59:09_model_0069999,ADE20k-150,28.0564,57.7174,43.2302,70.4999
2025-11-21_03:59:09_model_0064999,ADE20k-150,27.8564,57.6654,42.6465,70.5622
2025-11-21_03:59:09_model_0079999,ADE20k-150,28.1863,57.9052,43.1507,70.7201
2025-11-21_03:59:09_model_0039999,ADE20k-150,27.5531,57.7953,42.8706,70.5895
2025-11-21_03:59:09_model_0074999,ADE20k-150,28.1903,57.9023,43.2027,70.7179
2025-11-21_03:59:09_model_final,ADE20k-150,28.1863,57.9052,43.1507,70.7201
2025-11-21_03:59:09_model_0009999,ADE20k-150,24.9587,53.6684,41.4148,66.653
2025-11-21_03:59:09_model_0059999,ADE20k-150,28.085,58.1937,42.7452,71.0262
2025-11-21_03:59:09_model_0054999,ADE20k-150,28.1725,57.97,42.9768,70.6545
2025-11-21_03:59:09_model_0024999,ADE20k-150,26.8183,56.0438,41.8663,69.0073
2025-11-21_03:59:09_model_0049999,ADE20k-150,27.851,57.291,42.6231,70.177
2025-11-21_03:59:09_model_0029999,ADE20k-150,27.2849,56.3051,42.9785,69.1307
2025-11-21_03:59:09_model_0034999,ADE20k-150,27.219,57.2862,42.1591,69.9885
2025-11-21_03:59:09_model_0019999,ADE20k-150,26.4735,55.9284,43.3269,68.5768
2025-11-21_03:59:09_model_0014999,ADE20k-150,25.4204,55.0236,40.7637,67.925
2025-11-21_03:59:09_model_0004999,ADE20k-150,22.6124,50.5349,38.8197,63.2421
2025-11-21_03:59:09_model_0044999,ADE20k-150,27.6679,56.8853,43.058,69.7763
pretrained_models_cat-seg(L),ADE20k-150,37.7936,64.7225,55.5779,76.0744
2025-11-21_03:59:09_model_0069999,ADE20k-847,9.2334,48.8956,17.5325,60.4213
2025-11-21_03:59:09_model_0064999,ADE20k-847,9.2222,48.9843,17.3264,60.6512
2025-11-21_03:59:09_model_0079999,ADE20k-847,9.2024,49.0511,17.337,60.5716
……（以上仅为示例，实际上数据需要使用pd读取）

对于每个数据集，都有17条数据（model_0004999到model_0074999，model_final和pretrained_models_cat-seg(L)
请你绘制2×2的子图，每个字图分别对应mIoU,fwIoU,mACC,pACC
对于每个子图，每个数据集各绘制一条曲线，纵坐标是对应的指标（如mIoU），横坐标是model（需要预处理）
model的预处理方法：对于形如“2025-11-21_03:59:09_model_0069999”的数据，取“_”后面的部分，转换为数字，即69999；对于model_final，转换为79999；对于“pretrained_models_cat-seg(L)”，转换为转换为84999。横坐标的ticks和横坐标的值保持一致，但pretrained_models_cat-seg(L)设置为“CAT-Seg”。

结果保存为image_results_eval1.png

使用以下配置：
home = os.path.expanduser("~")
font_path = os.path.join(home, ".fonts", "Times New Roman.ttf")
fm.fontManager.addfont(font_path)
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams['figure.dpi'] = 300  # 设置全局DPI
plt.rcParams['axes.unicode_minus'] = False  # 显示负号
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import re
import os


home = os.path.expanduser("~")
font_path = os.path.join(home, ".fonts", "Times New Roman.ttf")
fm.fontManager.addfont(font_path)
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams['figure.dpi'] = 300  # 设置全局DPI
plt.rcParams['axes.unicode_minus'] = False  # 显示负号
# 读取 CSV
df = pd.read_csv("results_eval.csv")


# --- 处理 model_name 为数字 ---
def convert_model_name(name):
    if name == "pretrained_models_cat-seg(L)":
        return 84999
    elif name.endswith("model_final"):
        return 79999
    else:
        m = re.search(r"model_(\d+)", name)
        if m:
            return int(m.group(1))
        else:
            return None


# 数字横坐标
df["model_x"] = df["model_name"].apply(convert_model_name)


# 横坐标 tick 的显示名称
def convert_model_label(name):
    if name == "pretrained_models_cat-seg(L)":
        return "CAT-Seg"
    elif name.endswith("model_final"):
        return "79999"
    else:
        m = re.search(r"model_(\d+)", name)
        if m:
            return str(int(m.group(1)))
        else:
            return name


df["model_label"] = df["model_name"].apply(convert_model_label)

# 要绘制的四个指标
metrics = ["mIoU", "fwIoU", "mACC", "pACC"]

# 2×2 子图
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

datasets = df["dataset"].unique()

# 颜色统一管理（不同 dataset 用不同颜色）
colors = plt.cm.tab10(range(len(datasets)))

# --- 绘制 ---
for ax, metric in zip(axes, metrics):
    for i, dataset in enumerate(datasets):
        df_sub = df[df["dataset"] == dataset].sort_values("model_x")
        ax.plot(
            df_sub["model_x"],
            df_sub[metric],
            marker="o",
            label=dataset,
            color=colors[i]
        )

    ax.set_title(metric, fontsize=14)
    ax.set_xlabel("Model")
    ax.set_ylabel(metric)

    # 设置横坐标刻度为真实数字
    ticks = df.sort_values("model_x")["model_x"].unique()
    tick_labels = (
        df.sort_values("model_x")
        .drop_duplicates("model_x")["model_label"]
        .values
    )

    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels, rotation=45)

    ax.grid(True)
    ax.legend()

plt.tight_layout()
plt.savefig("image_results_eval1.png", dpi=300)
plt.close()

print("图像已保存为 image_results_eval1.png")
