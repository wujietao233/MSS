import os
import re
import csv
from tqdm import tqdm


def parse_coco_val_logs(train_root_dir, output_csv="results_coco.csv"):
    """
    遍历 train_root_dir 下的所有子目录，
    读取每个子目录中的 log.txt，
    提取 COCO 验证指标：mIoU, fwIoU, mACC, pACC，
    并增加 timestamp（子目录名）列。
    """

    rows = []
    print("\n=== 提取 COCO 验证集日志（多文件夹） ===")

    # 遍历所有训练子目录
    sub_dirs = sorted([
        d for d in os.listdir(train_root_dir)
        if os.path.isdir(os.path.join(train_root_dir, d))
    ])

    for sub_dir in sub_dirs:
        train_folder = os.path.join(train_root_dir, sub_dir)
        timestamp = sub_dir
        val_log_path = os.path.join(train_folder, "log.txt")

        if not os.path.exists(val_log_path):
            print(f"⚠ 跳过（未找到 log.txt）：{val_log_path}")
            continue

        print(f"📄 解析: {val_log_path}")

        with open(val_log_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        # 第一遍：定位所有验证结果位置
        indices = []
        for i in range(len(lines)):
            if "mIoU,fwIoU,mACC,pACC" in lines[i]:
                indices.append(i)

        total = len(indices)
        if total == 0:
            continue

        # 第二遍：正式解析
        count = 0
        for idx in tqdm(indices, leave=False):
            count += 1
            if idx + 1 >= len(lines):
                continue

            match = re.search(r"copypaste:\s*([\d\.,\-eE]+)", lines[idx + 1])
            if not match:
                continue

            values = match.group(1).split(",")

            # ----------------------------
            # 模型名称规则（保持原逻辑）
            # ----------------------------
            # if count < total:
            epoch = count * 5000
            iter_val = epoch - 1
            model_name = f"model_{iter_val:07d}"

            # else:
            #     epoch = count * 5000
            #     model_name = f"model_final"

            rows.append([
                timestamp,
                model_name,
                "COCO",
                epoch,
                float(values[0]),
                float(values[1]),
                float(values[2]),
                float(values[3]),
            ])

    # 新建 CSV（覆盖写）
    with open(output_csv, "w", newline='', encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp",
            "model_name",
            "dataset",
            "epoch",
            "mIoU",
            "fwIoU",
            "mACC",
            "pACC",
        ])
        writer.writerows(rows)

    print(f"\n✔ COCO 验证结果已保存到 {output_csv}")
    print(f"✔ 共解析 {len(rows)} 条验证记录")


coco_train_root = "../output/COCO/train"

parse_coco_val_logs(
    train_root_dir=coco_train_root,
    output_csv="results_coco.csv"
)
