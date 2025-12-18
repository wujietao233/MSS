import os
import re
import csv
from tqdm import tqdm


def parse_coco_train_logs(train_root_dir, output_csv="results_train.csv"):
    """
    遍历 train_root_dir 下的所有子目录，
    读取每个子目录中的 log.txt，
    提取 iter, total_loss, time, data_time, lr, max_mem，
    并额外增加一列 timestamp（子目录名）。
    """

    pattern = re.compile(
        r"iter:\s*(\d+).*?total_loss:\s*([\d\.eE\+\-]+).*?"
        r"time:\s*([\d\.]+).*?data_time:\s*([\d\.]+).*?"
        r"lr:\s*([\d\.eE\+\-]+).*?max_mem:\s*(\d+)M"
    )

    rows = []

    print("\n=== 提取 COCO 训练日志（多文件夹） ===")

    # 遍历 train 目录下的所有子文件夹
    sub_dirs = sorted([
        d for d in os.listdir(train_root_dir)
        if os.path.isdir(os.path.join(train_root_dir, d))
    ])

    for sub_dir in sub_dirs:
        timestamp = sub_dir  # 使用文件夹名作为时间戳
        log_path = os.path.join(train_root_dir, sub_dir, "log.txt")

        if not os.path.exists(log_path):
            print(f"⚠ 跳过（未找到 log.txt）：{log_path}")
            continue

        print(f"📄 解析: {log_path}")

        with open(log_path, "r", encoding="utf-8") as f:
            lines = f.readlines()

        for line in tqdm(lines, leave=False):
            match = pattern.search(line)
            if match:
                iter_, total_loss, time_, data_time, lr, max_mem = match.groups()
                rows.append([
                    timestamp,
                    int(iter_),
                    float(total_loss),
                    float(time_),
                    float(data_time),
                    float(lr),
                    int(max_mem)
                ])

    # 保存 CSV
    with open(output_csv, "w", newline='', encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp",
            "iter",
            "total_loss",
            "time",
            "data_time",
            "lr",
            "max_mem"
        ])
        writer.writerows(rows)

    print(f"\n✔ COCO 训练日志已保存到 {output_csv}")
    print(f"✔ 共解析 {len(rows)} 条记录")


coco_train_root = "../output/COCO/train"

parse_coco_train_logs(
    train_root_dir=coco_train_root,
    output_csv="results_train.csv"
)
