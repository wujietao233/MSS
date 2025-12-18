import os
import re
import csv
from tqdm import tqdm


def parse_other_datasets(output_root="output",
                         output_csv="results_eval.csv"):
    """
    解析除 COCO 外所有数据集的 eval 结果：
    - 自动遍历 output/DATASET/eval 下的所有子文件夹
    - 支持 *_model_xxxx / *_model_final / model_base / model_large
    - 自动解析 timestamp
    """

    print("\n=== 提取其它数据集的验证日志（多文件夹） ===")

    datasets = [
        d for d in os.listdir(output_root)
        if os.path.isdir(os.path.join(output_root, d)) and d != "COCO"
    ]

    rows = []

    for dataset in tqdm(datasets, desc="Datasets"):
        dataset_path = os.path.join(output_root, dataset)
        eval_path = os.path.join(dataset_path, "eval")

        if not os.path.exists(eval_path):
            continue

        # 遍历 eval 下所有模型文件夹
        eval_folders = sorted([
            d for d in os.listdir(eval_path)
            if os.path.isdir(os.path.join(eval_path, d))
        ])

        for folder in tqdm(eval_folders, leave=False):
            log_path = os.path.join(eval_path, folder, "log.txt")
            if not os.path.exists(log_path):
                continue

            # ----------------------------
            # 解析 timestamp
            # ----------------------------
            if "_model_" in folder:
                timestamp, model_name = folder.split("_model_", 1)
                model_name = f"model_{model_name}"
            else:
                timestamp = "pretrained"
                model_name = folder

            rows.extend(
                parse_val_log(
                    log_path=log_path,
                    model_name=model_name,
                    dataset_name=dataset,
                    timestamp=timestamp
                )
            )

    # 新建 CSV（覆盖写）
    with open(output_csv, "w", newline='', encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp",
            "model_name",
            "dataset",
            "mIoU",
            "fwIoU",
            "mACC",
            "pACC",
        ])
        writer.writerows(rows)

    print(f"\n✔ 其他数据集验证结果已保存到 {output_csv}")
    print(f"✔ 共解析 {len(rows)} 条记录")


def parse_val_log(log_path, model_name, dataset_name, timestamp):
    """
    给定 log.txt，解析其中 mIoU / fwIoU / mACC / pACC。
    """
    rows = []

    with open(log_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    for i in range(len(lines)):
        if "mIoU,fwIoU,mACC,pACC" in lines[i]:
            if i + 1 < len(lines):
                match = re.search(r"copypaste:\s*([\d\.,\-eE]+)", lines[i + 1])
                if match:
                    vals = match.group(1).split(",")
                    rows.append([
                        timestamp,
                        model_name,
                        dataset_name,
                        float(vals[0]),
                        float(vals[1]),
                        float(vals[2]),
                        float(vals[3]),
                    ])
    return rows


parse_other_datasets(
    output_root="../output",
    output_csv="results_eval.csv"
)
