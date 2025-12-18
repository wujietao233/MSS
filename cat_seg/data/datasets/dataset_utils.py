"""
这是我自定义的程序
"""
import os
import csv
from detectron2.data.datasets import load_sem_seg


def load_ade20k_captions(caption_csv):
    """
    读取 ADE20K caption CSV，返回：
    { "ADE_val_00000001.jpg": "caption text", ... }
    """
    caption_dict = {}

    with open(caption_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = os.path.basename(row["image_path"])  # 只取文件名
            caption_dict[filename] = row["caption"]

    return caption_dict


def load_sem_seg_with_text(gt_dir, image_dir, caption_csv, gt_ext="png", image_ext="jpg"):
    # 1. 读取 CSV（使用公共函数）
    caption_dict = load_ade20k_captions(caption_csv)

    # 2. 使用 detectron2 loader
    dataset = load_sem_seg(gt_dir, image_dir, gt_ext=gt_ext, image_ext=image_ext)

    # 3. 为每个 record 添加 caption
    for record in dataset:
        filename = os.path.basename(record["file_name"])
        record["caption"] = caption_dict.get(filename, "")

    return dataset


def check_caption_alignment(image_dir, caption_csv):
    # 1. 读取 CSV，保留顺序
    csv_list = []
    with open(caption_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = os.path.basename(row["image_path"])
            caption = row["caption"]
            csv_list.append((filename, caption))

    # 2. 读取 image_dir 下所有 jpg 文件，并排序（与 detectron2 一致）
    image_list = sorted([
        f for f in os.listdir(image_dir)
        if f.endswith(".jpg")
    ])

    print("CSV 行数:", len(csv_list))
    print("图像数量:", len(image_list))

    # 3. 检查数量是否一致
    if len(csv_list) != len(image_list):
        print("❌ 数量不一致，无法顺序对齐")
    else:
        print("✔️ 数量一致")

    # 4. 检查每个 filename 是否一致（顺序检查）
    mismatches = []
    for i, (csv_name, _) in enumerate(csv_list):
        if i >= len(image_list):
            mismatches.append((i, csv_name, None))
            continue

        img_name = image_list[i]
        if csv_name != img_name:
            mismatches.append((i, csv_name, img_name))

    if not mismatches:
        print("\n🎉 所有文件按顺序严格一致！")
    else:
        print("\n❌ 发现顺序/文件名不一致项目:")
        for idx, csv_name, img_name in mismatches[:20]:  # 显示最多20条
            print(f"  行 {idx}: CSV={csv_name}, ImageDir={img_name}")

        if len(mismatches) > 20:
            print(f"... 还有 {len(mismatches) - 20} 条未显示")

    # 5. 检查 CSV 中的文件是否都实际存在（不考虑顺序）
    csv_set = set([x[0] for x in csv_list])
    img_set = set(image_list)

    missing_in_dir = csv_set - img_set
    missing_in_csv = img_set - csv_set

    if missing_in_dir:
        print("\n⚠️ CSV 中存在，但 image_dir 中不存在的文件:")
        for x in sorted(missing_in_dir):
            print("  ", x)

    if missing_in_csv:
        print("\n⚠️ image_dir 中存在，但 CSV 中不存在的文件:")
        for x in sorted(missing_in_csv):
            print("  ", x)
