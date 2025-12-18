#!/bin/bash
# =========================================================
# Evaluate CAT-Seg model using ONLY model_final.pth
# =========================================================

POOL="[1,1]"
SLIDING="True"
NUM_GPUS=1
DIST_URL="auto"

# ----------------------
# pth 文件所在目录
# ----------------------
PTH_DIR="output/COCO/train/2025-12-16_02:51:02"
PTH="${PTH_DIR}/model_final.pth"

# ----------------------
# Check pth existence
# ----------------------
if [ ! -f "$PTH" ]; then
    echo "❌ model_final.pth not found in $PTH_DIR"
    exit 1
fi

PTH_NAME=$(basename "$PTH")          # model_final.pth
PTH_BASE="${PTH_NAME%.*}"           # model_final
TIME_PREFIX="${PTH_DIR##*/}"_${PTH_BASE}

echo "=============================================="
echo " Evaluating checkpoint: $PTH_NAME"
echo "=============================================="

# ----------------------
# 自动选择 CONFIG
# ----------------------
CONFIG="configs/vitb_384.yaml"

if [[ "$PTH_NAME" == *"base"* ]]; then
    CONFIG="configs/vitb_384.yaml"
elif [[ "$PTH_NAME" == *"large"* ]]; then
    CONFIG="configs/vitl_336.yaml"
fi

echo "Using config: $CONFIG"

# ----------------------
# Function to run evaluation
# ----------------------
run_eval() {
    CONFIG=$1
    DATASET_NAME=$2
    TEST_CLASS_JSON=$3
    DATASET_TEST=$4
    OUTPUT_DIR=$5
    WEIGHTS=$6

    echo "Running evaluation for $DATASET_NAME using config: $CONFIG ..."
    python train_net.py --config $CONFIG \
        --num-gpus $NUM_GPUS \
        --dist-url $DIST_URL \
        --eval-only \
        OUTPUT_DIR "$OUTPUT_DIR" \
        MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON "$TEST_CLASS_JSON" \
        DATASETS.TEST "$DATASET_TEST" \
        TEST.SLIDING_WINDOW $SLIDING \
        MODEL.SEM_SEG_HEAD.POOLING_SIZES $POOL \
        MODEL.WEIGHTS $WEIGHTS
}

# ----------------------
# 多数据集评测
# ----------------------
run_eval "$CONFIG" "ADE20k-150" \
    "datasets/ade150.json" \
    '["ade20k_150_test_sem_seg"]' \
    "output/ADE20k-150/eval/${TIME_PREFIX}" \
    "$PTH"

run_eval "$CONFIG" "ADE20k-847" \
    "datasets/ade847.json" \
    '["ade20k_full_sem_seg_freq_val_all"]' \
    "output/ADE20k-847/eval/${TIME_PREFIX}" \
    "$PTH"

run_eval "$CONFIG" "VOC" \
    "datasets/voc20.json" \
    '["voc_2012_test_sem_seg"]' \
    "output/VOC/eval/${TIME_PREFIX}" \
    "$PTH"

run_eval "$CONFIG" "VOC-b" \
    "datasets/voc20b.json" \
    '["voc_2012_test_background_sem_seg"]' \
    "output/VOC-b/eval/${TIME_PREFIX}" \
    "$PTH"

run_eval "$CONFIG" "Pascal-Context-59" \
    "datasets/pc59.json" \
    '["context_59_test_sem_seg"]' \
    "output/Pascal-Context-59/eval/${TIME_PREFIX}" \
    "$PTH"

run_eval "$CONFIG" "Pascal-Context-459" \
    "datasets/pc459.json" \
    '["context_459_test_sem_seg"]' \
    "output/Pascal-Context-459/eval/${TIME_PREFIX}" \
    "$PTH"
