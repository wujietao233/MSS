#!/bin/sh

# 固定的参数
config="configs/vitb_384.yaml"
gpus=1

# 生成时间戳，例如 2025-11-21_03-59-09
timestamp=$(date +"%Y-%m-%d_%H:%M:%S")
output="output/COCO/train/${timestamp}"

echo "Using config: $config"
echo "GPUs: $gpus"
echo "Output directory: $output"

# 创建输出目录
mkdir -p $output

# 训练命令
python train_net.py --config $config \
 --num-gpus $gpus \
 --dist-url "auto" \
 --resume \
 OUTPUT_DIR $output

# 训练完成后执行 eval
#sh eval.sh $config $gpus $output
