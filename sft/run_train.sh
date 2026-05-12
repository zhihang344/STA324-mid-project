#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

source /home/ubuntu/miniconda3/etc/profile.d/conda.sh
conda activate llm

echo "=========================================="
echo "SFT Training: Qwen3-0.6B-Base"
echo "=========================================="

cd "$SCRIPT_DIR"

python train_sft.py \
    --num_epochs 2 \
    --batch_size 4 \
    --gradient_accumulation_steps 8 \
    --learning_rate 5e-6 \
    --warmup_ratio 0.05 \
    --max_seq_length 1024 \
    --seed 42

echo "=========================================="
echo "Training complete!"
echo "Checkpoints saved to: $SCRIPT_DIR/output/"
echo "=========================================="
