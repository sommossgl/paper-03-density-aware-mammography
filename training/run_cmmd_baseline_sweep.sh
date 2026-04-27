#!/bin/bash
# CMMD baseline sweep: 4 remaining backbones (resnet50 already done)
# Run sequentially on MPS, ~10-20 min per backbone, ~60 min total

set -e

BASE=/Users/macsg/Desktop/SompenTechLMT/BU3_Research/papers/paper-03
TRAIN_CSV=$BASE/data/processed/cmmd_baseline_train.csv
VAL_CSV=$BASE/data/processed/cmmd_baseline_val.csv

cd $BASE/training

# Common args
COMMON_ARGS=(
    --manifest $TRAIN_CSV
    --val_manifest $VAL_CSV
    --image_dir /
    --dataset cmmd
    --mode cached_npy
    --target_size 518
    --epochs 1
    --batch_size 8
    --num_workers 0
    --no_amp
    --loss_type ce
)

echo "=================================================================="
echo "CMMD Baseline Sweep starting at $(date)"
echo "=================================================================="

for backbone in dinov2_b14 rad_dino mammo_clip mammo_fm; do
    OUT=$BASE/training/runs/cmmd_baseline_${backbone}
    mkdir -p $OUT
    echo ""
    echo "=== Backbone: $backbone -> $OUT ==="

    # Add backbone-specific args
    EXTRA=()
    if [ "$backbone" == "mammo_clip" ]; then
        EXTRA=(--mammo_clip_variant b5)
    fi
    if [ "$backbone" == "mammo_fm" ]; then
        EXTRA=(--mammo_fm_variant batmanlab)
    fi

    python3 finetune.py \
        --backbone $backbone \
        "${COMMON_ARGS[@]}" \
        "${EXTRA[@]}" \
        --output_dir $OUT \
        2>&1 | tee $OUT/train.log

    echo "=== Done: $backbone ==="
done

echo ""
echo "=================================================================="
echo "ALL DONE at $(date)"
echo "=================================================================="
