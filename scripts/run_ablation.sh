#!/bin/bash
# Ablation runner wrapper.
# Loops sequences 00-10, calling run_ablation.py per sequence.
# Skips inference if the output .txt already exists (resume-friendly).

set -e

POSE_NET=checkpoints/models_Dec28/exp_pose112_model_best.pth.tar
DISP_NET=checkpoints/models_Dec28/dispnet112_model_best.pth.tar
DATASET_DIR=/home/suleiman/data/kitti/sequences/
YOLO_CACHE_DIR=/home/suleiman/cache/kitti_yolo_masks/
OUTPUT_ROOT=vo_results/ablation/
GPU=0

for sequence in $(seq -w 00 10); do
    echo "=============================="
    echo "Running sequence: $sequence"
    echo "=============================="

    CUDA_VISIBLE_DEVICES=$GPU python run_ablation.py \
        --pose-net "$POSE_NET" \
        --disp-net "$DISP_NET" \
        --dataset-dir "$DATASET_DIR" \
        --yolo-cache-dir "$YOLO_CACHE_DIR" \
        --output-root "$OUTPUT_ROOT" \
        --sequences "$sequence" \
        --gpu "$GPU"
done

echo ""
echo "All sequences done. Generating final aggregated table..."

# Run evaluation across all cells and all sequences to generate full table
python run_ablation.py \
    --pose-net "$POSE_NET" \
    --disp-net "$DISP_NET" \
    --dataset-dir "$DATASET_DIR" \
    --yolo-cache-dir "$YOLO_CACHE_DIR" \
    --output-root "$OUTPUT_ROOT" \
    --sequences $(seq -w 00 10 | tr '\n' ' ') \
    --gpu "$GPU"

echo ""
echo "Results: $OUTPUT_ROOT/ablation_table.md"
