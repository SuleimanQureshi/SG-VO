#!/bin/bash
# Ablation runner: 5 mask cells × 2 SOA modes = 10 cells, KITTI 00-10.
# Skips inference if the output .txt already exists (resume-friendly).
#
# PREREQUISITE — precompute both mask caches before running:
#
#   # Standard masks (no shadow fix):
#   conda run -n orbsfm python yolo_mask.py precompute \
#       --dataset-dir /home/administrator/data/kitti/sequences/ \
#       --out-dir /home/administrator/cache/kitti_yolo_masks/ \
#       --dilate-px 5
#
#   # Shadow-extended masks:
#   conda run -n orbsfm python yolo_mask.py precompute \
#       --dataset-dir /home/administrator/data/kitti/sequences/ \
#       --out-dir /home/administrator/cache/kitti_yolo_masks_shadow/ \
#       --dilate-px 5 --shadow-px 40 --shadow-thresh 0.7

set -e

POSE_NET=checkpoints/models_Dec28/exp_pose112_model_best.pth.tar
DISP_NET=checkpoints/models_Dec28/dispnet112_model_best.pth.tar
DATASET_DIR=/home/administrator/data/kitti/sequences/
YOLO_CACHE_DIR=/home/administrator/cache/kitti_yolo_masks/
YOLO_SHADOW_CACHE_DIR=/home/administrator/cache/kitti_yolo_masks_shadow/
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
        --yolo-shadow-cache-dir "$YOLO_SHADOW_CACHE_DIR" \
        --output-root "$OUTPUT_ROOT" \
        --sequences "$sequence" \
        --gpu "$GPU"
done

echo ""
echo "All sequences done. Generating final aggregated table..."

python run_ablation.py \
    --pose-net "$POSE_NET" \
    --disp-net "$DISP_NET" \
    --dataset-dir "$DATASET_DIR" \
    --yolo-cache-dir "$YOLO_CACHE_DIR" \
    --yolo-shadow-cache-dir "$YOLO_SHADOW_CACHE_DIR" \
    --output-root "$OUTPUT_ROOT" \
    --sequences $(seq -w 00 10 | tr '\n' ' ') \
    --gpu "$GPU"

echo ""
echo "Results: $OUTPUT_ROOT/ablation_table.md"
