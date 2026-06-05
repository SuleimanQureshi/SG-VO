#!/bin/bash
# Head-to-head eval of the SIFT-swap training: rolling epoch 199 vs epoch-13 best-photo-loss.
set -e
cd /home/administrator/SG-VO

PY=/home/administrator/miniconda3/envs/orbsfm/bin/python
DATASET=/home/administrator/data/kitti/sequences/
CKPT_DIR=/home/administrator/SG-VO/checkpoints/resnet50_sift/05-25-19:37

run_one() {
    local name=$1
    local ckpt=$2
    local out=vo_results/${name}/
    mkdir -p "$out"
    echo "=== $name ($ckpt) ==="
    for seq in $(seq -w 00 10); do
        CUDA_VISIBLE_DEVICES=0 $PY test_vo.py \
            --img-height 256 --img-width 832 \
            --sequence $seq \
            --pretrained-posenet "$ckpt" \
            --dataset-dir $DATASET \
            --output-dir "$out" 2>&1 | tail -3
    done
    echo "--- eval $name ---"
    $PY ./kitti_eval/eval_odom.py --result=$out --align='7dof' 2>&1 | tee vo_results/${name}_eval.txt
}

run_one sift_e199 "$CKPT_DIR/exp_pose_checkpoint.pth.tar"
run_one sift_e13  "$CKPT_DIR/exp_pose13_model_best.pth.tar"

echo
echo '=== DONE ==='
