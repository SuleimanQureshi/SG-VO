#!/bin/bash

# Dataset path
TRAIN_SET=/home/administrator/data/kitti_256

# GPU
CUDA_VISIBLE_DEVICES=0

# Optional: warm-start encoder_rgb + decoder from the legacy ORB-trained checkpoint
# (encoder_orb is reinitialized either way because of the 33->129 channel change).
# Comment out --pretrained-pose to train from ImageNet init only.
PRETRAINED_POSE=checkpoints/models_Dec28/exp_pose112_model_best.pth.tar
PRETRAINED_DISP=checkpoints/models_Dec28/dispnet112_model_best.pth.tar

# Run training
/home/administrator/miniconda3/envs/orbsfm/bin/python train.py $TRAIN_SET \
    --resnet-layers 50 \
    --num-scales 1 \
    -b 2 \
    -p 1 \
    -s 0.1 \
    -c 0.5 \
    --epochs 200 \
    --epoch-size 1000 \
    --sequence-length 3 \
    --with-ssim 1 \
    --with-mask 1 \
    --with-auto-mask 1 \
    --with-pretrain 1 \
    --log-output \
    --name resnet50_sift \
    --workers 4 \
    --padding-mode 'border' \
    --lr 1e-4 \
    --pretrained-pose $PRETRAINED_POSE \
    --pretrained-disp $PRETRAINED_DISP
