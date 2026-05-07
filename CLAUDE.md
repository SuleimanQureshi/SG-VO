# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment Setup

```bash
conda env create -f environment.yaml
conda activate orbsfm
```

## Commands

**Train:**
```bash
sh scripts/train.sh
# Monitor with: tensorboard --logdir=LogPath
```

**Evaluate (no SOA):**
```bash
sh scripts/test_kitti_vo.sh
```

**Evaluate (with Selective Online Adaptation):**
```bash
sh scripts/test_kitti_vo_online.sh
```

**Visualize depth:**
```bash
sh scripts/run_inference.sh
```

**Visualize attention weights:**
```bash
python visualize_attention.py --frame_folder FRAME_FOLDER --weights POSENET_CKPT
```

**KITTI odometry evaluation:**
```bash
python kitti_eval/eval_odom.py --result=vo_results/ --align=7dof
python kitti_eval/eval_odom_vkitti.py --result=vo_results/ --align=7dof
```

## Architecture

**ORB-SfMLearner** is a self-supervised visual odometry system. The core idea is fusing RGB features with ORB keypoint features via multi-head cross-attention in the PoseNet.

### Data flow

1. `utils.py:extract_orb()` — converts a raw RGB frame into a 36-channel `[H, W, 36]` map:
   - channels 0–2: RGB
   - channel 3: binary keypoint flag
   - channels 4–35: 32-d ORB descriptor
2. Two separate ResNet18 encoders in `models/PoseResNet.py` process the RGB and ORB branches independently.
3. `MultiHeadCrossAttention` fuses the deepest-layer features (ORB as query, RGB as key/value).
4. The fused feature predicts 6-DoF relative pose.

### Models (`models/`)
- `PoseResNet.py` — main PoseNet with RGB+ORB dual-encoder and cross-attention fusion
- `PoseResNet_concat.py` — ablation variant using simple concatenation instead of cross-attention
- `DispResNet.py` — depth/disparity network (ResNet50 backbone); used for SOA but not the primary VO output
- `resnet_encoder.py` — shared ResNet encoder backbone

### Loss (`loss_functions.py`)
- `compute_photo_and_geometry_loss` (line 50) — photometric + geometry consistency losses across scales
- `compute_pairwise_loss` (line 82) — per-pair loss; `mean_on_mask(diff_img, valid_mask)` at line 103 applies the validity mask
- `compute_smooth_loss` — disparity smoothness

### Datasets (`datasets/`, `data/`)
- `datasets/sequence_folders.py` — training dataset (KITTI raw sequences)
- `datasets/pair_folders.py` — pair-based training variant
- `datasets/validation_folders.py` — validation loader
- `data/prepare_train_data.py` — preprocessing for KITTI raw / CityScapes

### Test scripts
- `test_vo.py` — offline VO evaluation (no online adaptation)
- `test_vo_online.py` — VO with Selective Online Adaptation (SOA); adapts the model on a sliding window of frames using the photometric+depth loss at test time

### Checkpoints
Actual paths (relative to repo root):
- PoseNet: `checkpoints/models_Dec28/exp_pose112_model_best.pth.tar`
- DispNet: `checkpoints/models_Dec28/dispnet112_model_best.pth.tar`

Both files are present on this machine. Pretrained models also available via Google Drive link in README.

### Datasets expected layout
- KITTI Raw (training): preprocessed `kitti_256/` format. `scripts/train.sh` hardcodes `/scratch/data/kitti/kitti_256` — **update `TRAIN_SET` in that script** to the local path before training on this machine.
- KITTI Odometry Color (eval): `/home/suleiman/data/kitti/sequences/{00..10}/image_2/*.png` — directory exists, **data not yet downloaded** (run `wget` commands below).
- GT poses for eval: `kitti_eval/gt_poses/{00..10}.txt` ✓ present

**Download KITTI Odometry Color (~65 GB):**
```bash
cd ~/data/kitti
wget -c https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_color.zip
wget -c https://s3.eu-central-1.amazonaws.com/avg-kitti/data_odometry_calib.zip
unzip data_odometry_color.zip
mv dataset/sequences ~/data/kitti/sequences
```

## Active Development Context

See `overall-goal-take-orb-sfmlearner-s-reflective-pearl.md` for the current ablation plan: injecting YOLO11s-seg dynamic object masks into two stages of the pipeline (pre-filter ORB extraction vs. post-hoc ORB suppression) and evaluating on KITTI 00–10 + Virtual KITTI 2. Key injection points are `utils.py:extract_orb` and `loss_functions.py:compute_pairwise_loss`. Work proceeds in phases with a hard stop at Phase 0 for baseline reproduction and YOLO sanity checks.
