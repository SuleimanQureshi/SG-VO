# Decisions log

Running notebook of non-obvious choices made on this branch. Newest first. Keep entries terse — link to code rather than restating it.

---

## 2026-05-24 — CudaSIFT-style swap on `feature/CUDASift`

Context: adopt the two ideas from CudaSIFT-SLAM (arXiv 2405.16932) — GPU SIFT and GPU brute-force matching — into the ORB-SfMLearner pipeline. Full plan in `~/.claude/plans/look-at-2405-16932v1-pdf-it-piped-sutton.md`.

### Scope: SIFT swap only, no matching
- Replaced ORB → kornia `SIFTFeature` in the existing dense-descriptor-map encoding consumed by `PoseResNet`'s cross-attention.
- **Did not** wire in the paper's brute-force matching. The current pipeline has no analog for sparse correspondences — ORB descriptors were always used as attention queries, never matched between frames. Adding a matching stage would require a new loss term or a pose prior; out of scope for this branch.

### Library: kornia, not the C++ CudaSIFT binding
- `kornia.feature.SIFTFeature` chosen over Marvis/cudasift for portability — no CUDA extension build, runs on the same PyTorch tensors the model uses.
- Trade-off: ~40 ms/image on this GPU at 256×832 vs the paper's ~2 ms with C++ CudaSIFT. Acceptable for now; if SIFT becomes the training bottleneck, swap to the C++ binding without changing call sites.
- kornia 0.7.3's `SIFTFeature` requires `batch=1`; `build_sift_input` loops per image. Means SIFT extraction is the bottleneck at large batch sizes (~B × 40 ms).

### Channel layout: widened from 33 → 129
- SIFT descriptors are 128-d float (vs ORB's 32 bytes), so the per-frame feature tensor is 1 mask + 128 desc = 129 channels, total `(B, 132, H, W)` (3 RGB + 129 SIFT) into `PoseResNet`.
- Considered PCA-compressing SIFT down to 32 dims to preserve the existing checkpoint shape. Rejected because the swap invalidates `encoder_orb` weights anyway (descriptor distribution changes), so we may as well give the model the richer signal.

### Extraction moved out of the dataloader
- Old: `extract_orb` ran CPU-side in `__getitem__` and in `ThreadPoolExecutor` preloads inside `test_vo*.py`.
- New: dataloader returns plain 3-ch normalized RGB. `build_sift_input` runs on GPU in the train/inference loop after `.to(device)`.
- Reason: kornia SIFT only runs on GPU, and dataloader workers don't have CUDA contexts. Also avoids the per-worker SIFT module setup cost.

### Reflection mask: added as opt-in
- Implemented `reflection_mask` (luma threshold + border ring + dilation, single octave for KITTI's resolution) per the paper's §III.A.
- Gated behind `--use-reflection-mask` on all entry points (`train.py`, `test_vo.py`, `test_vo_online.py`, `visualize_attention.py`) so we can A/B with one CLI flag.
- Threshold 0.94 is a guess for KITTI sun glare; revisit after first comparison pass.

### Kept `extract_orb` in `utils.py`
- The function is dead code wrt the new pipeline but stays in place for direct A/B if anyone needs to regenerate ORB-style maps.

### `test_vo.py` checkpoint load: `strict=True` → shape-filtered partial load
- The legacy checkpoint (`models_Dec28/exp_pose112_model_best.pth.tar`) has `encoder_orb.encoder.conv1.weight` shaped `(64, 66, 7, 7)` (33-ch × 2 frames); the new model expects `(64, 258, 7, 7)`.
- Filter mismatched-shape tensors out before `load_state_dict(strict=False)`, log how many were skipped.
- After a retrain on the 129-ch encoder, the new checkpoint will match exactly → the filter becomes a no-op for the happy path.

### torchvision API fix in `resnet_encoder.py`
- `torchvision.models.resnet.model_urls` was removed in newer torchvision. The ImageNet download in `resnet_multiimage_input` crashed any caller asking for `pretrained=True`.
- Switched to `ResNet{18,50}_Weights.IMAGENET1K_V1.url`. Verified with `PoseResNet(pretrained=True)`.
- `test_vo.py` previously needed `PoseResNet(pretrained=False)` to dodge this; reverted now that the underlying bug is fixed.

### `train.py` checkpoint warm-start: shape-filtered partial load
- Same problem as `test_vo.py`: warm-starting from `models_Dec28` will hit the `encoder_orb.conv1.weight` shape mismatch.
- Mirrored the filter pattern: skip mismatched tensors, log how many, then `load_state_dict(..., strict=False)`. Lets us reuse the pretrained `encoder_rgb` + decoder while reinitializing `encoder_orb` from scratch (which is the right thing because the descriptor distribution changed anyway).

### Script paths corrected
- `scripts/test_kitti_vo.sh` and `scripts/test_kitti_vo_online.sh` had `DATASET_DIR=/scratch/data/kitti/...` (doesn't exist on this machine) and `POSE_NET=checkpoints/...` (missing the `models_Dec28/` subdir).
- Repointed to `/home/administrator/data/kitti/sequences/` and `checkpoints/models_Dec28/...`.
- `scripts/train.sh` still has `TRAIN_SET=/scratch/data/kitti/kitti_256` — **not fixed**. KITTI Raw preprocessed (`kitti_256`) is not present on this machine; only KITTI Odometry sequences. Whoever runs the retrain needs to either point this at a real `kitti_256` dir or regenerate it with `data/prepare_train_data.py` from KITTI Raw.

### Plumbing sanity run (no retrain yet)
- Ran `test_vo.py` on KITTI seq 04 (270 frames) with the legacy checkpoint + random `encoder_orb`. Pipeline executes end-to-end at ~10 Hz inclusive of SIFT + pose forward.
- Eval numbers are not meaningful (Trans err 7.55% vs README baseline 3.40%) because `encoder_orb` is partially random init. Documented here so nobody mistakes them for a real comparison.
- Tests at `tests/test_sift_swap.py` cover the new helpers, shape invariants, mask behavior, and end-to-end forward — all 10 pass.

### Training setup
- `scripts/train.sh` updated to point at `/home/administrator/data/kitti_256/`, run experiment name `resnet50_sift`, warm-start `encoder_rgb` + decoder from `models_Dec28/exp_pose{,disp}112_model_best.pth.tar`.
- Plan: full retrain (~100+ epochs, 1–3 days) to match the README schedule.
- A/B with `--use-reflection-mask` deferred until the no-mask run finishes — saves committing the GPU to a second long run before knowing the pipeline trains stably.

### Dataset acquisition: built kitti_256 from KITTI Raw (S3)
- OneDrive link from README is dead post-SharePoint migration (`migratedtospo=true` → 403; api.onedrive.com → 401). Confirmed by following redirect chain and inspecting the unauthenticated landing page (`isAuthenticated:false`, zero `siteId`). No HuggingFace mirror of the SC-SfMLearner-format kitti_256 exists.
- Pivot: download KITTI Raw from the public S3 bucket `s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/` (no auth) and rebuild kitti_256 locally with `data/prepare_train_data.py`.

### Drive list curation: skip 2011_09_28
- The loader's `date_list` includes all 5 dates from `2011_09_26` … `2011_10_03`. After excluding `data/test_scenes.txt` (28 drives), 128 train drives remain — 92 of them from `2011_09_28`, which is the calibration/static date that the canonical SfMLearner (Zhou et al 2017) and most reimplementations skip.
- Curated to 36 drives across `2011_09_26 / 09_29 / 09_30 / 10_03`. List at `/tmp/kitti_train_drives_curated.txt`. Matches the standard SfMLearner training set; saves ~37 GB of mostly-static frames.

### Streaming approach (full-zip + selective extract)
- First tried `remotezip` HTTP range requests to fetch only `image_02/data`, `image_03/data`, `oxts/data` and skip `velodyne_points` (lidar dominates payload). Connection reset by peer after ~100 small range requests — S3 throttles per-IP for many small reads.
- Fell back to full-zip download per drive, then `zipfile.ZipFile`-level selective extract, then delete the zip. Peak disk per drive: ~17 GB worst case (`2011_10_03_drive_0027`); average ~2 GB. Fits within the 65 GB free.
- Sequential bandwidth ~3 MB/s per connection; 3 parallel only reaches ~4 MB/s aggregate. Settled on `--jobs 2`. Estimated total: ~70 GB raw, ~4–6 hours.
- `scripts/fetch_kitti_raw.py` is idempotent (`.done` markers, skips completed drives on restart) and has a 5-attempt curl-level retry with backoff for transient TLS resets (seen ~once per ~10 drives).

### `data/kitti_raw_loader.py` modernization
- Replaced `scipy.misc.imread/imresize` (removed in scipy ≥ 1.3) with `imageio.v2.imread` + `skimage.transform.resize` + `img_as_ubyte`.
- `np.int` (removed in numpy ≥ 1.20) → builtin `int`.
- `Path.isfile()` (older `path.py`) → `Path.is_file()` (current `path.py`).
- Added `pebble` to env via `pip install` (used by `prepare_train_data.py`'s thread pool; not in `environment.yaml` but it's already there as a dep listed).

### Final training config & launch
- 8.96 hr fetch → 36 GB raw (images+oxts only) → `prepare_train_data.py --height 256 --width 832 --num-threads 4` produced 1.7 GB `kitti_256` with 54 train / 8 val scenes.
- Raw_dl deleted after successful prep to recover disk.
- `scripts/train.sh` pinned to `/home/administrator/miniconda3/envs/orbsfm/bin/python` (system bare `python` lacks the env).
- **Batch size 4 → 2**: first launch OOMed on the RTX 2000 Ada (16 GB). At b=4 with ResNet50 DispNet + new 129-ch `encoder_orb` + cross-attn + 132-ch tensors flowing through both pose-net calls per step, ~14 GB allocated. Dropped to b=2 → ~12 GB used, 93% utilization, ~1.1 s/iter. Cuts effective batch in half vs the README schedule; document as a known divergence in case the trained checkpoint underperforms slightly.
- Throughput: epoch ≈ 18 min (1000 iters × 1.1s). 200 epochs ≈ 60 hr; epoch 112 (README's best) ≈ 34 hr.
