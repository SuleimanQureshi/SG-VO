# YOLO-Masked ORB-SfMLearner — Inference-Only Ablation

## Context
ORB-SfMLearner (ICRA 2025) fuses RGB and ORB features via cross-attention to predict pose. Both branches still see dynamic objects, which violates the static-scene assumption underlying the photometric loss in its Selective Online Adaptation (SOA) loop and pollute the ORB guidance signal at moving pixels. We want to test, **without retraining**, whether plugging YOLO11-seg dynamic masks into two different stages of the inference pipeline improves trajectory accuracy on KITTI Odometry 00–10 and Virtual KITTI 2.

The codebase exposes natural injection points for both interventions:
- `utils.py:88-96 extract_orb()` returns a 36-channel `[H, W, 36]` map (3 RGB + 1 binary kp flag + 32-d descriptor) which feeds two separate ResNet18 encoders inside `models/PoseResNet.py`. Approach A modifies the RGB channels before `extract_orb`, Approach B zeroes descriptor channels after `extract_orb`.
- `loss_functions.py:103 mean_on_mask(diff_img, valid_mask)` already takes a validity mask. Approach A's loss-side change is just a multiplicative AND with a YOLO mask before this call.

Decisions confirmed with user: GPU available on a separate machine (this box is for code only); test on full KITTI 00–10 + vKITTI 2; YOLO11s-seg; **hard stop after Phase 0** for go/no-go.

## Test sequences
- KITTI Odometry color, sequences `00`–`10` (ground-truth poses provided in `kitti_eval/gt_poses/`).
- Virtual KITTI 2: `Scene01`, `Scene02`, `Scene06`, `Scene18`, `Scene20` × variants `clone`, `15-deg-left`, `fog`, `morning` (use whichever subset fits time budget; `clone` is the canonical comparison to KITTI numbers).
- Eval scripts already present: `kitti_eval/eval_odom.py` (KITTI) and `kitti_eval/eval_odom_vkitti.py` (vKITTI).

---

## Phase 0 — Setup and sanity checks  *(HARD STOP HERE)*

### 0.1 Environment
On the GPU box:
```bash
conda env create -f /home/suleiman/ICRAMaxxing/SG-VO/environment.yaml   # creates orbsfm
conda activate orbsfm
pip install ultralytics                                                 # for yolo11s-seg
python -c "import torch; assert torch.cuda.is_available()"
```

### 0.2 Data + checkpoints
- KITTI Odometry color → `$KITTI_ODOM/sequences/{00..10}/image_2/*.png`. Add `cam.txt` per sequence (832×256 intrinsics provided in the Google Drive folder linked in README.md).
- vKITTI 2 from official site → `$VKITTI/Scene{XX}/{variant}/frames/rgb/Camera_0/*.jpg`.
- Pretrained checkpoints (Google Drive link in README.md) → `checkpoints/exp_pose112_model_best.pth.tar` and `checkpoints/dispnet112_model_best.pth.tar`.

### 0.3 Reproduce baseline numbers
Run unchanged `scripts/test_kitti_vo.sh` (no-SOA) and `scripts/test_kitti_vo_online.sh` (SOA, sequence 09 only first to confirm). Compare to README.md table:

| Sequence | Expected ATE (m) | Expected Trans % | Expected Rot deg/100m |
|---|---|---|---|
| 09 | 7.422 | 3.566 | 1.532 |
| 10 | 7.073 | 4.760 | 2.003 |

Tolerance: ≤10% drift on each metric. If numbers diverge significantly, debug here before any masking work.

### 0.4 YOLO sanity
Standalone script `scripts/sanity_yolo.py` (new): load `yolo11s-seg.pt`, run on 20 frames sampled from KITTI seqs `00, 01, 05, 09`, save overlay PNGs to `sanity/yolo_overlays/` showing original frame + colored mask + retained ORB keypoints. **Visually inspect** that:
- Cars/trucks/persons are fully covered (no gaps inside vehicle bodies).
- Static buildings, road, lane markings are NOT masked.
- Mask boundaries hug objects without gross over-segmentation.

### 0.5 STOP and report
Pause and present to user:
1. The reproduced ATE/Trans/Rot table for KITTI 09–10.
2. The 20 YOLO overlay images.
3. Chosen YOLO conf/iou thresholds.

Do not proceed to Phase 1 without explicit go-ahead.

---

## Phase 1 — Shared YOLO masking module

### New file: `yolo_mask.py`
```python
class YoloMasker:
    DYNAMIC_CLASSES = {0:'person', 1:'bicycle', 2:'car', 3:'motorcycle', 5:'bus', 7:'truck'}
    def __init__(self, weights='yolo11s-seg.pt', conf=0.25, iou=0.45, dilate_px=5, device='cuda'): ...
    def compute_mask(self, rgb_uint8: np.ndarray) -> np.ndarray:
        """Returns uint8 [H, W] with 1=dynamic, 0=static."""
```
- Hardcoded class IDs above (COCO 80-class indexing for YOLO11 trained on COCO).
- Apply 5-pixel dilation to mask edges to absorb segmentation slop.
- A `visualize_overlay(img, mask)` helper for Phase 0.4.

### Disk caching
Two separate caches are maintained (standard masks and shadow-extended masks):
- Layout: `$CACHE_DIR/{sequence}/{stem}.npy` (uint8, shape `[H, W]`).
- CLI: `python yolo_mask.py precompute --dataset-dir DIR --sequence 09 --out-dir $CACHE_DIR` precomputes all frames per sequence with a tqdm bar.
- Shadow-extended cache uses `--shadow-px 40 --shadow-thresh 0.7` and writes to a separate dir.
- `YoloMasker.get_mask(sequence, stem)` checks cache first.

**Precompute commands (run before ablation):**
```bash
# Standard masks
python yolo_mask.py precompute \
    --dataset-dir /home/administrator/data/kitti/sequences/ \
    --out-dir /home/administrator/cache/kitti_yolo_masks/ \
    --dilate-px 5

# Shadow-extended masks
python yolo_mask.py precompute \
    --dataset-dir /home/administrator/data/kitti/sequences/ \
    --out-dir /home/administrator/cache/kitti_yolo_masks_shadow/ \
    --dilate-px 5 --shadow-px 40 --shadow-thresh 0.7
```

### Boundary-condition logging
Per-frame metadata sidecar `$CACHE_DIR/{sequence}/_stats.json`: list of `{stem, fraction_masked, n_orb_kp_after_masking}`. This feeds the Phase 5 risk register.

### File touched: none existing — purely additive.

---

## Phase 2 — Approach A: pre-filter (network never sees dynamic pixels)

### New helper file: `masking.py`
```python
def extract_orb_prefilter(rgb_uint8, dynamic_mask):
    static = ~dynamic_mask.astype(bool)
    if static.sum() < 100: return extract_orb(rgb_uint8), dynamic_mask  # degenerate frame
    mean_color = rgb_uint8[static].mean(axis=0).astype(np.uint8)         # per-channel mean
    rgb_filled = rgb_uint8.copy()
    rgb_filled[dynamic_mask.astype(bool)] = mean_color
    kp_map = extract_orb(rgb_filled)
    # defensive: kill any kp that landed in masked region anyway
    kp_map[dynamic_mask.astype(bool), 3:] = 0
    return kp_map, dynamic_mask
```
- Imports `extract_orb` from `utils.py` unchanged (don't touch the canonical function).
- Mean-fill is per-channel mean over static pixels, as user specified ("mean color of the remaining static region"). Zero-fill creates ORB-friendly corners, mean-fill produces a flat region with no gradients.

### Loss integration (only used when SOA is on with Approach A)
Modify `loss_functions.py`:
- `compute_pairwise_loss(..., external_valid_mask=None)` (line 82):
  - After auto_mask block (line 92), add: `if external_valid_mask is not None: valid_mask = valid_mask * external_valid_mask`.
- `compute_photo_and_geometry_loss(..., tgt_dynamic_mask=None)` (line 50): pass through to both `compute_pairwise_loss` calls. Pass `external_valid_mask = (1 - tgt_dynamic_mask)` for the forward pair, and `(1 - ref_dynamic_mask[i])` for the inverse pair.
- The mask is in target-frame coordinates (we erase loss at the dynamic-region pixels of the target). **Known simplification**: we do not warp the ref-frame dynamic mask into the target frame to additionally mask the warped ref's dynamic content. The mean-fill in the warped ref already neutralizes that intensity, so the photometric error there is small but non-zero. Note this in the paper as a boundary condition.

### New file: `test_vo_masked.py` (drop-in replacement for `test_vo.py`)
- Mirrors `test_vo.py:1-127` with one extra arg `--mask-mode {none,prefilter,posthoc}` (default `none` reproduces baseline exactly).
- `--yolo-cache-dir`, `--yolo-weights` args.
- `load_tensor_image(filename, args, masker)` calls either:
  - `none`: `extract_orb(rgb)` (unchanged)
  - `prefilter`: `extract_orb_prefilter(rgb, masker.get_mask(...))[0]`
  - `posthoc`: see Phase 3 below

### New file: `test_vo_online_masked.py` (drop-in replacement for `test_vo_online.py`)
- Same `--mask-mode` arg.
- For `prefilter` mode, builds a `[B, 1, H, W]` valid mask tensor (= 1 - dynamic_mask, downsampled to feature scale via nearest-neighbor) and passes it as `tgt_dynamic_mask=...` and ref equivalents into `compute_photo_and_geometry_loss` at line 170.
- Per-frame photo loss values are logged to a JSON for the spike check (Phase 5 risk).

### Files modified
- `loss_functions.py` (additive: optional kwargs, no behavior change when None).

### Files added
- `yolo_mask.py`, `masking.py`, `test_vo_masked.py`, `test_vo_online_masked.py`.

---

## Phase 3 — Approach B: post-hoc ORB suppression

Same scripts as Phase 2, switched on by `--mask-mode posthoc`:

### Helper in `masking.py`
```python
def extract_orb_posthoc(rgb_uint8, dynamic_mask):
    kp_map = extract_orb(rgb_uint8)                 # RGB channels untouched
    kp_map[dynamic_mask.astype(bool), 3:] = 0       # zero kp flag + 32-d descriptor
    return kp_map, dynamic_mask
```

### SOA behavior with Approach B
**Do not** pass `tgt_dynamic_mask` to the loss. Approach B is purely an ORB-side intervention; the RGB encoder still sees full frames and the photometric loss runs on full frames as in baseline. This is the deliberate design that lets us isolate "RGB encoder also sees dynamic content" as a factor when comparing A vs B with SOA on.

---

## Phase 4 — Ablation runner

### New file: `run_ablation.py`
Drives the 2 × 5 = 10 cells:

|                              | no-SOA                                            | SOA                                               |
|------------------------------|---------------------------------------------------|---------------------------------------------------|
| Baseline (no masking)        | `test_vo.py`                                      | `test_vo_online.py`                               |
| Prefilter (standard mask)    | `test_vo_masked --mask-mode prefilter`            | `test_vo_online_masked --mask-mode prefilter`     |
| Posthoc (standard mask)      | `test_vo_masked --mask-mode posthoc`              | `test_vo_online_masked --mask-mode posthoc`       |
| Prefilter + shadow fix       | `test_vo_masked --mask-mode prefilter` + shadow cache | `test_vo_online_masked --mask-mode prefilter` + shadow cache |
| Posthoc + shadow fix         | `test_vo_masked --mask-mode posthoc` + shadow cache   | `test_vo_online_masked --mask-mode posthoc` + shadow cache   |

Shadow fix uses a separately precomputed mask cache (`--yolo-shadow-cache-dir`) with `--shadow-px 40 --shadow-thresh 0.7` applied during `yolo_mask.py precompute`. Running both standard and shadow variants allows direct comparison of shadow correction impact.

For each (cell × sequence) pair:
1. Run inference, write trajectory `vo_results/{cell}/{sequence}.txt`.
2. Call `kitti_eval/eval_odom.py --result=vo_results/{cell}/ --align=7dof`.
3. Parse stdout for `ATE`, `t_err %`, `r_err deg/100m`.

Outputs:
- `vo_results/ablation_table.csv` — all 10 cells × 3 metrics × 11 seqs + mean row
- `vo_results/ablation_table.md` — two sub-tables (no-SOA and SOA) + delta tables:
  - **Posthoc − Prefilter**: measures value of RGB fill vs. ORB-only suppression
  - **Shadow − No-shadow**: measures impact of shadow masking correction

### Bash wrapper: `scripts/run_ablation.sh`
Loops `for sequence in $(seq -w 00 10)` and calls `run_ablation.py` per sequence with both `--yolo-cache-dir` and `--yolo-shadow-cache-dir`. Resumes from cache if a `.txt` already exists.

---

## Phase 5 — Risk register and verification

### Risks tracked automatically (per CLAUDE.md: never claim long-running processes complete without verifying):
- **Frame-level kp count after masking**: read from `_stats.json` produced in Phase 1. Flag any sequence where >5% of frames have <100 ORB keypoints post-masking. Surface in `vo_results/risk_report.md`.
- **Photo-loss spike check**: in the SOA + Approach A logs, compute per-frame ratio `loss_iter_i / median_loss_per_sequence`. Flag frames > 3× median. If frequent on heavily-masked frames, the loss masking is leaking somewhere (the validity mask isn't propagating).
- **Approach B vs A delta**: ΔATE = ATE_posthoc − ATE_prefilter reported in `ablation_table.md`. A large positive Δ means the RGB encoder's exposure to dynamic objects dominates (not just the ORB keypoints).
- **Shadow fix delta**: ΔATE = ATE_shadow − ATE_noshadow. Negative = shadow suppression helps; near-zero = shadow leakage was not a significant factor on KITTI.
- **SOA × masking interaction**: report `(SOA_baseline − no-SOA_baseline)` vs `(SOA_masked − no-SOA_masked)`. If the latter is larger, masking and SOA compound — strong publishable finding.

### End-to-end verification
1. `pytest tests/test_masking.py` (new file): unit test that `extract_orb_prefilter` with all-zero mask reproduces `extract_orb` output exactly; `extract_orb_posthoc` with all-ones mask zeros out channels 3:36 only (RGB channels intact).
2. Manual trace: run `test_vo_masked.py --mask-mode posthoc --sequence 09` on 5 frames, dump the kp_map for frame 0; assert programmatically that kp_map[mask, 3:].sum() == 0 and kp_map[mask, :3] == original_rgb[mask].
3. Run full Phase 4 ablation end-to-end, then sanity-check `ablation_table.md`:
   - Baseline numbers must match Phase 0 reproduction within rounding.
   - Approach A and B no-SOA cells must NOT match each other (otherwise the masking is a no-op).
   - `eval_odom.py` outputs the same metric definitions as the README table.

### Critical files modified (small surface)
- `loss_functions.py:50,82` — additive optional kwargs only.

### Critical files added (large surface)
- `yolo_mask.py`, `masking.py`, `test_vo_masked.py`, `test_vo_online_masked.py`, `run_ablation.py`, `scripts/run_ablation.sh`, `scripts/sanity_yolo.py`, `tests/test_masking.py`.

### Hyperparameters to record for the paper's implementation section
- YOLO11s-seg, conf=0.25, iou=0.45, dilation=5px (subject to Phase 0.4 tuning).
- ORB params unchanged from `utils.py:89` (`nfeatures=1000, scaleFactor=2`).
- SOA params unchanged from `scripts/test_kitti_vo_online.sh`.
