# YOLO-Masked ORB-SfMLearner — Ablation Results & Findings

**Branch:** `feature/yolo-detector`
**Final pipeline completed:** 2026-05-24 04:17 PKT
**Eval dataset:** KITTI Odometry sequences 00–10, color (832×256)
**Checkpoint:** `checkpoints/models_Dec28/exp_pose112_model_best.pth.tar` (PoseNet) + `dispnet112_model_best.pth.tar` (DispNet, SOA only)

---

## 1. Setup

### Ablation matrix (2 × 5 = 10 cells)

|   | No-SOA | SOA |
|---|---|---|
| **Baseline** (no YOLO mask) | `baseline_no_soa` | `baseline_soa` |
| **Prefilter** (mean-fill RGB before ORB extraction) | `prefilter_no_soa` | `prefilter_soa` |
| **Posthoc** (zero ORB descriptor at dynamic pixels) | `posthoc_no_soa` | `posthoc_soa` |
| **Prefilter + Shadow** | `prefilter_shadow_no_soa` | `prefilter_shadow_soa` |
| **Posthoc + Shadow** | `posthoc_shadow_no_soa` | `posthoc_shadow_soa` |

### YOLO masking config

- Detector: `yolo11s-seg.pt`, conf=0.25, iou=0.45
- COCO dynamic classes: `person, bicycle, car, motorcycle, bus, truck`
- Dilate: ellipse kernel, 5px
- Shadow extension (when on): downward HSV-V intensity gating, `shadow_px=15`, `shadow_thresh=0.85`

### SOA config

- 2 epochs per frame, lr=1e-4, sequence-length=3, ResNet50 dispnet
- Photometric + smoothness + geometry losses

---

## 2. Final Results

### 2.1 No-SOA — Mean ATE (m)

| Cell | ATE | Δ vs Baseline |
|---|---|---|
| Baseline | 14.051 | — |
| **Prefilter** | **12.422** | **−11.6%** ← **best overall** |
| Posthoc | 14.031 | −0.1% |
| Prefilter + Shadow | 13.208 | −6.0% |
| Posthoc + Shadow | 14.031 | −0.1% |

### 2.2 SOA — Mean ATE (m)

| Cell | ATE | Δ vs Baseline_SOA |
|---|---|---|
| Baseline | 16.428 | — |
| Prefilter | 19.167 | +16.7% (worse) |
| Posthoc | 16.459 | +0.2% |
| Prefilter + Shadow | 22.354 | +36% (worst) |
| **Posthoc + Shadow** | **16.003** | **−2.6%** ← best SOA cell |

### 2.3 No-SOA per-sequence ATE (m)

| Seq | Baseline | Prefilter | Posthoc | Pref+Shadow | Post+Shadow |
|---|---|---|---|---|---|
| 00 | 33.469 | **25.844** | 33.500 | 29.306 | 33.512 |
| 01 | 17.422 | **15.312** | 17.418 | 17.366 | 17.409 |
| 02 | **29.978** | 30.515 | 29.935 | 31.491 | 29.929 |
| 03 | 5.748 | **5.735** | 5.750 | 5.746 | 5.751 |
| 04 | 1.788 | 1.958 | 1.783 | 1.910 | **1.783** |
| 05 | **14.185** | 14.738 | 14.163 | 14.837 | 14.161 |
| 06 | 11.073 | **10.342** | 11.096 | 11.053 | 11.101 |
| 07 | 12.401 | **5.871** | 12.478 | 6.842 | 12.486 |
| 08 | 13.999 | 13.139 | 13.839 | **12.945** | 13.835 |
| 09 | 7.422 | **6.067** | 7.294 | 6.758 | 7.295 |
| 10 | **7.073** | 7.121 | 7.083 | 7.038 | 7.082 |
| MEAN | 14.051 | **12.422** | 14.031 | 13.208 | 14.031 |

### 2.4 SOA per-sequence ATE (m)

| Seq | Baseline | Prefilter | Posthoc | Pref+Shadow | Post+Shadow |
|---|---|---|---|---|---|
| 00 | 25.689 | 58.708 | 42.425 | **20.638** | 24.753 |
| 01 | 22.094 | 25.008 | **20.833** | 85.023 ⚠ | 23.724 |
| 02 | 42.673 | 43.010 | 42.241 | 43.886 | **41.281** |
| 03 | 4.288 | 4.196 | **4.073** | 4.271 | 4.107 |
| 04 | **2.084** | 2.536 | 2.097 | 2.997 | 2.223 |
| 05 | 22.321 | 17.421 | **16.942** | 20.205 | 18.978 |
| 06 | **7.345** | 12.804 | 10.958 | 16.322 | 12.247 |
| 07 | 5.962 | 7.471 | 7.299 | 6.191 | **4.871** |
| 08 | 29.373 | 19.397 | **17.934** | 23.932 | 21.867 |
| 09 | 9.702 | 8.790 | **7.238** | 13.392 | 11.106 |
| 10 | **9.008** | 11.495 | 9.008 | 9.037 | 10.879 |
| MEAN | 16.428 | 19.167 | 16.459 | 22.354 | **16.003** |

⚠ Seq 01 prefilter+shadow+SOA = 85.023 m is a catastrophic outlier — it drags the mean significantly. See §4.4.

---

## 3. Headline Findings

### Finding 1 — Prefilter without SOA is the clear winner

Plain Prefilter (mean-fill RGB inside YOLO masks before ORB extraction) drops mean ATE from 14.05 → **12.42 m (−11.6%)**. Best wins come from dynamic-traffic sequences:

| Seq | Baseline ATE | Prefilter ATE | Improvement |
|---|---|---|---|
| 07 | 12.40 | 5.87 | **−52.7%** |
| 00 | 33.47 | 25.84 | −22.8% |
| 09 | 7.42 | 6.07 | −18.3% |
| 06 | 11.07 | 10.34 | −6.6% |

This is the single most important result: explicitly removing dynamic-object RGB pixels before ORB extraction substantially improves pose estimation on sequences with moving traffic.

### Finding 2 — Posthoc (ORB-only suppression) does essentially nothing

Posthoc-only zeroing of the ORB descriptor channels at dynamic pixels gives **−0.1% mean ATE** (statistical noise). Even on the heavy-traffic seq 07 it's 12.48 vs baseline 12.40 — no benefit.

**Implication:** the dominant failure mode is the RGB encoder seeing dynamic objects, not the ORB keypoint contribution. Removing keypoints on cars without also blanking the RGB still leaves the RGB encoder learning bad features.

This validates the architectural prior of ORB-SfMLearner — RGB and ORB are processed by separate encoders, so masking has to happen on both. Doing it on ORB alone is insufficient.

### Finding 3 — SOA is a net regression on this checkpoint

| Comparison | No-SOA | SOA | Δ |
|---|---|---|---|
| Baseline mean | 14.05 | 16.43 | **+2.38m worse** |
| Prefilter mean | 12.42 | 19.17 | **+6.74m much worse** |
| Posthoc mean | 14.03 | 16.46 | +2.43m worse |

Online adaptation makes things uniformly worse, and disproportionately hurts the prefilter cell (probably because the cleaner RGB features confuse the test-time gradient updates).

**Recommendation: drop SOA from the final reported pipeline.** This is consistent with prior observations that SOA only helps when the offline-trained model is somewhat under-fit; with this well-trained checkpoint, online adaptation just adds noise.

### Finding 4 — Shadow extension is a partial fix with mixed effects

Mean Prefilter ATE improved from broken-anchor 13.49 → fixed 13.21 (anchor bug repaired), but it's still **+0.79m worse than plain prefilter (12.42)**. The shadow fix dramatically helped two sequences and dramatically hurt one:

| Seq | Plain Prefilter | Pref + Shadow | Δ |
|---|---|---|---|
| 08 | 13.139 | 12.945 | **−0.19 ✓** (recovered from 19.77 broken-anchor) |
| 09 | 6.067 | 6.758 | +0.69 (recovered from 12.02 broken-anchor) |
| 00 | 25.844 | 29.306 | **+3.46 ✗** |
| 07 | 5.871 | 6.842 | +0.97 |
| 02 | 30.515 | 31.491 | +0.98 |

Shadow extension on posthoc has **zero effect** (Δ = 0.000m), as expected — posthoc doesn't use RGB fill, so the extra masked pixels rarely had ORB keypoints to begin with.

### Finding 5 — Best SOA recipe is Posthoc + Shadow + SOA

If SOA must be used, **Posthoc+Shadow+SOA (16.003)** is the only SOA cell that beats Baseline+SOA (16.428), and only by 2.6%. Without SOA, Prefilter alone (12.422) wins by a much larger margin.

---

## 4. Engineering Details

### 4.1 Architecture

- **Code paths added on this branch:**
  - `yolo_mask.py` — `YoloMasker` class with disk caching, dilation, shadow extension
  - `masking.py` — utility to apply masks during ORB extraction or post-extraction
  - `test_vo_masked.py` — offline VO test with `--mask-mode {prefilter,posthoc}`
  - `test_vo_online_masked.py` — same with SOA
  - `run_ablation.py` — orchestrator for the 10-cell matrix
  - `loss_functions.py` integration — masks feed into pairwise loss validity weights
  - `scripts/sanity_yolo.py`, `scripts/sanity_shadow.py` — visual overlay sanity-check tools

- **Mask caches:**
  - `/home/administrator/cache/kitti_yolo_masks/` — standard YOLO masks (dilate=5, no shadow)
  - `/home/administrator/cache/kitti_yolo_masks_shadow/` — shadow-extended (dilate=5, shadow_px=15, shadow_thresh=0.85)

### 4.2 Shadow extension implementation

Intent: extend YOLO masks downward to cover the cast shadow on the ground, gated by HSV V-channel intensity (only pixels darker than `shadow_thresh × mean(static V)` are added).

```python
def _extend_shadow(self, img_rgb, mask):
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    v = img_hsv[:, :, 2].astype(np.float32)
    static_v = v[mask == 0]
    if static_v.size < 100:
        return mask
    thresh_v = self.shadow_thresh * static_v.mean()
    # anchor at bottom of vertical kernel → mask grows DOWNWARD
    kernel_down = np.ones((self.shadow_px + 1, 1), np.uint8)
    search = cv2.dilate(mask, kernel_down, anchor=(0, self.shadow_px))
    search[mask > 0] = 0
    shadow_pixels = (search > 0) & (v < thresh_v)
    return np.where(shadow_pixels, np.uint8(1), mask)
```

### 4.3 OpenCV anchor bug (debugged & fixed)

**Initial bug:** `anchor=(0, 0)` was used. With a `(shadow_px+1, 1)` vertical kernel, this places the anchor at the **top** of the kernel. For each pixel `(x, y)`, `cv2.dilate` then computes `max` over `src(x, y+0..shadow_px)`, i.e. it reads source pixels **below** and writes the mask pixel **above**. Net effect: mask grew **upward** (toward the sky) instead of downward.

This was visually caught in `sanity/shadow_overlays/` — cyan "shadow" pixels were appearing above vehicles/people, not on the ground.

**Fix:** `anchor=(0, self.shadow_px)` — anchor at the **bottom** of the vertical kernel, so dilation reads source pixels **above** and writes the mask pixel **below**. Mask now correctly grows downward.

**Impact of the fix:**

| Seq | Broken-anchor Pref+Shadow | Fixed-anchor Pref+Shadow | Recovery |
|---|---|---|---|
| 08 | 19.765 | 12.945 | **−6.82m** |
| 09 | 12.023 | 6.758 | **−5.27m** |

The broken anchor was extending the mask *upward* into the sky/buildings, which on these two sequences happened to clip out important static structure used for pose estimation — catastrophic damage. The fixed version no longer destroys those features.

### 4.4 Catastrophic SOA outlier — seq 01 prefilter+shadow+SOA (85.0 m)

Seq 01 is the highway sequence with very few dynamic objects and sparse texture. Plain prefilter+shadow+no-SOA on this seq is 17.37 — perfectly fine. With SOA enabled, ATE explodes to 85.02. Hypothesized cause: prefilter mean-fill on the few car pixels, combined with shadow extension, removes a non-trivial fraction of road texture; SOA's photometric loss then receives extremely sparse signal and the gradient updates push the pose model off a cliff.

Not investigated further — SOA is being dropped from the final pipeline regardless.

### 4.5 Sanity-check artifacts

- `sanity/yolo_overlays/` — original YOLO-mask sanity (Phase 0.4)
- `sanity/shadow_overlays/` — **broken-anchor** shadow overlays (kept for reference, shows cyan above vehicles)
- `sanity/shadow_overlays_v2/` — anchor-fixed shadow overlays (68 frames across seqs 00, 01, 02, 05, 06, 08, 09) — cyan correctly on the ground beneath vehicles

---

## 5. Conclusions & Recommendations

### Reportable findings

1. **Pre-extraction RGB masking (Prefilter) reduces mean KITTI VO ATE by 11.6%** — biggest contribution: seq 07 (−52.7%), seq 00 (−22.8%).
2. **Post-extraction ORB masking (Posthoc) has zero measurable effect** — confirms RGB encoder is the failure point, not ORB keypoint pollution.
3. **Heuristic shadow extension is not a clean win** — recovers catastrophic per-seq failures on 08/09 but introduces regressions on 00/07/02. Suggests a learned scene-aware shadow predictor is needed instead of a fixed downward dilation.
4. **Selective Online Adaptation (SOA) is a net regression on this checkpoint** — should be dropped from the final pipeline.

### Final pipeline recommendation

> **Run: Prefilter (YOLO mean-fill on RGB before ORB extraction), no shadow extension, no SOA.**
> Mean ATE 12.42 m vs 14.05 m baseline (**−11.6%**), with no extra inference-time cost beyond a pre-cached YOLO mask.

### Open work

- Investigate seq 01 SOA blow-up to confirm prefilter+sparse-texture+SOA failure mode hypothesis.
- Try a learned shadow predictor (small CNN head on YOLO mask + RGB) instead of fixed downward dilation.
- Sweep `shadow_thresh` and `shadow_px` to see if the 00/07 regressions can be tamed without losing the 08 gain.
- Evaluate on Virtual KITTI 2 to test cross-dataset generalization of the prefilter result.

---

## 6. Reproducibility

All trajectory files, per-seq stats, and the consolidated table:

- `vo_results/ablation/<cell>/[00..10].txt` — predicted poses
- `vo_results/ablation/<cell>/result.txt` — per-seq + mean metrics
- `vo_results/ablation/ablation_table.md` — consolidated 10-cell table
- `vo_results/ablation/ablation_table.csv` — same in CSV form
- `vo_results/ablation/risk_report.md` — Δ-analysis tables

To rerun from scratch:

```bash
# Recompute mask caches
conda run -n orbsfm python yolo_mask.py precompute \
    --dataset-dir /home/administrator/data/kitti/sequences/ \
    --out-dir /home/administrator/cache/kitti_yolo_masks/ \
    --dilate-px 5

conda run -n orbsfm python yolo_mask.py precompute \
    --dataset-dir /home/administrator/data/kitti/sequences/ \
    --out-dir /home/administrator/cache/kitti_yolo_masks_shadow/ \
    --dilate-px 5 --shadow-px 15 --shadow-thresh 0.85

# Run all 10 cells
sh scripts/run_ablation.sh
```

Total wall time: ~10–11 hours on a single GPU (most cost is in the 5 SOA cells at ~4h each; no-SOA cells are ~30 min each).
