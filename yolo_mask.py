#!/usr/bin/env python3
"""YOLO11s-seg dynamic-object masker with disk caching for ORB-SfMLearner ablation.

Usage — precompute masks for a sequence:
    python yolo_mask.py precompute \\
        --dataset-dir /data/kitti/sequences/ \\
        --sequence 09 \\
        --out-dir /cache/kitti_masks/
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


class YoloMasker:
    # COCO 80-class indices for dynamic road agents
    DYNAMIC_CLASSES = {
        0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'
    }

    def __init__(
        self,
        weights: str = 'yolo11s-seg.pt',
        conf: float = 0.25,
        iou: float = 0.45,
        dilate_px: int = 5,
        shadow_px: int = 0,
        shadow_thresh: float = 0.7,
        device: str = 'cuda',
        cache_dir: str = None,
    ):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf = conf
        self.iou = iou
        self.dilate_px = dilate_px
        self.shadow_px = shadow_px
        self.shadow_thresh = shadow_thresh
        self.device = device
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._kernel = (
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1)
            )
            if dilate_px > 0
            else None
        )

    def compute_mask(self, rgb_uint8: np.ndarray) -> np.ndarray:
        """Run segmentation inference. Returns uint8 [H, W] with 1=dynamic, 0=static."""
        h, w = rgb_uint8.shape[:2]
        results = self.model(
            rgb_uint8,
            conf=self.conf,
            iou=self.iou,
            classes=list(self.DYNAMIC_CLASSES.keys()),
            device=self.device,
            verbose=False,
        )
        mask = np.zeros((h, w), dtype=np.uint8)
        for result in results:
            if result.masks is None:
                continue
            for seg in result.masks.data:
                seg_np = seg.cpu().numpy().astype(np.uint8)
                if seg_np.shape != (h, w):
                    seg_np = cv2.resize(seg_np, (w, h), interpolation=cv2.INTER_NEAREST)
                mask = np.maximum(mask, seg_np)
        if self._kernel is not None and mask.any():
            mask = cv2.dilate(mask, self._kernel)
        if self.shadow_px > 0 and mask.any():
            mask = self._extend_shadow(rgb_uint8, mask)
        return mask.astype(np.uint8)

    def _extend_shadow(self, img_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Extend mask downward to absorb cast shadows via HSV V-channel intensity gating.

        For each masked column, searches shadow_px rows below the mask boundary and
        adds pixels whose brightness is below shadow_thresh × mean static-region V.
        anchor=(0,0) on a (shadow_px+1, 1) kernel causes downward extension because
        result[r,c] = max(src[r..r-shadow_px, c]), which marks r if a mask exists ≤shadow_px
        rows above it.
        """
        img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        v = img_hsv[:, :, 2].astype(np.float32)
        static_v = v[mask == 0]
        if static_v.size < 100:
            return mask
        thresh_v = self.shadow_thresh * static_v.mean()
        # anchor at bottom of vertical kernel → dilation reads pixels ABOVE,
        # so the mask grows DOWNWARD (toward the shadow on the ground).
        kernel_down = np.ones((self.shadow_px + 1, 1), np.uint8)
        search = cv2.dilate(mask, kernel_down, anchor=(0, self.shadow_px))
        search[mask > 0] = 0  # exclude original mask region; keep only below-boundary rows
        shadow_pixels = (search > 0) & (v < thresh_v)
        return np.where(shadow_pixels, np.uint8(1), mask)

    def get_mask(self, sequence: str, stem: str) -> np.ndarray:
        """Load a precomputed mask from cache. Raises FileNotFoundError if missing."""
        if self.cache_dir is None:
            raise ValueError('cache_dir not configured in YoloMasker')
        path = self.cache_dir / sequence / f'{stem}.npy'
        if not path.exists():
            raise FileNotFoundError(
                f'No cached mask at {path}. '
                f'Run: python yolo_mask.py precompute --sequence {sequence} --out-dir <cache_dir>'
            )
        return np.load(str(path))

    def visualize_overlay(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Overlay dynamic pixels with a red tint. img is RGB uint8; returns BGR uint8."""
        out = img.copy().astype(np.float32)
        dyn = mask.astype(bool)
        out[dyn] = out[dyn] * 0.4 + np.array([0.0, 0.0, 200.0]) * 0.6
        return out.clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# CLI: precompute
# ---------------------------------------------------------------------------

def _collect_img_files(img_dir: Path):
    files = []
    for ext in ['png', 'jpg', 'bmp']:
        files.extend(sorted(img_dir.glob(f'*.{ext}')))
    return files


def precompute(args):
    masker = YoloMasker(
        weights=args.yolo_weights,
        conf=args.conf,
        iou=args.iou,
        dilate_px=args.dilate_px,
        shadow_px=args.shadow_px,
        shadow_thresh=args.shadow_thresh,
        device=args.device,
    )
    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.out_dir)

    if args.sequence:
        img_dir = dataset_dir / args.sequence / 'image_2'
        sequences = [(args.sequence, _collect_img_files(img_dir))]
    else:
        seq_dirs = sorted(d for d in dataset_dir.iterdir() if d.is_dir())
        sequences = []
        for seq_d in seq_dirs:
            img_d = seq_d / 'image_2'
            if not img_d.exists():
                continue
            files = _collect_img_files(img_d)
            if files:
                sequences.append((seq_d.name, files))

    for sequence, img_files in sequences:
        cache_seq = out_dir / sequence
        cache_seq.mkdir(parents=True, exist_ok=True)

        stats = []
        for img_path in tqdm(img_files, desc=f'Seq {sequence}'):
            stem = img_path.stem
            cache_path = cache_seq / f'{stem}.npy'
            if cache_path.exists() and not args.force:
                continue
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            mask = masker.compute_mask(rgb)
            np.save(str(cache_path), mask)

            frac = float(mask.mean())
            from utils import extract_orb
            kp_map = extract_orb(rgb)
            n_kp_after = int(kp_map[:, :, 3][~mask.astype(bool)].sum())
            stats.append({
                'stem': stem,
                'fraction_masked': round(frac, 6),
                'n_orb_kp_after_masking': n_kp_after,
            })

        stats_path = cache_seq / '_stats.json'
        existing = json.loads(stats_path.read_text()) if stats_path.exists() else []
        existing.extend(stats)
        stats_path.write_text(json.dumps(existing, indent=2))
        print(f'[{sequence}] {len(img_files)} frames processed → stats at {stats_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='YOLO dynamic-mask precomputation')
    sub = parser.add_subparsers(dest='command')

    pc = sub.add_parser('precompute', help='Precompute and cache per-frame segmentation masks')
    pc.add_argument('--dataset-dir', required=True,
                    help='KITTI sequences root dir (contains 00/, 01/, ... subdirs with image_2/)')
    pc.add_argument('--sequence', default=None,
                    help='Single sequence to process (e.g. 09); omit to process all')
    pc.add_argument('--out-dir', required=True, help='Cache root directory')
    pc.add_argument('--yolo-weights', default='yolo11s-seg.pt')
    pc.add_argument('--conf', type=float, default=0.25)
    pc.add_argument('--iou', type=float, default=0.45)
    pc.add_argument('--dilate-px', type=int, default=5)
    pc.add_argument('--shadow-px', type=int, default=0,
                    help='Rows to search below mask for shadow pixels (0=disabled)')
    pc.add_argument('--shadow-thresh', type=float, default=0.7,
                    help='V-channel fraction of static-mean below which pixel is shadow')
    pc.add_argument('--device', default='cuda')
    pc.add_argument('--force', action='store_true', help='Recompute even if cache file exists')

    args = parser.parse_args()
    if args.command == 'precompute':
        precompute(args)
    else:
        parser.print_help()
        sys.exit(1)
