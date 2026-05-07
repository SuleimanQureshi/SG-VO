#!/usr/bin/env python3
"""Phase 0.4 sanity check: run YOLO on 20 sampled KITTI frames, save overlay PNGs.

Usage:
    python scripts/sanity_yolo.py \\
        --dataset-dir /data/kitti/sequences/ \\
        --yolo-weights yolo11s-seg.pt \\
        --out-dir sanity/yolo_overlays/
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from imageio import imwrite
from skimage.transform import resize as imresize
from skimage import img_as_ubyte

sys.path.insert(0, str(Path(__file__).parent.parent))
from yolo_mask import YoloMasker
from utils import extract_orb

parser = argparse.ArgumentParser(description='YOLO sanity-check overlay generator')
parser.add_argument('--dataset-dir', required=True,
                    help='KITTI sequences root (contains 00/, 01/, ...)')
parser.add_argument('--yolo-weights', default='yolo11s-seg.pt')
parser.add_argument('--conf', type=float, default=0.25)
parser.add_argument('--iou', type=float, default=0.45)
parser.add_argument('--dilate-px', type=int, default=5)
parser.add_argument('--device', default='cuda')
parser.add_argument('--out-dir', default='sanity/yolo_overlays/')
parser.add_argument('--img-height', type=int, default=256)
parser.add_argument('--img-width', type=int, default=832)
# Sample 5 frames from each of these 4 sequences = 20 frames total
parser.add_argument('--sequences', nargs='+', default=['00', '01', '05', '09'])
parser.add_argument('--frames-per-seq', type=int, default=5)


def draw_keypoints(img_rgb: np.ndarray, kp_map: np.ndarray) -> np.ndarray:
    """Draw ORB keypoint locations as green circles on a BGR image."""
    out = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ys, xs = np.where(kp_map[:, :, 3] > 0)
    for y, x in zip(ys, xs):
        cv2.circle(out, (int(x), int(y)), 2, (0, 255, 0), -1)
    return out


def main():
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    masker = YoloMasker(
        weights=args.yolo_weights,
        conf=args.conf,
        iou=args.iou,
        dilate_px=args.dilate_px,
        device=args.device,
    )

    dataset_dir = Path(args.dataset_dir)
    total_saved = 0

    for seq in args.sequences:
        img_dir = dataset_dir / seq / 'image_2'
        if not img_dir.exists():
            print(f'[SKIP] {img_dir} not found')
            continue

        all_files = sorted(list(img_dir.glob('*.png')) + list(img_dir.glob('*.jpg')))
        if not all_files:
            print(f'[SKIP] No images in {img_dir}')
            continue

        # Sample evenly
        n = len(all_files)
        indices = [int(i * (n - 1) / (args.frames_per_seq - 1)) for i in range(args.frames_per_seq)]
        sampled = [all_files[i] for i in indices]

        for img_path in sampled:
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            # Resize to model input size
            if img_rgb.shape[:2] != (args.img_height, args.img_width):
                img_rgb = img_as_ubyte(imresize(img_rgb, (args.img_height, args.img_width)))

            # Compute mask and ORB on unmasked image
            mask = masker.compute_mask(img_rgb)
            kp_map = extract_orb(img_rgb)

            # Zero keypoints in masked region (same as posthoc)
            kp_map_masked = kp_map.copy()
            kp_map_masked[mask.astype(bool), 3:] = 0

            # Build 3-panel composite: original | overlay | ORB-after-masking
            overlay_bgr = masker.visualize_overlay(img_rgb, mask)
            kp_on_overlay = draw_keypoints(img_rgb, kp_map_masked)

            panel_orig = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            h, w = img_rgb.shape[:2]

            # Add text labels
            for panel, label in [(panel_orig, 'Original'),
                                  (overlay_bgr, 'Dynamic Mask (YOLO)'),
                                  (kp_on_overlay, 'ORB kp after masking')]:
                cv2.putText(panel, label, (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 0), 2, cv2.LINE_AA)

            # Add mask stats
            frac = mask.mean() * 100
            n_kp_orig = int((kp_map[:, :, 3] > 0).sum())
            n_kp_after = int((kp_map_masked[:, :, 3] > 0).sum())
            info = f'masked={frac:.1f}%  kp: {n_kp_orig} -> {n_kp_after}'
            cv2.putText(kp_on_overlay, info, (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 255), 1, cv2.LINE_AA)

            composite = np.concatenate([panel_orig, overlay_bgr, kp_on_overlay], axis=1)

            out_name = out_dir / f'{seq}_{img_path.stem}_overlay.png'
            cv2.imwrite(str(out_name), composite)
            print(f'  {out_name}  [{info}]')
            total_saved += 1

    print(f'\nSaved {total_saved} overlay images to {out_dir}')
    print('\nInspect visually:')
    print('  - Cars/trucks/persons should be fully covered')
    print('  - Static structures (buildings, road, markings) should NOT be masked')
    print('  - Green dots = retained ORB keypoints (should cluster on static structures)')
    print(f'\nConf={args.conf}, IOU={args.iou}, dilate={args.dilate_px}px')


if __name__ == '__main__':
    main()
