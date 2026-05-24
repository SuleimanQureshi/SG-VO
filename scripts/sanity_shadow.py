#!/usr/bin/env python3
"""Visual sanity check for shadow-extended YOLO masks.

Produces 4-panel overlays:
  Original | Standard mask | Shadow-extended mask | Diff (extra shadow pixels in cyan)
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.transform import resize as imresize
from skimage import img_as_ubyte

sys.path.insert(0, str(Path(__file__).parent.parent))
from yolo_mask import YoloMasker

parser = argparse.ArgumentParser()
parser.add_argument('--dataset-dir', default='/home/administrator/data/kitti/sequences/')
parser.add_argument('--out-dir', default='sanity/shadow_overlays/')
parser.add_argument('--sequences', nargs='+', default=['00', '08', '09'])
parser.add_argument('--frames-per-seq', type=int, default=6)
parser.add_argument('--shadow-px', type=int, default=15)
parser.add_argument('--shadow-thresh', type=float, default=0.85)
parser.add_argument('--dilate-px', type=int, default=5)
parser.add_argument('--img-height', type=int, default=256)
parser.add_argument('--img-width', type=int, default=832)


def overlay(img_rgb, mask, color=(0, 0, 255), alpha=0.5):
    """Tint masked pixels on a BGR copy."""
    out = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR).copy()
    tint = np.zeros_like(out)
    tint[mask > 0] = color
    return cv2.addWeighted(out, 1.0, tint, alpha, 0)


def main():
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    masker_std = YoloMasker(dilate_px=args.dilate_px, shadow_px=0, device='cpu')
    masker_sh = YoloMasker(dilate_px=args.dilate_px,
                           shadow_px=args.shadow_px,
                           shadow_thresh=args.shadow_thresh,
                           device='cpu')

    for seq in args.sequences:
        img_dir = Path(args.dataset_dir) / seq / 'image_2'
        files = sorted(img_dir.glob('*.png'))
        if not files:
            print(f'[SKIP] no images in {img_dir}')
            continue
        n = len(files)
        idxs = [int(i * (n - 1) / (args.frames_per_seq - 1))
                for i in range(args.frames_per_seq)]

        for i in idxs:
            img_bgr = cv2.imread(str(files[i]))
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            if img_rgb.shape[:2] != (args.img_height, args.img_width):
                img_rgb = img_as_ubyte(imresize(img_rgb, (args.img_height, args.img_width)))

            m_std = masker_std.compute_mask(img_rgb)
            m_sh = masker_sh.compute_mask(img_rgb)
            extra = (m_sh > 0) & (m_std == 0)

            p_orig = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            p_std = overlay(img_rgb, m_std, color=(0, 0, 255))         # red
            p_sh = overlay(img_rgb, m_sh, color=(0, 165, 255))         # orange
            p_diff = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR).copy()
            # Standard in dim red, extra shadow pixels in bright cyan
            p_diff[m_std > 0] = (p_diff[m_std > 0] * 0.4 + np.array([0, 0, 120]) * 0.6).astype(np.uint8)
            p_diff[extra] = (0, 255, 255)

            h = img_rgb.shape[0]
            std_px = int(m_std.sum())
            sh_px = int(m_sh.sum())
            extra_px = int(extra.sum())
            pct = 100 * extra_px / max(std_px, 1)

            for panel, label in [
                (p_orig, 'Original'),
                (p_std, f'Std mask  ({std_px} px)'),
                (p_sh, f'Shadow mask  ({sh_px} px, +{pct:.0f}%)'),
                (p_diff, f'Extra shadow pixels (cyan) = {extra_px}'),
            ]:
                cv2.putText(panel, label, (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (255, 255, 0), 2, cv2.LINE_AA)

            composite = np.concatenate([p_orig, p_std, p_sh, p_diff], axis=0)
            out_name = out_dir / f'{seq}_{files[i].stem}_shadow.png'
            cv2.imwrite(str(out_name), composite)
            print(f'  {out_name}  std={std_px}  shadow={sh_px}  extra={extra_px} (+{pct:.0f}%)')

    print(f'\nDone. Inspect {out_dir}')
    print(f'Params: shadow_px={args.shadow_px}, shadow_thresh={args.shadow_thresh}')


if __name__ == '__main__':
    main()
