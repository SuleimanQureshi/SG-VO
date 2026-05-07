import numpy as np
from utils import extract_orb


def extract_orb_prefilter(rgb_uint8: np.ndarray, dynamic_mask: np.ndarray):
    """ORB extraction with dynamic pixels mean-filled before detection.

    Mean-fill produces a flat region with no gradients, so ORB finds no corners there.
    Any keypoint that nevertheless lands in the masked region is defensively zeroed.

    Returns (kp_map [H, W, 36], dynamic_mask).
    Falls back to standard extract_orb when < 100 static pixels remain.
    """
    static = ~dynamic_mask.astype(bool)
    if static.sum() < 100:
        return extract_orb(rgb_uint8), dynamic_mask
    mean_color = rgb_uint8[static].mean(axis=0).astype(np.uint8)
    rgb_filled = rgb_uint8.copy()
    rgb_filled[dynamic_mask.astype(bool)] = mean_color
    kp_map = extract_orb(rgb_filled)
    kp_map[dynamic_mask.astype(bool), 3:] = 0
    return kp_map, dynamic_mask


def extract_orb_posthoc(rgb_uint8: np.ndarray, dynamic_mask: np.ndarray):
    """Standard ORB extraction; kp flag + descriptor channels zeroed at dynamic pixels.

    RGB channels (0-2) are untouched so the RGB encoder sees the full unmodified frame.
    Returns (kp_map [H, W, 36], dynamic_mask).
    """
    kp_map = extract_orb(rgb_uint8)
    kp_map[dynamic_mask.astype(bool), 3:] = 0
    return kp_map, dynamic_mask
