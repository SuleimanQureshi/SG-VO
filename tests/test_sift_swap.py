import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import (
    SIFT_DESC_DIM,
    SIFT_FEAT_CHANNELS,
    build_sift_input,
    extract_orb,
    get_sift_module,
    reflection_mask,
)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
H, W = 256, 832


@pytest.fixture(scope="module")
def sift():
    return get_sift_module(DEVICE, num_features=200)


def _normalized_rgb(batch=2, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.rand(batch, 3, H, W, generator=g)
    return ((raw - 0.45) / 0.225).to(DEVICE)


def test_constants():
    assert SIFT_DESC_DIM == 128
    assert SIFT_FEAT_CHANNELS == 129


def test_build_sift_input_shape(sift):
    rgb = _normalized_rgb(batch=3)
    out = build_sift_input(rgb, sift)
    assert out.shape == (3, 3 + SIFT_FEAT_CHANNELS, H, W)
    assert out.dtype == rgb.dtype


def test_build_sift_input_preserves_rgb_passthrough(sift):
    rgb = _normalized_rgb(batch=2)
    out = build_sift_input(rgb, sift)
    assert torch.equal(out[:, :3], rgb)


def test_mask_channel_sparse_and_descriptors_at_same_locations(sift):
    rgb = _normalized_rgb(batch=2)
    out = build_sift_input(rgb, sift)
    mask = out[:, 3]
    desc = out[:, 4:]
    n_kp = mask.sum(dim=(1, 2))
    assert (n_kp > 0).all(), "Expected SIFT to find at least one KP per image"
    assert (n_kp <= 200).all(), "Should respect num_features cap"
    # Descriptors must be zero everywhere the mask is zero (no keypoint splatted)
    no_kp = mask == 0
    zeros_at_no_kp = (desc * no_kp.unsqueeze(1)).abs().sum()
    assert zeros_at_no_kp.item() == 0.0


def test_reflection_mask_suppresses_kps(sift):
    # All-bright RGB → reflection mask covers everything → zero KPs survive
    bright = torch.ones(1, 3, H, W, device=DEVICE)
    bright_norm = (bright - 0.45) / 0.225
    out = build_sift_input(bright_norm, sift, use_reflection_mask=True)
    assert out[:, 3].sum().item() == 0


def test_reflection_mask_includes_borders():
    rgb = torch.zeros(1, 3, 32, 32, device=DEVICE)
    m = reflection_mask(rgb, intensity_thresh=0.94, border_px=3, dilate_px=0)
    assert m[0, 0, 0, :].all()
    assert m[0, 0, -1, :].all()
    assert m[0, 0, :, 0].all()
    assert m[0, 0, :, -1].all()
    assert not m[0, 0, 16, 16]


def test_reflection_mask_dilates_glare():
    rgb = torch.full((1, 3, 32, 32), 0.4, device=DEVICE)
    rgb[..., 15, 15] = 1.0
    m = reflection_mask(rgb, intensity_thresh=0.94, border_px=0, dilate_px=2)
    # Single bright pixel should grow into a 5x5 patch (dilate_px=2 → kernel 5)
    assert m[0, 0, 13:18, 13:18].all()
    assert not m[0, 0, 10, 10]


def test_pose_resnet_accepts_132_channels():
    from models.PoseResNet import PoseResNet
    model = PoseResNet(pretrained=False).to(DEVICE).eval()
    tgt = torch.randn(2, 132, H, W, device=DEVICE)
    ref = torch.randn(2, 132, H, W, device=DEVICE)
    with torch.no_grad():
        pose = model(tgt, ref)
        _, att = model(tgt, ref, output_weight=True)
    assert pose.shape == (2, 6)
    # Spatial after the encoder: H/32 x W/32 = 8 x 26 = 208
    assert att.shape == (2, 8, 208, 208)


def test_end_to_end_sift_then_pose(sift):
    from models.PoseResNet import PoseResNet
    model = PoseResNet(pretrained=False).to(DEVICE).eval()
    rgb = _normalized_rgb(batch=2)
    tgt = build_sift_input(rgb, sift, use_reflection_mask=False)
    ref = build_sift_input(rgb, sift, use_reflection_mask=True)
    with torch.no_grad():
        pose = model(tgt, ref)
    assert pose.shape == (2, 6)
    assert torch.isfinite(pose).all()


def test_extract_orb_still_works_for_ab_comparison():
    import numpy as np
    img = (np.random.rand(256, 832, 3) * 255).astype(np.uint8)
    out = extract_orb(img)
    assert out.shape == (256, 832, 36)
    # First three channels are the raw image
    np.testing.assert_array_equal(out[..., :3], img)
