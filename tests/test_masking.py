"""Unit tests for masking.py helpers (Phase 5 end-to-end verification)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from masking import extract_orb_prefilter, extract_orb_posthoc
from utils import extract_orb

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def sample_rgb():
    """A synthetic 256×832×3 uint8 image with enough texture for ORB detection."""
    rng = np.random.default_rng(42)
    # Checkerboard-ish pattern to guarantee ORB corners
    img = np.zeros((256, 832, 3), dtype=np.uint8)
    for i in range(0, 256, 16):
        for j in range(0, 832, 16):
            if (i // 16 + j // 16) % 2 == 0:
                img[i:i+16, j:j+16] = rng.integers(100, 200, (16, 16, 3), dtype=np.uint8)
            else:
                img[i:i+16, j:j+16] = rng.integers(50, 100, (16, 16, 3), dtype=np.uint8)
    return img


@pytest.fixture(scope='module')
def zero_mask(sample_rgb):
    return np.zeros(sample_rgb.shape[:2], dtype=np.uint8)


@pytest.fixture(scope='module')
def ones_mask(sample_rgb):
    return np.ones(sample_rgb.shape[:2], dtype=np.uint8)


@pytest.fixture(scope='module')
def partial_mask(sample_rgb):
    """Mask covering top-left quarter."""
    mask = np.zeros(sample_rgb.shape[:2], dtype=np.uint8)
    mask[:128, :416] = 1
    return mask


# ---------------------------------------------------------------------------
# extract_orb_prefilter tests
# ---------------------------------------------------------------------------

class TestPrefilter:
    def test_zero_mask_reproduces_extract_orb(self, sample_rgb, zero_mask):
        """All-zero mask must produce identical output to vanilla extract_orb."""
        baseline = extract_orb(sample_rgb)
        result, returned_mask = extract_orb_prefilter(sample_rgb, zero_mask)
        np.testing.assert_array_equal(result, baseline,
            err_msg='prefilter with zero mask should match extract_orb exactly')
        np.testing.assert_array_equal(returned_mask, zero_mask)

    def test_output_shape(self, sample_rgb, partial_mask):
        kp_map, _ = extract_orb_prefilter(sample_rgb, partial_mask)
        assert kp_map.shape == (256, 832, 36)

    def test_masked_pixels_have_no_kp_or_descriptor(self, sample_rgb, partial_mask):
        kp_map, _ = extract_orb_prefilter(sample_rgb, partial_mask)
        dyn = partial_mask.astype(bool)
        assert kp_map[dyn, 3:].sum() == 0, 'No kp flag or descriptor should remain in masked region'

    def test_rgb_channels_in_static_region_preserved(self, sample_rgb, partial_mask):
        """Static-region RGB channels should reflect the filled image (mean-fill for dynamic)."""
        kp_map, _ = extract_orb_prefilter(sample_rgb, partial_mask)
        static = ~partial_mask.astype(bool)
        np.testing.assert_array_equal(
            kp_map[static, :3].astype(np.uint8),
            sample_rgb[static],
            err_msg='Static-region RGB should be unchanged',
        )

    def test_degenerate_fallback_when_all_masked(self, sample_rgb, ones_mask):
        """Degenerate: all pixels dynamic → fall back to standard extract_orb."""
        baseline = extract_orb(sample_rgb)
        result, _ = extract_orb_prefilter(sample_rgb, ones_mask)
        # static.sum() < 100, so fallback returns extract_orb(rgb)
        np.testing.assert_array_equal(result, baseline,
            err_msg='Degenerate frame should fall back to unmasked extract_orb')


# ---------------------------------------------------------------------------
# extract_orb_posthoc tests
# ---------------------------------------------------------------------------

class TestPosthoc:
    def test_ones_mask_zeros_kp_channels_only(self, sample_rgb, ones_mask):
        """All-ones mask: channels 3: must be 0, channels 0:3 must be original RGB."""
        kp_map, _ = extract_orb_posthoc(sample_rgb, ones_mask)
        assert kp_map[:, :, 3:].sum() == 0, 'All kp flag + descriptor channels must be zero'
        np.testing.assert_array_equal(
            kp_map[:, :, :3].astype(np.uint8),
            sample_rgb,
            err_msg='RGB channels must be unchanged (posthoc only zeroes kp+descriptor)',
        )

    def test_zero_mask_reproduces_extract_orb(self, sample_rgb, zero_mask):
        baseline = extract_orb(sample_rgb)
        result, _ = extract_orb_posthoc(sample_rgb, zero_mask)
        np.testing.assert_array_equal(result, baseline,
            err_msg='posthoc with zero mask should match extract_orb exactly')

    def test_output_shape(self, sample_rgb, partial_mask):
        kp_map, _ = extract_orb_posthoc(sample_rgb, partial_mask)
        assert kp_map.shape == (256, 832, 36)

    def test_masked_region_descriptor_zero(self, sample_rgb, partial_mask):
        kp_map, _ = extract_orb_posthoc(sample_rgb, partial_mask)
        dyn = partial_mask.astype(bool)
        assert kp_map[dyn, 3:].sum() == 0, 'Masked-region kp + descriptor must be zero'

    def test_masked_region_rgb_intact(self, sample_rgb, partial_mask):
        kp_map, _ = extract_orb_posthoc(sample_rgb, partial_mask)
        dyn = partial_mask.astype(bool)
        np.testing.assert_array_equal(
            kp_map[dyn, :3].astype(np.uint8),
            sample_rgb[dyn],
            err_msg='RGB channels in masked region must be untouched (posthoc)',
        )

    def test_static_region_unchanged(self, sample_rgb, partial_mask):
        baseline = extract_orb(sample_rgb)
        kp_map, _ = extract_orb_posthoc(sample_rgb, partial_mask)
        static = ~partial_mask.astype(bool)
        np.testing.assert_array_equal(kp_map[static], baseline[static],
            err_msg='Static region should be fully unchanged in posthoc mode')


# ---------------------------------------------------------------------------
# Approach A vs Approach B difference check
# ---------------------------------------------------------------------------

class TestApproachDifference:
    def test_prefilter_and_posthoc_differ_on_partial_mask(self, sample_rgb, partial_mask):
        """Prefilter and posthoc must produce different outputs (masking is not a no-op)."""
        a, _ = extract_orb_prefilter(sample_rgb, partial_mask)
        b, _ = extract_orb_posthoc(sample_rgb, partial_mask)
        assert not np.array_equal(a, b), \
            'Prefilter and posthoc should produce different kp_maps for a non-trivial mask'
