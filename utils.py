from __future__ import division
import shutil
import numpy as np
import torch
import torch.nn.functional as F
from path import Path
import datetime
from collections import OrderedDict
from matplotlib import cm
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
import cv2

SIFT_DESC_DIM = 128
SIFT_FEAT_CHANNELS = 1 + SIFT_DESC_DIM
RGB_PIPELINE_MEAN = 0.45
RGB_PIPELINE_STD = 0.225

def high_res_colormap(low_res_cmap, resolution=1000, max_value=1):
    # Construct the list colormap, with interpolated values for higer resolution
    # For a linear segmented colormap, you can just specify the number of point in
    # cm.get_cmap(name, lutsize) with the parameter lutsize
    x = np.linspace(0, 1, low_res_cmap.N)
    low_res = low_res_cmap(x)
    new_x = np.linspace(0, max_value, resolution)
    high_res = np.stack([np.interp(new_x, x, low_res[:, i])
                         for i in range(low_res.shape[1])], axis=1)
    return ListedColormap(high_res)


def opencv_rainbow(resolution=1000):
    # Construct the opencv equivalent of Rainbow
    opencv_rainbow_data = (
        (0.000, (1.00, 0.00, 0.00)),
        (0.400, (1.00, 1.00, 0.00)),
        (0.600, (0.00, 1.00, 0.00)),
        (0.800, (0.00, 0.00, 1.00)),
        (1.000, (0.60, 0.00, 1.00))
    )

    return LinearSegmentedColormap.from_list('opencv_rainbow', opencv_rainbow_data, resolution)


COLORMAPS = {'rainbow': opencv_rainbow(),
             'magma': high_res_colormap(cm.get_cmap('magma')),
             'bone': cm.get_cmap('bone', 10000)}


def tensor2array(tensor, max_value=None, colormap='rainbow'):
    tensor = tensor.detach().cpu()
    if max_value is None:
        max_value = tensor.max().item()
    if tensor.ndimension() == 2 or tensor.size(0) == 1:
        norm_array = tensor.squeeze().numpy()/max_value
        array = COLORMAPS[colormap](norm_array).astype(np.float32)
        array = array.transpose(2, 0, 1)

    elif tensor.ndimension() == 3:
        assert(tensor.size(0) == 3)
        array = 0.45 + tensor.numpy()*0.225
    return array


def save_checkpoint(save_path, dispnet_state, exp_pose_state, is_best, epoch, filename='checkpoint.pth.tar'):
    file_prefixes = ['dispnet', 'exp_pose']
    states = [dispnet_state, exp_pose_state]
    for (prefix, state) in zip(file_prefixes, states):
        torch.save(state, save_path/'{}_{}'.format(prefix, filename))

    if is_best:
        for prefix in file_prefixes:
            shutil.copyfile(save_path/'{}_{}'.format(prefix, filename),
                            save_path/'{}_model_best.pth.tar'.format(prefix+str(epoch)))

def compute_depth(disp_net, tgt_img, ref_imgs):
    tgt_depth = [1/disp for disp in disp_net(tgt_img)]

    ref_depths = []
    for ref_img in ref_imgs:
        ref_depth = [1/disp for disp in disp_net(ref_img)]
        ref_depths.append(ref_depth)

    return tgt_depth, ref_depths


def compute_pose_with_inv(pose_net, tgt_img, ref_imgs):
    poses = []
    poses_inv = []
    for ref_img in ref_imgs:
        poses.append(pose_net(tgt_img, ref_img))
        poses_inv.append(pose_net(ref_img, tgt_img))

    return poses, poses_inv

def extract_orb(original_img):
    orb = cv2.ORB_create(nfeatures=1000, scaleFactor=2)
    kp, descriptor = orb.detectAndCompute(original_img, None)
    kpMap = np.zeros((original_img.shape[0], original_img.shape[1], 36))
    kpMap[:, :, :3] = original_img
    for point, des in zip(kp, descriptor):
        kpMap[int(point.pt[1]), int(point.pt[0]), 4:] = des
        kpMap[int(point.pt[1]), int(point.pt[0]), 3] = 1
    return kpMap


_SIFT_MODULE_CACHE = {}


def get_sift_module(device, num_features=1000):
    """Return a persistent kornia SIFTFeature module bound to `device`."""
    key = (str(device), int(num_features))
    if key not in _SIFT_MODULE_CACHE:
        from kornia.feature import SIFTFeature
        module = SIFTFeature(num_features=num_features).to(device)
        module.eval()
        for p in module.parameters():
            p.requires_grad_(False)
        _SIFT_MODULE_CACHE[key] = module
    return _SIFT_MODULE_CACHE[key]


def reflection_mask(rgb_unit, intensity_thresh=0.94, border_px=4, dilate_px=6):
    """Per-image saturated-pixel + border mask, dilated for safe exclusion.

    rgb_unit: (B, 3, H, W) float in [0, 1] (denormalized RGB).
    Returns: (B, 1, H, W) bool — True where SIFT keypoints should be suppressed.
    """
    luma = rgb_unit.max(dim=1, keepdim=True).values
    mask = luma >= intensity_thresh
    if border_px > 0:
        H, W = mask.shape[-2:]
        mask[..., :border_px, :] = True
        mask[..., -border_px:, :] = True
        mask[..., :, :border_px] = True
        mask[..., :, -border_px:] = True
    if dilate_px > 0:
        k = 2 * dilate_px + 1
        dilated = F.max_pool2d(mask.float(), kernel_size=k, stride=1, padding=dilate_px)
        mask = dilated > 0.5
    return mask


def _rgb_to_grayscale(rgb_unit):
    weights = torch.tensor([0.299, 0.587, 0.114], device=rgb_unit.device, dtype=rgb_unit.dtype)
    return (rgb_unit * weights.view(1, 3, 1, 1)).sum(dim=1, keepdim=True)


def _denormalize_rgb(rgb_normalized):
    return (rgb_normalized * RGB_PIPELINE_STD + RGB_PIPELINE_MEAN).clamp(0.0, 1.0)


def build_sift_input(rgb_normalized, sift_module, use_reflection_mask=False,
                     mask_kwargs=None):
    """Run GPU SIFT and concatenate dense descriptor map to the normalized RGB.

    rgb_normalized: (B, 3, H, W) float on GPU, already ImageNet-normalized.
    sift_module: persistent SIFTFeature instance on the same device.
    Returns: (B, 3 + 1 + 128, H, W) float matching PoseResNet's expected layout.
    """
    B, _, H, W = rgb_normalized.shape
    device = rgb_normalized.device
    dtype = rgb_normalized.dtype

    rgb_unit = _denormalize_rgb(rgb_normalized)
    gray = _rgb_to_grayscale(rgb_unit)

    if use_reflection_mask:
        kwargs = mask_kwargs or {}
        suppress = reflection_mask(rgb_unit, **kwargs)
    else:
        suppress = None

    dense_flat = torch.zeros(B, SIFT_FEAT_CHANNELS, H * W, device=device, dtype=dtype)

    for b in range(B):
        with torch.no_grad():
            lafs, _, descriptors = sift_module(gray[b:b + 1])
        if lafs.shape[1] == 0:
            continue
        xy = lafs[0, :, :2, 2]
        x = xy[:, 0].round().long().clamp_(0, W - 1)
        y = xy[:, 1].round().long().clamp_(0, H - 1)
        desc = descriptors[0]

        if suppress is not None:
            keep = ~suppress[b, 0, y, x]
            if keep.any():
                x = x[keep]
                y = y[keep]
                desc = desc[keep]
            else:
                continue

        spatial_idx = y * W + x  # (N,)
        N = spatial_idx.shape[0]
        values = torch.empty(SIFT_FEAT_CHANNELS, N, device=device, dtype=dtype)
        values[0] = 1.0
        values[1:] = desc.t().to(dtype)
        dense_flat[b].scatter_(1, spatial_idx.unsqueeze(0).expand(SIFT_FEAT_CHANNELS, -1), values)

    dense = dense_flat.view(B, SIFT_FEAT_CHANNELS, H, W)
    return torch.cat([rgb_normalized, dense], dim=1)
