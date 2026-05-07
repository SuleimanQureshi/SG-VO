import argparse
import copy
import json
import time
import concurrent.futures
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from imageio import imread, imsave
from skimage.transform import resize as imresize
from skimage import img_as_ubyte
from path import Path as PathPath

from models import DispResNet, PoseResNet
from logger import AverageMeter
from loss_functions import compute_smooth_loss, compute_photo_and_geometry_loss
from utils import tensor2array, compute_depth, compute_pose_with_inv, extract_orb
from masking import extract_orb_prefilter, extract_orb_posthoc
from inverse_warp import pose_vec2mat

parser = argparse.ArgumentParser(
    description='VO with online adaptation and optional YOLO dynamic-object masking',
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument('--pretrained-posenet', required=True, type=str)
parser.add_argument('--img-height', default=256, type=int)
parser.add_argument('--img-width', default=832, type=int)
parser.add_argument('--no-resize', action='store_true')
parser.add_argument('--thread', action='store_true')
parser.add_argument('--dataset-dir', type=str)
parser.add_argument('--output-dir', type=str)
parser.add_argument('--img-exts', default=['png', 'jpg', 'bmp'], nargs='*', type=str)
parser.add_argument('--rotation-mode', default='euler', choices=['euler', 'quat'], type=str)
parser.add_argument('--sequence', default='09', type=str)

# SOA arguments (identical to test_vo_online.py)
parser.add_argument('--resnet-layers', type=int, default=18, choices=[18, 50])
parser.add_argument('--pretrained-disp', default=None, metavar='PATH')
parser.add_argument('--epochs', default=2, type=int, metavar='N')
parser.add_argument('--lr', '--learning-rate', default=1e-4, type=float, metavar='LR')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M')
parser.add_argument('--beta', default=0.999, type=float, metavar='M')
parser.add_argument('--weight-decay', '--wd', default=0, type=float, metavar='W')
parser.add_argument('-c', '--geometry-consistency-weight', type=float, default=0.5, metavar='W')
parser.add_argument('-p', '--photo-loss-weight', type=float, default=1, metavar='W')
parser.add_argument('-s', '--smooth-loss-weight', type=float, default=0.1, metavar='W')
parser.add_argument('--num-scales', '--number-of-scales', type=int, default=1, metavar='W')
parser.add_argument('--with-ssim', type=int, default=1)
parser.add_argument('--with-mask', type=int, default=1)
parser.add_argument('--with-auto-mask', type=int, default=0)
parser.add_argument('--with-pretrain', type=int, default=1)
parser.add_argument('--padding-mode', type=str, choices=['zeros', 'border'], default='zeros')
parser.add_argument('--sequence-length', type=int, metavar='N', default=2)
parser.add_argument('--output-disp', action='store_true')
parser.add_argument('--output-depth', action='store_true')
parser.add_argument('--part', action='store_true')
parser.add_argument('--select-best', type=int, default=1)

# Masking arguments
parser.add_argument('--mask-mode', default='none', choices=['none', 'prefilter', 'posthoc'],
                    help='none: baseline; prefilter: mean-fill + loss masking; posthoc: ORB-side only')
parser.add_argument('--yolo-cache-dir', default=None, type=str)
parser.add_argument('--yolo-weights', default='yolo11s-seg.pt', type=str)
parser.add_argument('--photo-loss-log', default=None, type=str,
                    help='Path to write per-frame photo loss JSON (for Phase 5 spike check)')

device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


def load_tensor_image(filename, args, masker=None):
    img = imread(filename)
    h, w, _ = img.shape
    if not args.no_resize and (h != args.img_height or w != args.img_width):
        img = imresize(img, (args.img_height, args.img_width))
        img = img_as_ubyte(img)

    if masker is not None and args.mask_mode != 'none':
        stem = Path(str(filename)).stem
        mask = masker.get_mask(args.sequence, stem)
        if mask.shape != (img.shape[0], img.shape[1]):
            import cv2
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        if args.mask_mode == 'prefilter':
            orb_map, _ = extract_orb_prefilter(img, mask)
        else:
            orb_map, _ = extract_orb_posthoc(img, mask)
    else:
        orb_map = extract_orb(img)

    orb_map = orb_map.astype(np.float32)
    orb_map = np.transpose(orb_map, (2, 0, 1))
    tensor = torch.from_numpy(orb_map).unsqueeze(0) / 255.0
    tensor[:, :3] = (tensor[:, :3] - 0.45) / 0.225
    return tensor


def _mask_to_tensor(mask_np: np.ndarray, h: int, w: int) -> torch.Tensor:
    """Convert uint8 [H, W] dynamic mask to float [1, 1, H, W] tensor on device."""
    t = torch.from_numpy(mask_np.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    if t.shape[-2:] != (h, w):
        t = F.interpolate(t, (h, w), mode='nearest')
    return t.to(device)


def preload_images(test_files, args, masker=None):
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as executor:
        futures = [executor.submit(load_tensor_image, f, args, masker) for f in test_files]
        print('loading tensors ...')
        with tqdm(total=len(futures)) as pbar:
            for _ in concurrent.futures.as_completed(futures):
                pbar.update(1)
        return [fut.result() for fut in futures]


def init_models(args, device):
    weights_pose = torch.load(args.pretrained_posenet)
    pose_net = PoseResNet().to(device)
    pose_net.load_state_dict(weights_pose['state_dict'], strict=True)

    weights_disp = torch.load(args.pretrained_disp)
    disp_net = DispResNet(args.resnet_layers, False).to(device)
    disp_net.load_state_dict(weights_disp['state_dict'], strict=True)

    return pose_net, disp_net, weights_pose, weights_disp


def build_optimizer(args, pose_net, disp_net):
    return torch.optim.Adam(
        [{'params': disp_net.parameters(), 'lr': args.lr},
         {'params': pose_net.parameters(), 'lr': args.lr}],
        betas=(args.momentum, args.beta),
        weight_decay=args.weight_decay,
    )


def freeze_except_decoder(net):
    for name, param in net.named_parameters():
        param.requires_grad = ('decoder' in name)


def update_global_pose(global_pose, pose):
    pose_mat = pose_vec2mat(pose).squeeze(0).cpu().detach().numpy()
    pose_mat = np.vstack([pose_mat, [0, 0, 0, 1]])
    return global_pose @ np.linalg.inv(pose_mat)


def process_tail_poses(pose_net, test_files, start_idx, seq_len, global_pose, poses, device, args, masker=None):
    img1 = load_tensor_image(test_files[start_idx], args, masker).to(device)
    for k in range(seq_len - 2):
        img2 = load_tensor_image(test_files[start_idx + k + 1], args, masker).to(device)
        pose = pose_net(img1, img2)
        global_pose = update_global_pose(global_pose, pose)
        poses.append(global_pose[:3].reshape(1, 12))
        img1 = img2
    return global_pose, poses


def train(
    args, tgt_img, ref_imgs, intrinsics, disp_net, pose_net, optimizer, epochs,
    weights_disp_best, weights_pose_best,
    tgt_dynamic_mask=None, ref_dynamic_masks=None,
):
    global device
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter(i=4, precision=4)
    w1, w2, w3 = args.photo_loss_weight, args.smooth_loss_weight, args.geometry_consistency_weight

    disp_net.train()
    pose_net.train()

    end = time.time()
    best_error = -1

    for i in range(epochs):
        data_time.update(time.time() - end)
        tgt_img = tgt_img.to(device)
        ref_imgs = [img.to(device) for img in ref_imgs]
        intrinsics = intrinsics.to(device)

        tgt_img_forDepth = tgt_img[:, :3, :, :]
        ref_imgs_forDepth = [img[:, :3, :, :] for img in ref_imgs]

        tgt_depth, ref_depths = compute_depth(disp_net, tgt_img_forDepth, ref_imgs_forDepth)
        poses, poses_inv = compute_pose_with_inv(pose_net, tgt_img, ref_imgs)

        loss_1, loss_3 = compute_photo_and_geometry_loss(
            tgt_img_forDepth, ref_imgs_forDepth, intrinsics,
            tgt_depth, ref_depths, poses, poses_inv,
            args.num_scales, args.with_ssim, args.with_mask, args.with_auto_mask,
            args.padding_mode,
            tgt_dynamic_mask=tgt_dynamic_mask,
            ref_dynamic_masks=ref_dynamic_masks,
        )

        loss_2 = compute_smooth_loss(tgt_depth, tgt_img_forDepth, ref_depths, ref_imgs_forDepth)

        loss = w1 * loss_1 + w2 * loss_2 + w3 * loss_3
        losses.update([loss, loss_1, loss_2, loss_3])

        decisive_error = losses.val[1]
        if best_error < 0:
            best_error = decisive_error
        is_best = decisive_error < best_error
        best_error = min(best_error, decisive_error)

        if is_best:
            weights_disp_best = copy.deepcopy(disp_net.state_dict())
            weights_pose_best = copy.deepcopy(pose_net.state_dict())

        if i < epochs - 1 or epochs == 1 or args.select_best == 0:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return losses.avg, ['Total loss', 'Photo loss', 'Smooth loss', 'Consistency loss'], weights_disp_best, weights_pose_best


def main():
    args = parser.parse_args()

    masker = None
    if args.mask_mode != 'none':
        if args.yolo_cache_dir is None:
            raise ValueError('--yolo-cache-dir is required when --mask-mode != none')
        from yolo_mask import YoloMasker
        masker = YoloMasker(weights=args.yolo_weights, cache_dir=args.yolo_cache_dir)

    pose_net, disp_net, weights_pose, weights_disp = init_models(args, device)
    if args.part:
        freeze_except_decoder(pose_net)
        freeze_except_decoder(disp_net)
    weights_disp_best, weights_pose_best = weights_disp['state_dict'], weights_pose['state_dict']
    print('=> setting adam solver')
    optimizer = build_optimizer(args, pose_net, disp_net)

    image_dir = PathPath(args.dataset_dir + args.sequence + '/image_2/')
    output_dir = PathPath(args.output_dir)
    output_dir.makedirs_p()
    test_files = sum([image_dir.files('*.{}'.format(ext)) for ext in args.img_exts], [])
    test_files.sort()
    n = len(test_files)
    print(f'{n} files to test (mask_mode={args.mask_mode})')

    global_pose = np.eye(4)
    poses = [global_pose[0:3, :].reshape(1, 12)]
    intrinsics = torch.tensor(
        np.genfromtxt(image_dir / 'cam.txt').astype(np.float32).reshape((3, 3))
    )
    intrinsics = torch.unsqueeze(intrinsics, 0)

    if args.thread:
        print('loading imgs...')
        tensor_imgs_total = preload_images(test_files, args, masker)

    photo_loss_log = []

    for iter in tqdm(range(n - int(args.sequence_length) + 1)):
        tensor_imgs = []
        if args.thread:
            for i in range(args.sequence_length):
                tensor_imgs.append(tensor_imgs_total[iter + i].to(device))
        else:
            for i in range(args.sequence_length):
                tensor_imgs.append(load_tensor_image(test_files[iter + i], args, masker).to(device))

        tgt_img = tensor_imgs[0]
        ref_imgs = tensor_imgs[1:]

        # Build dynamic mask tensors for loss masking (prefilter mode only)
        tgt_dynamic_mask = None
        ref_dynamic_masks = None
        if masker is not None and args.mask_mode == 'prefilter':
            h, w = args.img_height, args.img_width
            tgt_stem = Path(str(test_files[iter])).stem
            tgt_mask_np = masker.get_mask(args.sequence, tgt_stem)
            tgt_dynamic_mask = _mask_to_tensor(tgt_mask_np, h, w)
            ref_dynamic_masks = []
            for j in range(1, args.sequence_length):
                ref_stem = Path(str(test_files[iter + j])).stem
                ref_mask_np = masker.get_mask(args.sequence, ref_stem)
                ref_dynamic_masks.append(_mask_to_tensor(ref_mask_np, h, w))

        errors, error_names, weights_disp_best, weights_pose_best = train(
            args, tgt_img, ref_imgs, intrinsics=intrinsics,
            disp_net=disp_net, pose_net=pose_net, optimizer=optimizer, epochs=args.epochs,
            weights_disp_best=weights_disp_best, weights_pose_best=weights_pose_best,
            tgt_dynamic_mask=tgt_dynamic_mask, ref_dynamic_masks=ref_dynamic_masks,
        )

        photo_loss_log.append({'iter': iter, 'photo_loss': float(errors[1])})

        if args.select_best:
            pose_net.load_state_dict(weights_pose_best, strict=True)
            disp_net.load_state_dict(weights_disp_best, strict=True)
            if args.part:
                freeze_except_decoder(pose_net)
                freeze_except_decoder(disp_net)
            optimizer = build_optimizer(args, pose_net, disp_net)

        pose = pose_net(tgt_img, ref_imgs[0])
        global_pose = update_global_pose(global_pose, pose)
        poses.append(global_pose[0:3, :].reshape(1, 12))

        tgt_img_forDepth = tgt_img[:, :3, :, :]
        if args.output_disp or args.output_depth:
            output = disp_net(tgt_img_forDepth)[0]
        file_name = 'depth/' + str(iter)
        if args.output_disp:
            disp = (255 * tensor2array(output, max_value=None, colormap='bone')).astype(np.uint8)
            imsave(output_dir / '{}_disp{}'.format(file_name, '.png'), np.transpose(disp, (1, 2, 0)))
        if args.output_depth:
            depth = 1 / output
            depth = (255 * tensor2array(depth, max_value=10, colormap='rainbow')).astype(np.uint8)
            imsave(output_dir / '{}_depth{}'.format(file_name, '.png'), np.transpose(depth, (1, 2, 0)))

        if iter == n - args.sequence_length:
            global_pose, poses = process_tail_poses(
                pose_net, test_files, n - args.sequence_length + 1,
                args.sequence_length, global_pose, poses, device, args, masker=masker,
            )

    poses = np.concatenate(poses, axis=0)
    filename = PathPath(args.output_dir + args.sequence + '.txt')
    np.savetxt(filename, poses, delimiter=' ', fmt='%1.8e')

    # Write per-frame photo loss log for spike analysis (Phase 5)
    log_path = args.photo_loss_log or str(PathPath(args.output_dir) / f'{args.sequence}_photo_loss.json')
    Path(log_path).write_text(json.dumps(photo_loss_log, indent=2))


if __name__ == '__main__':
    main()
