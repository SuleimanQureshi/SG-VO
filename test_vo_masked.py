import argparse
import concurrent.futures
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm
from imageio import imread
from skimage.transform import resize as imresize
from skimage import img_as_ubyte
from path import Path as PathPath

import models
from utils import extract_orb
from masking import extract_orb_prefilter, extract_orb_posthoc
from inverse_warp import pose_vec2mat

parser = argparse.ArgumentParser(
    description='VO evaluation with optional YOLO dynamic-object masking',
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument('--pretrained-posenet', required=True, type=str)
parser.add_argument('--img-height', default=256, type=int)
parser.add_argument('--img-width', default=832, type=int)
parser.add_argument('--no-resize', action='store_true')
parser.add_argument('--thread', action='store_true', help='Preload images with multi-threads')
parser.add_argument('--dataset-dir', type=str)
parser.add_argument('--output-dir', type=str)
parser.add_argument('--img-exts', default=['png', 'jpg', 'bmp'], nargs='*', type=str)
parser.add_argument('--rotation-mode', default='euler', choices=['euler', 'quat'], type=str)
parser.add_argument('--sequence', default='09', type=str)

# Masking arguments
parser.add_argument('--mask-mode', default='none', choices=['none', 'prefilter', 'posthoc'],
                    help='none: baseline; prefilter: mean-fill before ORB; posthoc: zero ORB after extraction')
parser.add_argument('--yolo-cache-dir', default=None, type=str,
                    help='Root of precomputed YOLO mask cache (layout: cache_dir/sequence/stem.npy)')
parser.add_argument('--yolo-weights', default='yolo11s-seg.pt', type=str,
                    help='YOLO weights (only used when cache miss; prefer precomputing via yolo_mask.py)')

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


def preload_images(test_files, args, masker=None):
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as executor:
        futures = [executor.submit(load_tensor_image, f, args, masker) for f in test_files]
        print('loading tensors ...')
        with tqdm(total=len(futures)) as pbar:
            for _ in concurrent.futures.as_completed(futures):
                pbar.update(1)
        return [fut.result() for fut in futures]


def update_global_pose(global_pose, pose):
    pose_mat = pose_vec2mat(pose).squeeze(0).cpu().detach().numpy()
    pose_mat = np.vstack([pose_mat, [0, 0, 0, 1]])
    return global_pose @ np.linalg.inv(pose_mat)


def run_vo_sequence(test_files, pose_net, args, device, masker=None):
    global_pose = np.eye(4)
    poses = [global_pose[0:3, :].reshape(1, 12)]

    n = len(test_files)
    tensor_img1 = load_tensor_image(test_files[0], args, masker).to(device)

    if args.thread:
        results = preload_images(test_files, args, masker)

    for iter in tqdm(range(n - 1)):
        if args.thread:
            tensor_img2 = results[iter + 1].to(device)
        else:
            tensor_img2 = load_tensor_image(test_files[iter + 1], args, masker).to(device)

        pose = pose_net(tensor_img1, tensor_img2)
        global_pose = update_global_pose(global_pose, pose)
        poses.append(global_pose[0:3, :].reshape(1, 12))
        tensor_img1 = tensor_img2

    return np.concatenate(poses, axis=0)


@torch.no_grad()
def main():
    args = parser.parse_args()

    masker = None
    if args.mask_mode != 'none':
        if args.yolo_cache_dir is None:
            raise ValueError('--yolo-cache-dir is required when --mask-mode != none')
        from yolo_mask import YoloMasker
        masker = YoloMasker(
            weights=args.yolo_weights,
            cache_dir=args.yolo_cache_dir,
        )

    weights_pose = torch.load(args.pretrained_posenet)
    pose_net = models.PoseResNet().to(device)
    pose_net.load_state_dict(weights_pose['state_dict'], strict=True)
    pose_net.eval()

    image_dir = PathPath(args.dataset_dir + args.sequence + '/image_2/')
    output_dir = PathPath(args.output_dir)
    output_dir.makedirs_p()

    test_files = sum([image_dir.files('*.{}'.format(ext)) for ext in args.img_exts], [])
    test_files.sort()
    print(f'{len(test_files)} files to test (mask_mode={args.mask_mode})')

    poses = run_vo_sequence(test_files, pose_net, args, device, masker=masker)

    filename = PathPath(args.output_dir + args.sequence + '.txt')
    np.savetxt(filename, poses, delimiter=' ', fmt='%1.8e')


if __name__ == '__main__':
    main()
