import os
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from PIL import Image
import cv2
import torch
import torch.nn.functional as F
from torchvision.transforms import ToPILImage


def generate_gt_gdt(gts, kernel_size=5):
    """Morphological Gradient (Dilation - Erosion).
    kernel_size: 3 for 256px, 5 for 512px, 7 for 1024px."""
    gts = gts.float()
    pad = kernel_size // 2

    gts = (gts > 0.5).float()

    dilation = F.max_pool2d(gts, kernel_size=kernel_size, stride=1, padding=pad)
    erosion = -F.max_pool2d(-gts, kernel_size=kernel_size, stride=1, padding=pad)

    gdt_gt = dilation - erosion
    return gdt_gt


@torch.no_grad()
def compute_dt_chebyshev_px(gts_bin, clip_px):
    """GPU-native unsigned Chebyshev distance-to-boundary (in pixels, clipped).

    Input: gts_bin (B, 1, H, W) float in {0, 1}.
    Returns: dt (B, 1, H, W) float in [0, clip_px] — same device/dtype as input.

    Algorithm: iterative 3×3 erosion (inside) + dilation (outside); at iter i the
    pixels that just flipped are at Chebyshev distance i from the boundary. Pixels
    still unflipped after clip_px iters are saturated at clip_px.

    Compile-friendly: fixed-length loop, pure tensor ops, no scipy/numpy/CPU.
    """
    dt_in = torch.zeros_like(gts_bin)
    current = gts_bin
    for i in range(1, clip_px + 1):
        eroded = -F.max_pool2d(-current, 3, 1, 1)
        dt_in = dt_in + (current - eroded) * float(i)
        current = eroded
    dt_in = dt_in + current * float(clip_px)

    dt_out = torch.zeros_like(gts_bin)
    current = gts_bin
    for i in range(1, clip_px + 1):
        dilated = F.max_pool2d(current, 3, 1, 1)
        dt_out = dt_out + (dilated - current) * float(i)
        current = dilated
    dt_out = dt_out + (1.0 - current) * float(clip_px)

    return dt_in + dt_out


def path_to_image(path, size=(1024, 1024), color_type='rgb'):
    color_type = color_type.lower()
    if color_type == 'rgb':
        image = cv2.imread(path)
    elif color_type == 'gray':
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    else:
        print('Select the color_type to return, either to RGB or gray image.')
        return
    if size:
        image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    if color_type == 'rgb':
        image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).convert('RGB')
    else:
        image = Image.fromarray(image).convert('L')
    return image


def save_tensor_img(tensor_im, path):
    """Save a tensor of shape (1, C, H, W) or (C, H, W) to file."""
    ToPILImage()(tensor_im.squeeze(0)).save(path)


def load_single_image_pair(args_list):
    gt_path, pred_path, idx = args_list

    try:
        base = pred_path[:-4]
        valid_extensions = ['.png', '.jpg', '.PNG', '.JPG', '.JPEG']
        pred = next((base + ext for ext in valid_extensions if os.path.exists(base + ext)), None)

        if pred is None:
            print(f'Not exists: {base}.png')
            return None

        gt_ary = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        pred_ary = cv2.imread(pred, cv2.IMREAD_GRAYSCALE)

        if gt_ary is None or pred_ary is None:
            return None

        pred_ary = cv2.resize(pred_ary, (gt_ary.shape[1], gt_ary.shape[0]))

        return {
            'idx': idx,
            'gt': gt_ary,
            'pred': pred_ary,
            'gt_path': gt_path,
            'pred_path': pred
        }
    except Exception as e:
        print(f"Error loading {gt_path}: {e}")
        return None


def load_images_parallel(gt_paths, pred_paths, num_workers, verbose):
    args_list = [(gt_path, pred_path, idx)
                 for idx, (gt_path, pred_path) in enumerate(zip(gt_paths, pred_paths))]

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        if verbose:
            results = list(tqdm(executor.map(load_single_image_pair, args_list), total=len(args_list), desc="Loading images", dynamic_ncols=True))
        else:
            results = list(executor.map(load_single_image_pair, args_list))

    return [r for r in results if r is not None]
