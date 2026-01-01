import os
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from PIL import Image
import numpy as np
import cv2
import kornia
import torch
import torch.nn.functional as F
from torchvision import transforms


def generate_image_edge(x, kernel_size=5):
    """Extract edge map from input image using multiple operators.

    Args:
        x: Input image tensor (B, 3, H, W)
        kernel_size: Kernel size for Laplacian filter (should be odd, default 7 for 1024x1024)
    """
    x_gray = kornia.color.rgb_to_grayscale(x)
    lap = torch.abs(kornia.filters.laplacian(x_gray, kernel_size=kernel_size))
    sob = torch.abs(kornia.filters.sobel(x_gray))
    edge = torch.maximum(lap, sob)
    return torch.tanh(edge)


def generate_gt_edge(gts, kernel_size=5):
    """Extract boundary from ground truth mask.

    Args:
        gts: Ground truth mask tensor (B, 1, H, W)
        kernel_size: Kernel size for morphological operations (default 7 for 1024x1024)
    """
    if gts is None:
        return None
    dilated = F.max_pool2d(gts, kernel_size, stride=1, padding=kernel_size // 2)
    eroded = -F.max_pool2d(-gts, kernel_size, stride=1, padding=kernel_size // 2)
    boundary = dilated - eroded
    return boundary


def generate_gt_gdt(gts, kernel_size=5):
    """
    Generate Morphological Gradient (Dilation - Erosion).

    Args:
        gts: Ground truth mask tensor (B, 1, H, W)
        kernel_size: Kernel size for morphological operations
                     Recommended: 3 for 256x256, 5 for 512x512, 7 for 1024x1024
    """
    gts = gts.float()
    pad = kernel_size // 2

    gts = (gts > 0.5).float()

    dilation = F.max_pool2d(gts, kernel_size=kernel_size, stride=1, padding=pad)
    erosion = -F.max_pool2d(-gts, kernel_size=kernel_size, stride=1, padding=pad)

    gdt_gt = dilation - erosion
    return gdt_gt


def path_to_image(path, size=(1024, 1024), color_type=['rgb', 'gray'][0]):
    if color_type.lower() == 'rgb':
        image = cv2.imread(path)
    elif color_type.lower() == 'gray':
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    else:
        print('Select the color_type to return, either to RGB or gray image.')
        return
    if size:
        image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    if color_type.lower() == 'rgb':
        image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).convert('RGB')
    else:
        image = Image.fromarray(image).convert('L')
    return image


def save_tensor_img(tensor_im, path):
    """Save a tensor image to file.

    Args:
        tensor_im: Tensor of shape (1, C, H, W) or (C, H, W)
        path: Output file path
    """
    transforms.ToPILImage()(tensor_im.squeeze(0)).save(path)


def load_single_image_pair(args_list):
    gt_path, pred_path, idx = args_list

    try:
        pred = pred_path[:-4] + '.png'
        valid_extensions = ['.png', '.jpg', '.PNG', '.JPG', '.JPEG']
        file_exists = False
        for ext in valid_extensions:
            if os.path.exists(pred[:-4] + ext):
                pred = pred[:-4] + ext
                file_exists = True
                break

        if not file_exists:
            print(f'Not exists: {pred}')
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

    # Remove None results
    valid_results = [r for r in results if r is not None]
    return valid_results


def rgba2rgb(img):
    """
    Convert RGBA image to RGB with white background.
    Supports both PIL.Image and numpy.ndarray.
    """

    # 1. Handle PIL Image
    if isinstance(img, Image.Image):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255))
        return Image.alpha_composite(bg, img).convert("RGB")

    # 2. Handle Numpy Array (OpenCV)
    elif isinstance(img, np.ndarray):
        # Grayscale to RGB
        if img.ndim == 2:
            return np.stack([img] * 3, axis=-1)

        # Already 3 channels
        if img.shape[2] == 3:
            return img

        # RGBA to RGB (blending with white)
        elif img.shape[2] == 4:
            # Normalize alpha to 0-1 and keep shape (H, W, 1)
            alpha = img[..., 3:4].astype(float) / 255.0
            foreground = img[..., :3].astype(float)
            background = 255.0

            # Blend formula: source * alpha + bg * (1 - alpha)
            out = foreground * alpha + background * (1.0 - alpha)

            return out.clip(0, 255).astype(np.uint8)

    else:
        raise TypeError(f"Unsupported type: {type(img)}")
