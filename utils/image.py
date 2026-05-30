import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import to_tensor


# CPU version
def FB_blur_fusion_foreground_estimator_cpu(image, FG, B, alpha, r=90):
    if isinstance(image, Image.Image):
        image = np.array(image) / 255.0
    blurred_alpha = cv2.blur(alpha, (r, r))[:, :, None]

    blurred_FGA = cv2.blur(FG * alpha, (r, r))
    blurred_FG = blurred_FGA / (blurred_alpha + 1e-5)

    blurred_B1A = cv2.blur(B * (1 - alpha), (r, r))
    blurred_B = blurred_B1A / ((1 - blurred_alpha) + 1e-5)
    FG = blurred_FG + alpha * (image - alpha * blurred_FG - (1 - alpha) * blurred_B)
    FG = np.clip(FG, 0, 1)
    return FG, blurred_B


def FB_blur_fusion_foreground_estimator_cpu_2(image, alpha, r=90):
    # https://github.com/Photoroom/fast-foreground-estimation
    alpha = alpha[:, :, None]
    FG, blur_B = FB_blur_fusion_foreground_estimator_cpu(image, image, image, alpha, r)
    return FB_blur_fusion_foreground_estimator_cpu(image, FG, blur_B, alpha, r=6)[0]


# GPU version
def mean_blur(x, kernel_size):
    """GPU equivalent of cv2.blur for tensors of shape (B, C, H, W).

    Matches cv2.blur to fp32 precision. Even kernels anchor at floor(k/2) like
    cv2's default anchor (pad half on the left/top, half-1 on the right/bottom),
    and 'reflect' padding reproduces cv2's default BORDER_REFLECT_101.
    """
    half = kernel_size // 2
    if kernel_size % 2 == 0:
        pad_l = pad_t = half
        pad_r = pad_b = half - 1
    else:
        pad_l = pad_r = pad_t = pad_b = half

    x_padded = F.pad(x, (pad_l, pad_r, pad_t, pad_b), mode='reflect')
    return F.avg_pool2d(x_padded, kernel_size=(kernel_size, kernel_size), stride=1, count_include_pad=False)


def FB_blur_fusion_foreground_estimator_gpu(image, FG, B, alpha, r=90):
    input_dtype = image.dtype
    image, FG, B, alpha = (x.float() for x in (image, FG, B, alpha))

    blurred_alpha = mean_blur(alpha, kernel_size=r)

    blurred_FGA = mean_blur(FG * alpha, kernel_size=r)
    blurred_FG = blurred_FGA / (blurred_alpha + 1e-5)

    blurred_B1A = mean_blur(B * (1 - alpha), kernel_size=r)
    blurred_B = blurred_B1A / ((1 - blurred_alpha) + 1e-5)

    FG_output = blurred_FG + alpha * (image - alpha * blurred_FG - (1 - alpha) * blurred_B)
    FG_output = torch.clamp(FG_output, 0, 1)

    return FG_output.to(input_dtype), blurred_B.to(input_dtype)


def FB_blur_fusion_foreground_estimator_gpu_2(image, alpha, r=90):
    # https://github.com/ZhengPeng7/BiRefNet/issues/226#issuecomment-3016433728
    FG, blur_B = FB_blur_fusion_foreground_estimator_gpu(image, image, image, alpha, r)
    return FB_blur_fusion_foreground_estimator_gpu(image, FG, blur_B, alpha, r=6)[0]


def refine_foreground(image, mask, r=90, device='cuda'):
    """Refine foreground estimation from image and alpha mask (PIL Images)."""
    if mask.size != image.size:
        mask = mask.resize(image.size)

    if device == 'cuda':
        image = to_tensor(image).float().cuda().unsqueeze(0)
        mask = to_tensor(mask).float().cuda().unsqueeze(0)

        estimated_foreground = FB_blur_fusion_foreground_estimator_gpu_2(image, mask, r=r)

        estimated_foreground = estimated_foreground.squeeze()
        estimated_foreground = estimated_foreground.mul(255.0).to(torch.uint8)
        estimated_foreground = estimated_foreground.permute(1, 2, 0).contiguous().cpu().numpy().astype(np.uint8)
    else:
        image = np.array(image, dtype=np.float32) / 255.0
        mask = np.array(mask, dtype=np.float32) / 255.0
        estimated_foreground = FB_blur_fusion_foreground_estimator_cpu_2(image, mask, r=r)
        estimated_foreground = (estimated_foreground * 255.0).astype(np.uint8)

    return Image.fromarray(np.ascontiguousarray(estimated_foreground))
