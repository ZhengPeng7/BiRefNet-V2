from typing import List, Tuple
import random
from PIL import Image, ImageEnhance
import numpy as np
import torch


def preproc(
    image: Image.Image, 
    label: Image.Image, 
    preproc_methods: List[str] = ['flip']
) -> Tuple[Image.Image, Image.Image]:
    """Apply data augmentation pipeline.

    Args:
        image: Input RGB image
        label: Corresponding label/mask image
        preproc_methods: List of augmentation methods to apply

    Returns:
        Augmented (image, label) tuple
    """
    if 'flip' in preproc_methods:
        image, label = cv_random_flip(image, label)
    if 'crop' in preproc_methods:
        image, label = random_crop(image, label)
    if 'rotate' in preproc_methods:
        image, label = random_rotate(image, label)
    if 'enhance' in preproc_methods:
        image = color_enhance(image)
    if 'pepper' in preproc_methods:
        image = random_pepper(image)
    return image, label


def cv_random_flip(
    img: Image.Image, 
    label: Image.Image
) -> Tuple[Image.Image, Image.Image]:
    """Randomly flip image and label horizontally with 50% probability."""
    if random.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        label = label.transpose(Image.FLIP_LEFT_RIGHT)
    return img, label


def random_crop(
    image: Image.Image, 
    label: Image.Image, 
    border_ratio: float = 0.1
) -> Tuple[Image.Image, Image.Image]:
    """Randomly crop image with center-biased sampling.

    Args:
        image: Input image
        label: Label image
        border_ratio: Minimum crop ratio (0.1 = keep at least 90% of size)

    Returns:
        Cropped (image, label) tuple
    """
    image_width, image_height = image.size
    border = int(min(image_width, image_height) * border_ratio)

    crop_win_width = np.random.randint(image_width - border, image_width + 1)
    crop_win_height = np.random.randint(image_height - border, image_height + 1)

    left = (image_width - crop_win_width) // 2
    top = (image_height - crop_win_height) // 2
    right = (image_width + crop_win_width) // 2
    bottom = (image_height + crop_win_height) // 2

    random_region = (left, top, right, bottom)
    return image.crop(random_region), label.crop(random_region)


def random_rotate(
    image: Image.Image, 
    label: Image.Image, 
    angle: int = 15,
    prob: float = 0.2
) -> Tuple[Image.Image, Image.Image]:
    """Randomly rotate image and label.

    Args:
        image: Input image
        label: Label image
        angle: Maximum rotation angle in degrees
        prob: Probability of applying rotation

    Returns:
        Rotated (image, label) tuple
    """
    mode = Image.BICUBIC
    if random.random() < prob:
        random_angle = np.random.randint(-angle, angle + 1)
        image = image.rotate(random_angle, mode)
        label = label.rotate(random_angle, mode)
    return image, label


def color_enhance(
    image: Image.Image,
    brightness_range: Tuple[float, float] = (0.5, 1.5),
    contrast_range: Tuple[float, float] = (0.5, 1.5),
    color_range: Tuple[float, float] = (0.0, 2.0),
    sharpness_range: Tuple[float, float] = (0.0, 3.0)
) -> Image.Image:
    """Apply random color augmentation.

    Args:
        image: Input RGB image
        brightness_range: Range for brightness adjustment
        contrast_range: Range for contrast adjustment
        color_range: Range for color saturation adjustment
        sharpness_range: Range for sharpness adjustment

    Returns:
        Enhanced image
    """
    brightness = random.uniform(*brightness_range)
    image = ImageEnhance.Brightness(image).enhance(brightness)

    contrast = random.uniform(*contrast_range)
    image = ImageEnhance.Contrast(image).enhance(contrast)

    color = random.uniform(*color_range)
    image = ImageEnhance.Color(image).enhance(color)

    sharpness = random.uniform(*sharpness_range)
    image = ImageEnhance.Sharpness(image).enhance(sharpness)

    return image


def random_pepper(
    img: Image.Image, 
    noise_ratio: float = 0.0015
) -> Image.Image:
    """Add salt-and-pepper noise to image (supports RGB and grayscale).

    Args:
        img: Input image (RGB or grayscale)
        noise_ratio: Ratio of pixels to add noise to

    Returns:
        Noisy image
    """
    img_array = np.array(img)
    noiseNum = int(noise_ratio * img_array.shape[0] * img_array.shape[1])

    # Vectorized version for better performance
    rows = np.random.randint(0, img_array.shape[0], size=noiseNum)
    cols = np.random.randint(0, img_array.shape[1], size=noiseNum)
    values = np.random.randint(0, 2, size=noiseNum) * 255

    if len(img_array.shape) == 3:  # RGB image
        img_array[rows, cols, :] = values[:, np.newaxis]
    else:  # Grayscale image
        img_array[rows, cols] = values

    return Image.fromarray(img_array)


def random_gaussian(
    image: Image.Image, 
    mean: float = 0.0, 
    sigma: float = 0.01
) -> Image.Image:
    """Add Gaussian noise to image (supports RGB and grayscale).

    Args:
        image: Input image (RGB or grayscale)
        mean: Mean of Gaussian distribution (in normalized scale)
        sigma: Standard deviation of Gaussian distribution (in normalized scale)

    Returns:
        Noisy image
    """
    img_array = np.asarray(image, dtype=np.float32) / 255.0
    noise = np.random.normal(mean, sigma, img_array.shape)
    noisy_img = img_array + noise
    noisy_img = np.clip(noisy_img, 0.0, 1.0)
    noisy_img = (noisy_img * 255).astype(np.uint8)
    return Image.fromarray(noisy_img)


def generate_smoothed_gt(gts: torch.Tensor, epsilon: float = 0.001) -> torch.Tensor:
    """Apply label smoothing to ground truth masks.

    Args:
        gts: Ground truth tensor with values in [0, 1]
        epsilon: Smoothing factor

    Returns:
        Smoothed ground truth tensor
    """
    new_gts = (1 - epsilon) * gts + epsilon / 2
    return new_gts
