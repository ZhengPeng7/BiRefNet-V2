import random
from PIL import Image, ImageEnhance
import numpy as np


def preproc(
    image: Image.Image,
    label: Image.Image,
    preproc_methods: list[str] = ['flip']
) -> tuple[Image.Image, Image.Image]:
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
    image: Image.Image,
    label: Image.Image
) -> tuple[Image.Image, Image.Image]:
    if random.random() > 0.5:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
        label = label.transpose(Image.FLIP_LEFT_RIGHT)
    return image, label


def random_crop(
    image: Image.Image,
    label: Image.Image,
    border_ratio: float = 0.1
) -> tuple[Image.Image, Image.Image]:
    image_width, image_height = image.size
    border = int(min(image_width, image_height) * border_ratio)

    crop_win_width = np.random.randint(image_width - border, image_width + 1)
    crop_win_height = np.random.randint(image_height - border, image_height + 1)

    left = (image_width - crop_win_width) // 2
    top = (image_height - crop_win_height) // 2
    right = (image_width + crop_win_width) // 2
    bottom = (image_height + crop_win_height) // 2

    crop_box = (left, top, right, bottom)
    return image.crop(crop_box), label.crop(crop_box)


def random_rotate(
    image: Image.Image,
    label: Image.Image,
    angle: int = 15,
    prob: float = 0.2
) -> tuple[Image.Image, Image.Image]:
    if random.random() < prob:
        random_angle = np.random.randint(-angle, angle + 1)
        image = image.rotate(random_angle, Image.BICUBIC)
        label = label.rotate(random_angle, Image.BICUBIC)
    return image, label


def color_enhance(
    image: Image.Image,
    brightness_range: tuple[float, float] = (0.5, 1.5),
    contrast_range: tuple[float, float] = (0.5, 1.5),
    color_range: tuple[float, float] = (0.0, 2.0),
    sharpness_range: tuple[float, float] = (0.0, 3.0)
) -> Image.Image:
    image = ImageEnhance.Brightness(image).enhance(random.uniform(*brightness_range))
    image = ImageEnhance.Contrast(image).enhance(random.uniform(*contrast_range))
    image = ImageEnhance.Color(image).enhance(random.uniform(*color_range))
    image = ImageEnhance.Sharpness(image).enhance(random.uniform(*sharpness_range))
    return image


def random_pepper(
    image: Image.Image,
    noise_ratio: float = 0.0015
) -> Image.Image:
    img_array = np.array(image)
    noise_count = int(noise_ratio * img_array.shape[0] * img_array.shape[1])

    rows = np.random.randint(0, img_array.shape[0], size=noise_count)
    cols = np.random.randint(0, img_array.shape[1], size=noise_count)
    values = np.random.randint(0, 2, size=noise_count) * 255

    if img_array.ndim == 3:
        img_array[rows, cols, :] = values[:, np.newaxis]
    else:
        img_array[rows, cols] = values

    return Image.fromarray(img_array)


def random_gaussian(
    image: Image.Image,
    mean: float = 0.0,
    sigma: float = 0.01
) -> Image.Image:
    img_array = np.asarray(image, dtype=np.float32) / 255.0
    noisy_img = np.clip(img_array + np.random.normal(mean, sigma, img_array.shape), 0.0, 1.0)
    return Image.fromarray((noisy_img * 255).astype(np.uint8))
