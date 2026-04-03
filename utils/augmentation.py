import random
from PIL import Image
import numpy as np
from torchvision.transforms import ColorJitter


def preproc(
    image: Image.Image,
    label: Image.Image,
    preproc_methods: list[str] = None,
    jitter_params: dict = None,
) -> tuple[Image.Image, Image.Image]:
    if preproc_methods is None:
        preproc_methods = []
    if 'flip' in preproc_methods:
        image, label = random_flip(image, label)
    if 'jitter' in preproc_methods:
        image = color_jitter(image, **(jitter_params or {}))
    if 'rotate' in preproc_methods:
        image, label = random_rotate(image, label)
    if 'crop' in preproc_methods:
        image, label = random_crop(image, label)
    if 'pepper' in preproc_methods:
        image = random_pepper(image)
    return image, label


def random_flip(
    image: Image.Image,
    label: Image.Image,
) -> tuple[Image.Image, Image.Image]:
    if random.random() > 0.5:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
        label = label.transpose(Image.FLIP_LEFT_RIGHT)
    return image, label


def color_jitter(
    image: Image.Image,
    brightness: float = 0.3,
    contrast: float = 0.3,
    saturation: float = 0.3,
    hue: float = 0.1,
) -> Image.Image:
    return ColorJitter(
        brightness=brightness, contrast=contrast,
        saturation=saturation, hue=hue,
    )(image)


def random_crop(
    image: Image.Image,
    label: Image.Image,
    border_ratio: float = 0.1,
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
    image = image.crop(crop_box).resize((image_width, image_height), Image.BILINEAR)
    label = label.crop(crop_box).resize((image_width, image_height), Image.NEAREST)
    return image, label


def random_rotate(
    image: Image.Image,
    label: Image.Image,
    angle: int = 15,
    prob: float = 0.2,
) -> tuple[Image.Image, Image.Image]:
    if random.random() < prob:
        random_angle = np.random.randint(-angle, angle + 1)
        image = image.rotate(random_angle, Image.BICUBIC, fillcolor=(128, 128, 128))
        label = label.rotate(random_angle, Image.NEAREST, fillcolor=0)
    return image, label


def random_pepper(
    image: Image.Image,
    noise_ratio: float = 0.0015,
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
