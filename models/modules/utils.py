from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F


def parse_overlap(overlap, ks_h, ks_w):
    """
    Parse overlap configuration into (overlap_h, overlap_w) integers.

    Args:
        overlap: Can be:
            - >= 1: treated as pixel count (e.g., 4 means 4 pixels)
            - < 1: treated as ratio of patch size (e.g., 0.25 means 25% of ks)
            - list/tuple of two values: [overlap_h, overlap_w]
        ks_h, ks_w: patch sizes (kernel sizes)

    Returns:
        (overlap_h, overlap_w): tuple of integers
    """
    def parse_single(val, ks):
        if val < 1:
            return int(val * ks)
        return int(val)

    if isinstance(overlap, (list, tuple)):
        return (parse_single(overlap[0], ks_h), parse_single(overlap[1], ks_w))
    else:
        return (parse_single(overlap, ks_h), parse_single(overlap, ks_w))


def image2patches(image, ks_h=2, ks_w=2, patch_ref=None, transformation='b c (h hg) (w wg) -> b (c hg wg) h w', overlap=0):
    """
    Split image into patches and merge into channel dimension.

    Args:
        image: Input tensor (B, C, H, W)
        ks_h, ks_w: Kernel size (patch size) in height and width
        patch_ref: Reference tensor to determine output spatial size
        transformation: einops transformation string (used when overlap=0)
        overlap: Overlap config - int, float(0-1 ratio), or [h, w] list

    Returns:
        patches: (B, C * patch_area, h, w) where patch_area depends on overlap
    """
    if patch_ref is not None:
        ks_h, ks_w = image.shape[-2] // patch_ref.shape[-2], image.shape[-1] // patch_ref.shape[-1]

    # Parse overlap into (overlap_h, overlap_w) integers
    overlap_h, overlap_w = parse_overlap(overlap, ks_h, ks_w)

    if overlap_h == 0 and overlap_w == 0:
        # Original implementation: no overlap
        patches = rearrange(image, transformation, hg=ks_h, wg=ks_w)
    else:
        # With overlap: use unfold to extract overlapping patches
        B, C, H, W = image.shape

        # Patch size with overlap
        patch_h = ks_h + 2 * overlap_h
        patch_w = ks_w + 2 * overlap_w

        # Pad image to handle boundary overlap
        padded = F.pad(image, (overlap_w, overlap_w, overlap_h, overlap_h), mode='reflect')

        # Use unfold to extract patches
        patches = padded.unfold(2, patch_h, ks_h).unfold(3, patch_w, ks_w)
        # patches shape: (B, C, out_h, out_w, patch_h, patch_w)

        # Rearrange to (B, C * patch_h * patch_w, out_h, out_w)
        patches = patches.permute(0, 1, 4, 5, 2, 3).contiguous()
        patches = patches.view(B, C * patch_h * patch_w, -1, patches.shape[-1])
        # Reshape to correct spatial dims
        out_h, out_w = H // ks_h, W // ks_w
        patches = patches.view(B, C * patch_h * patch_w, out_h, out_w)

    return patches


def get_patch_channels(in_channels, ks_h, ks_w, overlap=0):
    """
    Calculate output channels after image2patches.

    Args:
        in_channels: Input image channels (usually 3)
        ks_h, ks_w: Kernel size (patch size)
        overlap: Overlap config - int, float(0-1 ratio), or [h, w] list

    Returns:
        Output channels
    """
    overlap_h, overlap_w = parse_overlap(overlap, ks_h, ks_w)
    patch_h = ks_h + 2 * overlap_h
    patch_w = ks_w + 2 * overlap_w
    return in_channels * patch_h * patch_w


def patches2image(patches, ks_h=2, ks_w=2, patch_ref=None, transformation='b (c hg wg) h w -> b c (h hg) (w wg)'):
    if patch_ref is not None:
        ks_h, ks_w = patch_ref.shape[-2] // patches[0].shape[-2], patch_ref.shape[-1] // patches[0].shape[-1]
    image = rearrange(patches, transformation, hg=ks_h, wg=ks_w)
    return image


def build_act_layer(act_layer):
    if act_layer == 'ReLU':
        return nn.ReLU()
    elif act_layer == 'SiLU':
        return nn.SiLU()
    elif act_layer == 'GELU':
        return nn.GELU()
    raise NotImplementedError(f'build_act_layer does not support {act_layer}')


def build_norm_layer(dim, norm_layer, in_format='channels_first', out_format='channels_first', eps=1e-6, num_groups=32):
    layers = []
    if norm_layer == 'BN':
        if in_format == 'channels_last':
            layers.append(to_channels_first())
        layers.append(nn.BatchNorm2d(dim))
        if out_format == 'channels_last':
            layers.append(to_channels_last())
    elif norm_layer == 'LN':
        if in_format == 'channels_first':
            layers.append(to_channels_last())
        layers.append(nn.LayerNorm(dim, eps=eps))
        if out_format == 'channels_first':
            layers.append(to_channels_first())
    elif norm_layer == 'GN':
        if in_format == 'channels_last':
            layers.append(to_channels_first())
        num_groups = min(num_groups, dim)
        while dim % num_groups != 0:
            num_groups -= 1
        layers.append(nn.GroupNorm(num_groups, dim, eps=eps))
        if out_format == 'channels_last':
            layers.append(to_channels_last())
    else:
        raise NotImplementedError(f'build_norm_layer does not support {norm_layer}')
    return nn.Sequential(*layers)


class to_channels_first(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x.permute(0, 3, 1, 2)


class to_channels_last(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x.permute(0, 2, 3, 1)
