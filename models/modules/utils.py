from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F


def parse_overlap(overlap, ks_h, ks_w):
    """Parse overlap config into (overlap_h, overlap_w). Values < 1 are treated as ratios."""
    def parse_single(val, ks):
        return int(val * ks) if val < 1 else int(val)

    if isinstance(overlap, (list, tuple)):
        return parse_single(overlap[0], ks_h), parse_single(overlap[1], ks_w)
    return parse_single(overlap, ks_h), parse_single(overlap, ks_w)


def image2patches(image, ks_h=2, ks_w=2, patch_ref=None, transformation='b c (h hg) (w wg) -> b (c hg wg) h w', overlap=0):
    """Split image into patches and merge into channel dimension."""
    if patch_ref is not None:
        ks_h, ks_w = image.shape[-2] // patch_ref.shape[-2], image.shape[-1] // patch_ref.shape[-1]

    overlap_h, overlap_w = parse_overlap(overlap, ks_h, ks_w)

    if overlap_h == 0 and overlap_w == 0:
        return rearrange(image, transformation, hg=ks_h, wg=ks_w)

    B, C, H, W = image.shape
    patch_h = ks_h + 2 * overlap_h
    patch_w = ks_w + 2 * overlap_w

    padded = F.pad(image, (overlap_w, overlap_w, overlap_h, overlap_h), mode='reflect')
    patches = padded.unfold(2, patch_h, ks_h).unfold(3, patch_w, ks_w)
    patches = patches.permute(0, 1, 4, 5, 2, 3).contiguous()
    out_h, out_w = H // ks_h, W // ks_w
    return patches.view(B, C * patch_h * patch_w, out_h, out_w)


def get_patch_channels(in_channels, ks_h, ks_w, overlap=0):
    """Calculate output channels after image2patches."""
    overlap_h, overlap_w = parse_overlap(overlap, ks_h, ks_w)
    return in_channels * (ks_h + 2 * overlap_h) * (ks_w + 2 * overlap_w)


def patches2image(patches, ks_h=2, ks_w=2, patch_ref=None, transformation='b (c hg wg) h w -> b c (h hg) (w wg)'):
    if patch_ref is not None:
        ks_h, ks_w = patch_ref.shape[-2] // patches[0].shape[-2], patch_ref.shape[-1] // patches[0].shape[-1]
    image = rearrange(patches, transformation, hg=ks_h, wg=ks_w)
    return image


def build_act_layer(act_layer):
    """Build activation layer by name. Add new activations here as needed."""
    activations = {
        'GELU': nn.GELU,
        'ReLU': nn.ReLU,   # ablation-only (Table 2 ReLU→GELU); default is GELU
    }
    if act_layer not in activations:
        raise NotImplementedError(f'build_act_layer does not support {act_layer}')
    return activations[act_layer]()


def build_norm_layer(dim, norm_layer, in_format='channels_first', out_format='channels_first', eps=1e-6):
    """Build normalization layer by name. Add new norms here as needed."""
    layers = []
    if norm_layer == 'LN':
        if in_format == 'channels_first':
            layers.append(to_channels_last())
        layers.append(nn.LayerNorm(dim, eps=eps))
        if out_format == 'channels_first':
            layers.append(to_channels_first())
    elif norm_layer == 'BN':
        # ablation-only (Table 2 BN→LN); BatchNorm2d operates on channels_first (B,C,H,W) directly.
        layers.append(nn.BatchNorm2d(dim, eps=eps))
    else:
        raise NotImplementedError(f'build_norm_layer does not support {norm_layer}')
    return nn.Sequential(*layers)


class to_channels_first(nn.Module):
    def forward(self, x):
        return x.permute(0, 3, 1, 2)


class to_channels_last(nn.Module):
    def forward(self, x):
        return x.permute(0, 2, 3, 1)
