import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import build_norm_layer, build_act_layer
from configs.config import config


class SemanticallyGuidedGateConv(nn.Module):
    """Convolutional SGG: fuses semantic + detail via 1x1 + 3x3 depthwise-separable convs into a
    sigmoid gate. Purely local, cheap at any resolution (used at stage 4, where window attention costs
    about a third more peak training memory)."""
    def __init__(self, semantic_channels, high_freq_channels):
        super().__init__()

        mid_channels = max(16, high_freq_channels // 4)

        self.conv_sem_align = nn.Conv2d(semantic_channels, mid_channels, 1, bias=False)
        self.conv_det_align = nn.Conv2d(high_freq_channels, mid_channels, 1, bias=False)

        self.branch_1x1 = nn.Conv2d(mid_channels * 2, mid_channels, 1, bias=False)
        self.branch_3x3 = nn.Sequential(
            nn.Conv2d(mid_channels * 2, mid_channels * 2, 3, padding=1, groups=mid_channels * 2, bias=False),
            nn.Conv2d(mid_channels * 2, mid_channels, 1, bias=False)
        )

        self.norm = build_norm_layer(mid_channels, config.norm)
        self.act = build_act_layer(config.act)
        self.conv_out = nn.Conv2d(mid_channels, high_freq_channels, kernel_size=1, bias=True)

        self._init_weights()

    def _init_weights(self):
        nn.init.constant_(self.conv_out.bias, 2.0)
        nn.init.normal_(self.conv_out.weight, std=0.001)
        nn.init.kaiming_normal_(self.conv_sem_align.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.conv_det_align.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.branch_1x1.weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.branch_3x3[0].weight, mode='fan_out', nonlinearity='relu')
        nn.init.kaiming_normal_(self.branch_3x3[1].weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x_semantic, x_high_freq):
        if x_semantic.shape[-2:] != x_high_freq.shape[-2:]:
            x_semantic = F.interpolate(x_semantic, size=x_high_freq.shape[-2:], mode='bilinear', align_corners=True)

        feat_sem = self.conv_sem_align(x_semantic)
        feat_det = self.conv_det_align(x_high_freq)
        x_fused = torch.cat([feat_sem, feat_det], dim=1)

        g = self.branch_1x1(x_fused) + self.branch_3x3(x_fused)
        g = self.norm(g)
        g = self.act(g)
        gate = torch.sigmoid(self.conv_out(g))

        return x_high_freq * gate


class PatchEmbedding(nn.Module):
    def __init__(self, in_channels, embed_dim, use_norm=True, use_act=True):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=1, bias=not use_norm)
        self.norm = build_norm_layer(embed_dim, config.norm) if use_norm else nn.Identity()
        self.act = build_act_layer(config.act) if use_act else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.proj(x)))


class SimpleConvs(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        inter_channels: int = 64,
        compress_dim: int = None,
        use_norm: bool = True,
        use_act: bool = True,
    ) -> None:
        super().__init__()

        if inter_channels is None:
            inter_channels = min(in_channels, 64)

        if compress_dim and in_channels > compress_dim:
            self.compress = PatchEmbedding(in_channels, compress_dim, use_norm, use_act)
            in_channels = compress_dim
        else:
            self.compress = None

        layers = []

        layers.append(nn.Conv2d(in_channels, inter_channels, 3, 1, 1, bias=not use_norm))
        if use_norm:
            layers.append(build_norm_layer(inter_channels, config.norm))
        if use_act:
            layers.append(build_act_layer(config.act))

        layers.append(nn.Conv2d(inter_channels, out_channels, 3, 1, 1, bias=not use_norm))
        if use_norm:
            layers.append(build_norm_layer(out_channels, config.norm))
        if use_act:
            layers.append(build_act_layer(config.act))

        self.blocks = nn.Sequential(*layers)

    def forward(self, x):
        if self.compress is not None:
            x = self.compress(x)
        return self.blocks(x)


class SemanticallyGuidedGateWindowAttn(nn.Module):
    """Window cross-attention SGG: detail queries semantic (key/value) per 16x16 window, O(N*W^2).
    Cheap at low res; window attention memory grows with resolution (about a third more peak training
    memory at stage 4 -> Conv gate there)."""
    def __init__(self, semantic_channels, high_freq_channels):
        super().__init__()
        self.window_size = getattr(config, 'sgg_window_size', 16)

        attn_dim = max(32, high_freq_channels)
        num_heads = max(1, attn_dim // 16)
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        self.attn_dim = attn_dim

        self.q_proj = nn.Sequential(
            nn.Conv2d(high_freq_channels, attn_dim, 1, bias=False),
            build_norm_layer(attn_dim, config.norm),
        )
        self.kv_proj = nn.Sequential(
            nn.Conv2d(semantic_channels, attn_dim * 2, 1, bias=False),
            build_norm_layer(attn_dim * 2, config.norm),
        )
        self.out_proj = nn.Conv2d(attn_dim, high_freq_channels, 1, bias=False)
        self.gate_proj = nn.Conv2d(high_freq_channels, high_freq_channels, 1, bias=True)

        self._init_weights()

    def _init_weights(self):
        nn.init.constant_(self.gate_proj.bias, 2.0)
        nn.init.normal_(self.gate_proj.weight, std=0.001)
        nn.init.zeros_(self.out_proj.weight)

    def _sdpa(self, q, k, v):
        # q/k/v arrive fp32 (q/kv-proj LayerNorm is autocast-promoted), forcing SDPA onto the math
        # backend (full score matrix); cast to the autocast dtype so flash/mem-efficient runs.
        if torch.is_autocast_enabled('cuda'):
            dt = torch.get_autocast_dtype('cuda')
            q, k, v = q.to(dt), k.to(dt), v.to(dt)
        q = q.contiguous() if q.stride(-1) != 1 else q
        k = k.contiguous() if k.stride(-1) != 1 else k
        v = v.contiguous() if v.stride(-1) != 1 else v
        return F.scaled_dot_product_attention(q, k, v)

    def _attention(self, q, kv, B, H, W):
        N = H * W
        q = q.flatten(2).reshape(B, self.num_heads, self.head_dim, N).transpose(2, 3)
        kv = kv.flatten(2).reshape(B, 2, self.num_heads, self.head_dim, N).permute(1, 0, 2, 4, 3)
        k, v = kv.unbind(0)
        attn_out = self._sdpa(q, k, v)
        return attn_out.transpose(2, 3).reshape(B, self.attn_dim, H, W)

    def _window_attention(self, q, kv, B, H, W):
        ws = self.window_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            q = F.pad(q, (0, pad_w, 0, pad_h))
            kv = F.pad(kv, (0, pad_w, 0, pad_h))
        Hp, Wp = H + pad_h, W + pad_w
        nH, nW = Hp // ws, Wp // ws
        Bw = B * nH * nW
        N_win = ws * ws

        q = q.reshape(B, self.attn_dim, nH, ws, nW, ws).permute(0, 2, 4, 1, 3, 5).contiguous().view(Bw, self.attn_dim, N_win)
        kv = kv.reshape(B, self.attn_dim * 2, nH, ws, nW, ws).permute(0, 2, 4, 1, 3, 5).contiguous().view(Bw, self.attn_dim * 2, N_win)

        q = q.reshape(Bw, self.num_heads, self.head_dim, N_win).transpose(2, 3)
        kv = kv.reshape(Bw, 2, self.num_heads, self.head_dim, N_win).permute(1, 0, 2, 4, 3)
        k, v = kv.unbind(0)
        attn_out = self._sdpa(q, k, v)

        attn_out = attn_out.transpose(2, 3).reshape(Bw, self.attn_dim, ws, ws)
        attn_out = attn_out.view(B, nH, nW, self.attn_dim, ws, ws).permute(0, 3, 1, 4, 2, 5).contiguous().view(B, self.attn_dim, Hp, Wp)

        if pad_h > 0 or pad_w > 0:
            attn_out = attn_out[:, :, :H, :W]
        return attn_out

    def forward(self, x_semantic, x_high_freq):
        if x_semantic.shape[-2:] != x_high_freq.shape[-2:]:
            x_semantic = F.interpolate(x_semantic, size=x_high_freq.shape[-2:], mode='bilinear', align_corners=True)

        B, _, H, W = x_high_freq.shape
        q = self.q_proj(x_high_freq)
        kv = self.kv_proj(x_semantic)

        ws = self.window_size
        if H <= ws and W <= ws:
            attn_out = self._attention(q, kv, B, H, W)
        else:
            attn_out = self._window_attention(q, kv, B, H, W)

        attn_feat = self.out_proj(attn_out)
        gate = torch.sigmoid(self.gate_proj(attn_feat))
        return x_high_freq * gate



class BasicLatBlk(nn.Module):
    def __init__(self, in_channels=64, out_channels=64, ks=1, s=1, p=0):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, ks, s, p)

    def forward(self, x):
        return self.conv(x)


# Name → class registries (config selects by string, so IDEs can
# resolve references and there is no arbitrary-code-execution surface).
SGG_REGISTRY = {
    'SemanticallyGuidedGateConv': SemanticallyGuidedGateConv,
    'SemanticallyGuidedGateWindowAttn': SemanticallyGuidedGateWindowAttn,
}

LAT_BLK_REGISTRY = {
    'BasicLatBlk': BasicLatBlk,
}
