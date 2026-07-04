import torch
import torch.nn as nn
import torch.nn.functional as F
from configs.config import config
from models.modules.utils import build_norm_layer, build_act_layer


class FFN(nn.Module):
    """Token-input FFN: expects and returns (B, N, C). Caller handles BCHW↔BHWC."""
    def __init__(self, dim, hidden_dim=None, drop=0.):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x_token):
        x = self.fc1(x_token)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class BoundaryDetector(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.edge_conv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False)
        self.compress = nn.Sequential(
            nn.Conv2d(dim, dim // 4, 1, 1, 0),
            nn.GELU(),
            nn.Conv2d(dim // 4, 1, 1, 1, 0),
            nn.Sigmoid(),
        )
        self._init_edge_weights()

    def _init_edge_weights(self):
        with torch.no_grad():
            weight = self.edge_conv.weight
            nn.init.zeros_(weight)
            weight[:, 0, 1, 1] = 4.0
            weight[:, 0, 0, 1] = -1.0
            weight[:, 0, 2, 1] = -1.0
            weight[:, 0, 1, 0] = -1.0
            weight[:, 0, 1, 2] = -1.0

    def forward(self, x):
        edge_feat = self.edge_conv(x).abs()
        boundary_map = self.compress(edge_feat)
        return boundary_map


class BoundaryAwareAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=True,
        attn_drop=0.,
        proj_drop=0.,
        boundary_enhance=2.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.attn_drop_p = attn_drop
        self.boundary_enhance = boundary_enhance

        self.boundary_detector = BoundaryDetector(dim)
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.q_boundary_proj = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.hf_residual = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, 1, 0, bias=False),
        )

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W

        boundary_map = self.boundary_detector(x)
        boundary_flat = boundary_map.flatten(2).transpose(1, 2)
        x_flat = x.flatten(2).transpose(1, 2)

        q_base = self.q(x_flat)
        q_boundary = self.q_boundary_proj(x_flat)
        boundary_weight = boundary_flat * self.boundary_enhance
        q = q_base + boundary_weight * q_boundary
        q = q.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        kv = self.kv(x_flat).reshape(B, N, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)

        dropout_p = self.attn_drop_p if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=False,
            scale=self.scale,
        )

        out = out.transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        out = out.transpose(1, 2).reshape(B, C, H, W)

        hf = self.hf_residual(x)
        return out + boundary_map * hf


class BoundaryAwareTransformerBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        mlp_ratio=2.,
        qkv_bias=True,
        drop=0.,
        attn_drop=0.,
        **kwargs,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = BoundaryAwareAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FFN(dim=dim, hidden_dim=int(dim * mlp_ratio), drop=drop)

        self.gate = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        B, C, H, W = x.shape

        # Path 1: norm1 + attn — attn requires BCHW (contains BCHW conv branches).
        x_norm = x.flatten(2).transpose(1, 2)
        x_norm = self.norm1(x_norm)
        x_norm = x_norm.transpose(1, 2).reshape(B, C, H, W)
        x = x + self.attn(x_norm)

        # Path 2: norm2 + gate + ffn — stay in BHWC throughout, single reshape at end.
        x_token = x.flatten(2).transpose(1, 2)
        x_norm_token = self.norm2(x_token)
        gate = self.gate(x_norm_token)
        ffn_out = self.ffn(x_norm_token)
        combined = (gate * ffn_out).transpose(1, 2).reshape(B, C, H, W)
        return x + combined


class LargeKernelAttention(nn.Module):
    """VAN-style LKA: DW 5x5 + DW 7x7 (dilation 3) + PW 1x1 -> multiplicative attention. O(N), ERF 23."""
    def __init__(self, dim):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)
        self.dw_dilated = nn.Conv2d(dim, dim, 7, 1, 9, groups=dim, dilation=3)
        self.pw = nn.Conv2d(dim, dim, 1, 1, 0)

    def forward(self, x):
        return x * self.pw(self.dw_dilated(self.dw(x)))


class LKABlock(nn.Module):
    """Context branch via large-kernel depthwise attention: linear-cost substitute for global attention."""
    def __init__(self, dim, num_heads=8, mlp_ratio=2., **kwargs):
        super().__init__()
        self.norm1 = build_norm_layer(dim, config.norm)
        self.proj_in = nn.Conv2d(dim, dim, 1, 1, 0)
        self.act = build_act_layer(config.act)
        self.lka = LargeKernelAttention(dim)
        self.proj_out = nn.Conv2d(dim, dim, 1, 1, 0)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FFN(dim=dim, hidden_dim=int(dim * mlp_ratio))

    def forward(self, x):
        B, C, H, W = x.shape
        x = x + self.proj_out(self.lka(self.act(self.proj_in(self.norm1(x)))))
        x_token = x.flatten(2).transpose(1, 2)
        ffn_out = self.ffn(self.norm2(x_token))
        return x + ffn_out.transpose(1, 2).reshape(B, C, H, W)


class DualBranchDISBlock(nn.Module):
    def __init__(self, dim, num_heads=8, mlp_ratio=2.):
        super().__init__()
        # Branch ablation (Table 3): default both True = full dual branch.
        self.use_boundary = getattr(config, 'dual_branch_use_boundary', True)
        self.use_context = getattr(config, 'dual_branch_use_context', True)

        if self.use_boundary:
            self.boundary_branch = nn.Sequential(
                nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False),
                build_norm_layer(dim, config.norm),
                build_act_layer(config.act),
                nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False),
                build_norm_layer(dim, config.norm),
            )

        if self.use_context:
            TransformerBlockClass = TRANSFORMER_BLOCK_REGISTRY[config.transformer_block]
            self.context_branch = TransformerBlockClass(dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio)

        if self.use_boundary and self.use_context:
            self.fusion_gate = nn.Sequential(
                nn.Conv2d(dim * 2, dim, 1, 1, 0),
                nn.Sigmoid(),
            )
            self.fusion_proj = nn.Conv2d(dim * 2, dim, 1, 1, 0)

    def forward(self, x):
        if self.use_boundary and self.use_context:
            boundary_feat = self.boundary_branch(x)
            context_feat = self.context_branch(x)
            concat = torch.cat([boundary_feat, context_feat], dim=1)
            gate = self.fusion_gate(concat)
            fused = self.fusion_proj(concat)
            return gate * boundary_feat + (1 - gate) * context_feat + fused * 0.1
        if self.use_boundary:
            return self.boundary_branch(x)
        return self.context_branch(x)


# Name → class registry (config.transformer_block selects by string).
TRANSFORMER_BLOCK_REGISTRY = {
    'LKABlock': LKABlock,
    'BoundaryAwareTransformerBlock': BoundaryAwareTransformerBlock,
}
