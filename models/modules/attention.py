"""
Attention modules for decoder blocks.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from configs.config import config
from models.modules.utils import build_norm_layer, build_act_layer


class FFN(nn.Module):
    """Feed-Forward Network with GELU activation."""
    def __init__(self, dim, hidden_dim=None, drop=0.):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        x = x.transpose(1, 2).reshape(B, C, H, W)
        return x.contiguous()


class BoundaryDetector(nn.Module):
    """Lightweight boundary detector using Sobel-like learned filters."""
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
    """Boundary-Aware Self-Attention for DIS tasks."""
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
        self.dim = dim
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
        x_flat = x.flatten(2).transpose(1, 2).contiguous()

        q_base = self.q(x_flat)
        q_boundary = self.q_boundary_proj(x_flat)
        boundary_weight = boundary_flat * self.boundary_enhance
        q = q_base + boundary_weight * q_boundary
        q = q.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()

        kv = self.kv(x_flat).reshape(B, N, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).contiguous()
        k, v = kv[0], kv[1]

        dropout_p = self.attn_drop_p if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=False,
            scale=self.scale,
        )

        out = out.transpose(1, 2).reshape(B, N, C).contiguous()
        out = self.proj(out)
        out = self.proj_drop(out)
        out = out.transpose(1, 2).reshape(B, C, H, W)

        hf = self.hf_residual(x)
        out = out + boundary_map * hf

        return out.contiguous()


class BoundaryAwareTransformerBlock(nn.Module):
    """Transformer block with Boundary-Aware Attention for DIS."""
    def __init__(
        self,
        dim,
        num_heads=8,
        mlp_ratio=2.,
        qkv_bias=True,
        drop=0.,
        attn_drop=0.,
        **kwargs,  # ignore unused args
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

        x_norm = x.flatten(2).transpose(1, 2)
        x_norm = self.norm1(x_norm)
        x_norm = x_norm.transpose(1, 2).reshape(B, C, H, W)
        x = x + self.attn(x_norm)

        x_norm = x.flatten(2).transpose(1, 2)
        x_norm = self.norm2(x_norm)

        gate = self.gate(x_norm)
        x_norm = x_norm.transpose(1, 2).reshape(B, C, H, W)
        ffn_out = self.ffn(x_norm)

        gate = gate.transpose(1, 2).reshape(B, C, H, W)
        x = x + gate * ffn_out

        return x.contiguous()


# ============================================================================
# Dual-Branch DIS Block
# ============================================================================

class DualBranchDISBlock(nn.Module):
    """
    Dual-Branch Block for DIS.
    - Branch 1: Boundary-focused (local conv)
    - Branch 2: Context-focused (transformer)
    """
    def __init__(self, dim, num_heads=8, mlp_ratio=2.):
        super().__init__()
        self.boundary_branch = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False),
            build_norm_layer(dim, config.norm),
            build_act_layer(config.act),
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False),
            build_norm_layer(dim, config.norm),
        )

        TransformerBlockClass = eval(config.transformer_block)
        depth = getattr(config, 'transformer_depth', 1)
        self.context_branch = nn.Sequential(*[
            TransformerBlockClass(
                dim=dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
            ) for _ in range(depth)
        ])

        self.fusion_gate = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1, 1, 0),
            nn.Sigmoid(),
        )
        self.fusion_proj = nn.Conv2d(dim * 2, dim, 1, 1, 0)

    def forward(self, x):
        boundary_feat = self.boundary_branch(x)
        context_feat = self.context_branch(x)

        concat = torch.cat([boundary_feat, context_feat], dim=1)
        gate = self.fusion_gate(concat)
        fused = self.fusion_proj(concat)
        out = gate * boundary_feat + (1 - gate) * context_feat + fused * 0.1

        return out.contiguous()
