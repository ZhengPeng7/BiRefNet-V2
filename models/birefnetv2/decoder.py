import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules.decoder_blocks import *
from ..modules.aspp import ASPP
from ..modules.utils import image2patches, get_patch_channels, build_norm_layer, build_act_layer
from ..modules.layers import (
    SimpleConvs, BasicLatBlk,
    SemanticallyGuidedGate0, SemanticallyGuidedGate1, SemanticallyGuidedGate2,
)
from configs.config import config


class InwardReferenceModule(nn.Module):
    """Inward Reference Module: processes input patches/features with optional gating"""
    def __init__(self, ipt_blk, gate=None, use_gate=False):
        super(InwardReferenceModule, self).__init__()
        self.ipt_blk = ipt_blk
        self.gate = gate
        self.use_gate = use_gate

    def forward(self, patches_or_features, target_size, semantic_features=None):
        """
        Args:
            patches_or_features: input patches or features
            target_size: target spatial size for interpolation
            semantic_features: semantic features for gating (required if use_gate=True)
        """
        inward_ref = self.ipt_blk(F.interpolate(patches_or_features, size=target_size, mode='bilinear', align_corners=True))
        if self.use_gate and self.gate is not None:
            assert semantic_features is not None, "semantic_features required when using gate"
            inward_ref = self.gate(semantic_features, inward_ref)
        return inward_ref


class OutwardReferenceModule(nn.Module):
    def __init__(self, in_channels, hidden_channels, norm, act, boundary_aware=True):
        super().__init__()
        self.gdt_convs = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, 1, 1, bias=False),
            build_norm_layer(hidden_channels, norm),
            build_act_layer(act)
        )
        self.boundary_aware = boundary_aware
        if self.boundary_aware:
            self.boundary_conv = nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels // 2, 3, 1, 1, bias=False),
                build_norm_layer(hidden_channels // 2, norm),
                build_act_layer(act),
                nn.Conv2d(hidden_channels // 2, hidden_channels // 2, 3, 1, 1, groups=hidden_channels // 2),
                build_norm_layer(hidden_channels // 2, norm)
            )
            self.fusion = nn.Conv2d(hidden_channels + hidden_channels // 2, hidden_channels, 1)
        self.gdt_convs_pred = nn.Sequential(nn.Conv2d(hidden_channels, 1, 1, 1, 0))
        self.gdt_convs_attn = nn.Sequential(nn.Conv2d(hidden_channels, in_channels, 1, 1, 0))

    def forward(self, features, supervision_map=None, out_ref=None, training=False):
        gdt_features = self.gdt_convs(features)
        if self.boundary_aware:
            boundary_features = self.boundary_conv(features)
            enhanced_features = self.fusion(torch.cat([gdt_features, boundary_features], dim=1))
            features_for_pred = enhanced_features
        else:
            features_for_pred = gdt_features
        gdt_pred = None
        gdt_label = None
        if training and supervision_map is not None and out_ref is not None:
            gdt_label = out_ref * F.interpolate(supervision_map, size=out_ref.shape[2:], mode='bilinear', align_corners=True).sigmoid()
            gdt_pred = self.gdt_convs_pred(features_for_pred).sigmoid()

        gdt_attn = self.gdt_convs_attn(features_for_pred).sigmoid()
        refined_features = features * (1 + gdt_attn)

        return refined_features, gdt_pred, gdt_label


class Decoder(nn.Module):
    def __init__(self, channels):
        super(Decoder, self).__init__()
        self.config = config
        DecoderBlock = eval(self.config.dec_blk)
        LateralBlock = eval(self.config.lat_blk)
        SGG = eval(self.config.sgg_blk) if self.config.use_SGG else None

        self.bbs_without_pyramid = ['vit', 'dino']
        self.use_pyramid_neck = any(bb_without_pyramid in self.config.bb for bb_without_pyramid in self.bbs_without_pyramid)

        # Pyramid neck layers (x1, x2, x3, x4)
        if self.use_pyramid_neck:
            self.manually_controlled_decoder_in_channels = [c * (1 + int(self.config.mul_scl_ipt == 'cat')) for c in (1536, 768, 384, 192)]
            self.pyramid_necks = nn.ModuleList([
                LateralBlock(channels[i], self.manually_controlled_decoder_in_channels[i])
                for i in range(4)
            ])

        # Inward reference configuration
        if self.config.dec_ipt:
            self.split = self.config.dec_ipt_split
            self.overlap = getattr(self.config, 'dec_ipt_overlap', 0)
            N_dec_ipt = 64
            DBlock = SimpleConvs
            ic = 64
            ipt_cha_opt = 1
            # Channel calculation: C * (ks_h + 2*overlap) * (ks_w + 2*overlap)
            # ks values for 1024x1024 input: 32, 16, 8, 4, 1 for stages 4, 3, 2, 1, final
            if self.split:
                ks_values = [32, 16, 8, 4, 1]  # patch sizes for each stage
                ipt_blk_in_channels = [get_patch_channels(3, ks, ks, self.overlap) for ks in ks_values]
            else:
                ipt_blk_in_channels = [3] * 5
            ipt_blk_out_channels = [[N_dec_ipt, channels[i]//8][ipt_cha_opt] for i in range(4)]
        else:
            self.split = None
            self.overlap = 0
            ipt_blk_out_channels = None

        # Calculate decoder block channels
        if self.use_pyramid_neck:
            bb_neck_out_channels = [c for c in self.manually_controlled_decoder_in_channels]
        else:
            bb_neck_out_channels = channels.copy()
        dec_blk_out_channels = [c for c in bb_neck_out_channels[1:]] + [bb_neck_out_channels[-1] // 2]

        if self.config.dec_ipt:
            dec_blk_in_channels = [bb_neck_out_channels[i] + ipt_blk_out_channels[max(0, i - 1)] for i in range(len(bb_neck_out_channels))]
        else:
            dec_blk_in_channels = [bb_neck_out_channels[i] for i in range(len(bb_neck_out_channels))]

        # Store channel info for forward pass
        self.bb_neck_out_channels = bb_neck_out_channels
        self.dec_blk_out_channels = dec_blk_out_channels
        self.ipt_blk_out_channels = ipt_blk_out_channels

        # Inward reference modules (5 stages: for x4, x3, x2, x1, and final output)
        if self.config.dec_ipt:
            compress_dim = getattr(self.config, 'dec_ipt_compress', None)
            ipt_blks = [
                DBlock(ipt_blk_in_channels[i], ipt_blk_out_channels[min(i, len(ipt_blk_out_channels)-1)],
                       inter_channels=ic, compress_dim=compress_dim)
                for i in range(5)
            ]
            if self.config.use_SGG:
                gates_semantic_channels = bb_neck_out_channels + [dec_blk_out_channels[3]]
                gates_highfreq_channels = [ipt_blk_out_channels[0], ipt_blk_out_channels[0],
                                          ipt_blk_out_channels[1], ipt_blk_out_channels[2], ipt_blk_out_channels[3]]
                gates = [
                    SGG(semantic_channels=gates_semantic_channels[i], high_freq_channels=gates_highfreq_channels[i])
                    for i in range(5)
                ]
            else:
                gates = [None] * 5

            self.inward_refs = nn.ModuleList([
                InwardReferenceModule(ipt_blks[i], gates[i], self.config.use_SGG)
                for i in range(5)
            ])

        # Decoder blocks (4 stages: x4 -> x3 -> x2 -> x1)
        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(dec_blk_in_channels[i], dec_blk_out_channels[i])
            for i in range(4)
        ])

        # Final output conv
        in_ch_out = dec_blk_out_channels[3] + (ipt_blk_out_channels[3] if self.config.dec_ipt else 0)
        self.conv_out1 = nn.Sequential(nn.Conv2d(in_ch_out, 1, 1, 1, 0))

        # Multi-scale supervision (3 stages: x4, x3, x2)
        if self.config.ms_supervision:
            self.conv_ms_spvns = nn.ModuleList([
                nn.Conv2d(dec_blk_out_channels[i], 1, 1, 1, 0)
                for i in range(3)  # stages 4, 3, 2
            ])

            # Outward reference modules (3 stages: x4, x3, x2)
            if self.config.out_ref:
                _N = 16
                self.outward_refs = nn.ModuleList([
                    OutwardReferenceModule(dec_blk_out_channels[i], _N, self.config.norm, self.config.act)
                    for i in range(3)  # stages 4, 3, 2
                ])


    def forward(self, features):
        # Parse input features
        if self.training and self.config.out_ref:
            outs_gdt_pred = []
            outs_gdt_label = []
            x, x1, x2, x3, x4, out_ref = features
        else:
            x, x1, x2, x3, x4 = features
            out_ref = None

        # Apply pyramid neck if needed
        feature_list = [x4, x3, x2, x1]  # From coarse to fine
        size_templates = [(x.shape[2] // (2 ** i), x.shape[3] // (2 ** i)) for i in (5, 4, 3, 2)]

        if self.use_pyramid_neck:
            for i in range(4):
                feature_list[i] = F.interpolate(feature_list[i], size=size_templates[i], mode='bilinear', align_corners=True)
                feature_list[i] = self.pyramid_necks[i](feature_list[i])

        outs = []
        prev_output = None

        # Process stages 4, 3, 2 (with multi-scale supervision and outward reference)
        for stage_idx in range(3):  # stages 4, 3, 2 (indices: 0, 1, 2)
            # Get current feature
            curr_feat = feature_list[stage_idx]

            # Fuse with previous stage output if exists
            if prev_output is not None:
                upsampled = F.interpolate(prev_output, size=curr_feat.shape[2:], mode='bilinear', align_corners=True)
                curr_feat = upsampled + curr_feat

            # Inward reference
            if self.config.dec_ipt:
                patches_batch = image2patches(x, patch_ref=curr_feat, transformation='b c (h hg) (w wg) -> b (c hg wg) h w', overlap=self.overlap) if self.split else x
                inward_ref = self.inward_refs[stage_idx](patches_batch, curr_feat.shape[2:], curr_feat)
                curr_feat = torch.cat((curr_feat, inward_ref), 1)

            # Decoder block
            curr_output = self.decoder_blocks[stage_idx](curr_feat)

            # Multi-scale supervision
            m_out = None
            if self.config.ms_supervision and self.training:
                m_out = self.conv_ms_spvns[stage_idx](curr_output)

            # Outward reference
            if self.config.out_ref:
                curr_output, gdt_pred, gdt_label = self.outward_refs[stage_idx](
                    curr_output, m_out, out_ref, self.training
                )
                if self.training and gdt_pred is not None:
                    outs_gdt_pred.append(gdt_pred)
                    outs_gdt_label.append(gdt_label)

            # Save for multi-scale supervision output
            if self.config.ms_supervision and self.training:
                outs.append(m_out)

            prev_output = curr_output

        # Process stage 1 (final stage, no multi-scale supervision or outward reference)
        curr_feat = feature_list[3]  # x1
        upsampled = F.interpolate(prev_output, size=curr_feat.shape[2:], mode='bilinear', align_corners=True)
        curr_feat = upsampled + curr_feat

        # Inward reference for stage 1
        if self.config.dec_ipt:
            patches_batch = image2patches(x, patch_ref=curr_feat, transformation='b c (h hg) (w wg) -> b (c hg wg) h w', overlap=self.overlap) if self.split else x
            inward_ref = self.inward_refs[3](patches_batch, curr_feat.shape[2:], curr_feat)
            curr_feat = torch.cat((curr_feat, inward_ref), 1)

        # Decoder block for stage 1
        curr_output = self.decoder_blocks[3](curr_feat)
        curr_output = F.interpolate(curr_output, size=x.shape[2:], mode='bilinear', align_corners=True)

        # Final inward reference
        if self.config.dec_ipt:
            patches_batch = image2patches(x, patch_ref=curr_output, transformation='b c (h hg) (w wg) -> b (c hg wg) h w', overlap=self.overlap) if self.split else x
            inward_ref = self.inward_refs[4](patches_batch, x.shape[2:], curr_output)
            curr_output = torch.cat((curr_output, inward_ref), 1)

        # Final output
        p1_out = self.conv_out1(curr_output)
        outs.append(p1_out)

        return outs if not (self.config.out_ref and self.training) else ([outs_gdt_pred, outs_gdt_label], outs)
