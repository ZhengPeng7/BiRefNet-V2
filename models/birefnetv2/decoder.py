import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules.decoder_blocks import (  # noqa: F401 - used via eval(config.dec_blk)
    BasicDecBlk, ResBlk, BasicDecBlkDualBranch,
    BasicDecBlkDualBranch_MultiScale, BasicDecBlkDualBranch_Full,
)
from ..modules.utils import image2patches, get_patch_channels, build_norm_layer, build_act_layer
from ..modules.layers import (
    SimpleConvs,
    BasicLatBlk,  # noqa: F401 - used via eval(config.lat_blk)
    SemanticallyGuidedGate1, SemanticallyGuidedGateAttnEfficient,  # noqa: F401 - used via eval(config.sgg_blk)
)
from configs.config import config


class InwardReferenceModule(nn.Module):
    def __init__(self, ipt_blk, gate=None, use_gate=False):
        super().__init__()
        self.ipt_blk = ipt_blk
        self.gate = gate
        self.use_gate = use_gate

    def forward(self, patches_or_features, target_size, semantic_features=None):
        inward_ref = self.ipt_blk(F.interpolate(patches_or_features, size=target_size, mode='bilinear', align_corners=True))
        if self.use_gate and self.gate is not None:
            assert semantic_features is not None, "semantic_features required when using gate"
            inward_ref = self.gate(semantic_features, inward_ref)
        return inward_ref


class OutwardReferenceModule(nn.Module):
    """OR module. Config toggle `or_inject` chooses between two forms of refined_features:
        - True  (original): refined = features * (1 + sigmoid(gdt_convs_attn(feat)))
        - False (pure aux): refined = features (OR only contributes boundary supervision)
    """
    def __init__(self, in_channels, hidden_channels, norm, act,
                 boundary_aware=True, or_inject=True):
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
        self.or_inject = or_inject
        if self.or_inject:
            self.gdt_convs_attn = nn.Sequential(nn.Conv2d(hidden_channels, in_channels, 1, 1, 0))

    def forward(self, features, supervision_map=None, out_ref=None, training=False):
        gdt_features = self.gdt_convs(features)
        if self.boundary_aware:
            boundary_features = self.boundary_conv(features)
            features_for_pred = self.fusion(torch.cat([gdt_features, boundary_features], dim=1))
        else:
            features_for_pred = gdt_features

        gdt_pred = None
        gdt_label = None
        if training and supervision_map is not None and out_ref is not None:
            gdt_pred = self.gdt_convs_pred(features_for_pred).sigmoid()
            gdt_label = out_ref * F.interpolate(
                supervision_map, size=out_ref.shape[2:], mode='bilinear', align_corners=True
            ).sigmoid()

        if self.or_inject:
            gdt_attn = self.gdt_convs_attn(features_for_pred).sigmoid()
            refined_features = features * (1 + gdt_attn)
        else:
            refined_features = features

        return refined_features, gdt_pred, gdt_label


class Decoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.config = config
        DecoderBlock = eval(self.config.dec_blk)
        LateralBlock = eval(self.config.lat_blk)

        self.bbs_without_pyramid = ['vit', 'dino']
        self.use_pyramid_neck = any(bb_without_pyramid in self.config.bb for bb_without_pyramid in self.bbs_without_pyramid)

        if self.use_pyramid_neck:
            self.manually_controlled_decoder_in_channels = [1536, 768, 384, 192]
            self.pyramid_necks = nn.ModuleList([
                LateralBlock(channels[i], self.manually_controlled_decoder_in_channels[i])
                for i in range(4)
            ])

        if self.config.dec_ipt:
            self.split = self.config.dec_ipt_split
            self.overlap = getattr(self.config, 'dec_ipt_overlap', 0)
            ic = 64
            if self.split:
                ks_values = [32, 16, 8, 4, 1]  # patch sizes for each stage
                ipt_blk_in_channels = [get_patch_channels(3, ks, ks, self.overlap) for ks in ks_values]
            else:
                ipt_blk_in_channels = [3] * 5
            _ipt_ref = self.manually_controlled_decoder_in_channels if self.use_pyramid_neck else list(channels)
            _ipt_chs = self.config.inward_ref_channels
            ipt_blk_out_channels = [
                (round(_ipt_ref[min(i, 3)] * v) if isinstance(v, float) else v)
                for i, v in enumerate(_ipt_chs)
            ]
        else:
            self.split = None
            self.overlap = 0
            ipt_blk_out_channels = None

        if self.use_pyramid_neck:
            bb_neck_out_channels = list(self.manually_controlled_decoder_in_channels)
        else:
            bb_neck_out_channels = channels.copy()
        dec_blk_out_channels = bb_neck_out_channels[1:] + [bb_neck_out_channels[-1] // 2]

        if self.config.dec_ipt:
            dec_blk_in_channels = [bb_neck_out_channels[i] + ipt_blk_out_channels[i] for i in range(len(bb_neck_out_channels))]
        else:
            dec_blk_in_channels = bb_neck_out_channels.copy()

        self.bb_neck_out_channels = bb_neck_out_channels
        self.dec_blk_out_channels = dec_blk_out_channels
        self.ipt_blk_out_channels = ipt_blk_out_channels

        if self.config.dec_ipt:
            compress_dim = getattr(self.config, 'dec_ipt_compress', None)

            ipt_blks = [
                SimpleConvs(
                    ipt_blk_in_channels[i], ipt_blk_out_channels[i],
                    inter_channels=ic, compress_dim=compress_dim)
                if ipt_blk_out_channels[i] > 0 else None
                for i in range(5)
            ]

            if self.config.use_SGG:
                SGG_cls = eval(self.config.sgg_blk)
                SGG_stage4 = eval(getattr(self.config, 'sgg_blk_stage4', self.config.sgg_blk))
                gates_semantic_channels = bb_neck_out_channels + [dec_blk_out_channels[3]]
                gates = [
                    (SGG_cls if i < 4 else SGG_stage4)(
                        semantic_channels=gates_semantic_channels[i], high_freq_channels=ipt_blk_out_channels[i])
                    if ipt_blk_out_channels[i] > 0 else None
                    for i in range(5)
                ]
            else:
                gates = [None] * 5

            self.inward_refs = nn.ModuleDict({
                str(i): InwardReferenceModule(ipt_blks[i], gates[i], self.config.use_SGG)
                for i in range(5) if ipt_blk_out_channels[i] > 0
            })

        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(dec_blk_in_channels[i], dec_blk_out_channels[i])
            for i in range(4)
        ])

        in_ch_out = dec_blk_out_channels[3] + (ipt_blk_out_channels[4] if self.config.dec_ipt else 0)
        self.conv_out1 = nn.Sequential(nn.Conv2d(in_ch_out, 1, 1, 1, 0))

        if self.config.ms_supervision:
            self.conv_ms_spvns = nn.ModuleList([
                nn.Conv2d(dec_blk_out_channels[i], 1, 1, 1, 0)
                for i in range(3)
            ])

            if self.config.out_ref:
                _N = 16
                self.outward_refs = nn.ModuleList([
                    OutwardReferenceModule(
                        dec_blk_out_channels[i], _N, self.config.norm, self.config.act,
                        boundary_aware=self.config.out_ref_boundary_aware,
                        or_inject=self.config.or_inject,
                    )
                    for i in range(3)
                ])


    def forward(self, features):
        if self.training and self.config.out_ref:
            outs_gdt_pred = []
            outs_gdt_label = []
            x, x1, x2, x3, x4, out_ref = features
        else:
            x, x1, x2, x3, x4 = features
            out_ref = None

        feature_list = [x4, x3, x2, x1]
        size_templates = [(x.shape[2] // (2 ** i), x.shape[3] // (2 ** i)) for i in (5, 4, 3, 2)]

        if self.use_pyramid_neck:
            for i in range(4):
                feature_list[i] = F.interpolate(feature_list[i], size=size_templates[i], mode='bilinear', align_corners=True)
                feature_list[i] = self.pyramid_necks[i](feature_list[i])

        outs = []
        prev_output = None

        for stage_idx in range(3):
            curr_feat = feature_list[stage_idx]

            if prev_output is not None:
                upsampled = F.interpolate(prev_output, size=curr_feat.shape[2:], mode='bilinear', align_corners=True)
                curr_feat = upsampled + curr_feat

            if self.config.dec_ipt and str(stage_idx) in self.inward_refs:
                patches_batch = image2patches(x, patch_ref=curr_feat, transformation='b c (h hg) (w wg) -> b (c hg wg) h w', overlap=self.overlap) if self.split else x
                inward_ref = self.inward_refs[str(stage_idx)](patches_batch, curr_feat.shape[2:], curr_feat)
                curr_feat = torch.cat((curr_feat, inward_ref), 1)

            curr_output = self.decoder_blocks[stage_idx](curr_feat)

            m_out = None
            if self.config.ms_supervision and self.training:
                m_out = self.conv_ms_spvns[stage_idx](curr_output)

            if self.config.out_ref:
                curr_output, gdt_pred, gdt_label = self.outward_refs[stage_idx](
                    curr_output, m_out, out_ref, self.training
                )
                if self.training and gdt_pred is not None:
                    outs_gdt_pred.append(gdt_pred)
                    outs_gdt_label.append(gdt_label)

            if self.config.ms_supervision and self.training:
                outs.append(m_out)

            prev_output = curr_output

        # Stage 3 (x1 resolution)
        curr_feat = feature_list[3]
        upsampled = F.interpolate(prev_output, size=curr_feat.shape[2:], mode='bilinear', align_corners=True)
        curr_feat = upsampled + curr_feat

        if self.config.dec_ipt and '3' in self.inward_refs:
            patches_batch = image2patches(x, patch_ref=curr_feat, transformation='b c (h hg) (w wg) -> b (c hg wg) h w', overlap=self.overlap) if self.split else x
            inward_ref = self.inward_refs['3'](patches_batch, curr_feat.shape[2:], curr_feat)
            curr_feat = torch.cat((curr_feat, inward_ref), 1)

        curr_output = self.decoder_blocks[3](curr_feat)

        curr_output = F.interpolate(curr_output, size=x.shape[2:], mode='bilinear', align_corners=True)

        if self.config.dec_ipt and '4' in self.inward_refs:
            patches_batch = image2patches(x, patch_ref=curr_output, transformation='b c (h hg) (w wg) -> b (c hg wg) h w', overlap=self.overlap) if self.split else x
            inward_ref = self.inward_refs['4'](patches_batch, x.shape[2:], curr_output)
            curr_output = torch.cat((curr_output, inward_ref), 1)

        p1_out = self.conv_out1(curr_output)
        outs.append(p1_out)

        return outs if not (self.config.out_ref and self.training) else ([outs_gdt_pred, outs_gdt_label], outs)
