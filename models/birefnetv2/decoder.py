import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules.decoder_blocks import BasicDecBlk, ResBlk
from ..modules.aspp import ASPP
from ..modules.utils import image2patches, build_norm_layer, build_act_layer
from ..modules.layers import (
    SimpleConvs, BasicLatBlk,
    SemanticallyGuidedGate0, SemanticallyGuidedGate1,
)
from configs.config import config


class Decoder(nn.Module):
    def __init__(self, channels):
        super(Decoder, self).__init__()
        self.config = config
        DecoderBlock = eval(self.config.dec_blk)
        LateralBlock = eval(self.config.lat_blk)
        SGG = (
            SemanticallyGuidedGate0, SemanticallyGuidedGate1,
        )[1]

        self.bbs_without_pyramid = ['vit', 'dino']
        self.use_pyramid_neck = any(bb_without_pyramid in self.config.bb for bb_without_pyramid in self.bbs_without_pyramid)
        if self.use_pyramid_neck:
            self.manually_controlled_decoder_in_channels = [c * (1 + int(self.config.mul_scl_ipt == 'cat')) for c in (1536, 768, 384, 192)]     # Use the channels of swin_v1_l as default.
            self.pyramid_neck_x4 = LateralBlock(channels[0], self.manually_controlled_decoder_in_channels[0])
            self.pyramid_neck_x3 = LateralBlock(channels[1], self.manually_controlled_decoder_in_channels[1])
            self.pyramid_neck_x2 = LateralBlock(channels[2], self.manually_controlled_decoder_in_channels[2])
            self.pyramid_neck_x1 = LateralBlock(channels[3], self.manually_controlled_decoder_in_channels[3])

        if self.config.dec_ipt:
            self.split = self.config.dec_ipt_split
            N_dec_ipt = 64
            DBlock = SimpleConvs
            ic = 64
            ipt_cha_opt = 1
            ipt_blk_in_channels = [2**i*3 for i in (10, 8, 6, 4, 0)] if self.split else [3] * 5
            ipt_blk_out_channels = [[N_dec_ipt, channels[i]//8][ipt_cha_opt] for i in range(4)]
            self.ipt_blk5 = DBlock(ipt_blk_in_channels[0], ipt_blk_out_channels[0], inter_channels=ic)
            self.ipt_blk4 = DBlock(ipt_blk_in_channels[1], ipt_blk_out_channels[0], inter_channels=ic)
            self.ipt_blk3 = DBlock(ipt_blk_in_channels[2], ipt_blk_out_channels[1], inter_channels=ic)
            self.ipt_blk2 = DBlock(ipt_blk_in_channels[3], ipt_blk_out_channels[2], inter_channels=ic)
            self.ipt_blk1 = DBlock(ipt_blk_in_channels[4], ipt_blk_out_channels[3], inter_channels=ic)
        else:
            self.split = None

        if self.use_pyramid_neck:
            bb_neck_out_channels = [c for c in self.manually_controlled_decoder_in_channels]
        else:
            bb_neck_out_channels = channels.copy()
        dec_blk_out_channels = [c for c in bb_neck_out_channels[1:]] + [bb_neck_out_channels[-1] // 2]
        if self.config.dec_ipt:
            dec_blk_in_channels = [bb_neck_out_channels[i] + ipt_blk_out_channels[max(0, i - 1)] for i in range(len(bb_neck_out_channels))]

            if self.config.use_SGG:
                self.gate_5 = SGG(semantic_channels=bb_neck_out_channels[0], high_freq_channels=ipt_blk_out_channels[0])
                self.gate_4 = SGG(semantic_channels=bb_neck_out_channels[1], high_freq_channels=ipt_blk_out_channels[0])
                self.gate_3 = SGG(semantic_channels=bb_neck_out_channels[2], high_freq_channels=ipt_blk_out_channels[1])
                self.gate_2 = SGG(semantic_channels=bb_neck_out_channels[3], high_freq_channels=ipt_blk_out_channels[2])
                self.gate_1 = SGG(semantic_channels=dec_blk_out_channels[3], high_freq_channels=ipt_blk_out_channels[3])
        else:
            dec_blk_in_channels = [bb_neck_out_channels[i] for i in range(len(bb_neck_out_channels))]

        self.decoder_block4 = DecoderBlock(dec_blk_in_channels[0], dec_blk_out_channels[0])     # + neck_x3
        self.decoder_block3 = DecoderBlock(dec_blk_in_channels[1], dec_blk_out_channels[1])
        self.decoder_block2 = DecoderBlock(dec_blk_in_channels[2], dec_blk_out_channels[2])
        self.decoder_block1 = DecoderBlock(dec_blk_in_channels[3], dec_blk_out_channels[3])
        in_ch_out = dec_blk_out_channels[3] + (ipt_blk_out_channels[3] if self.config.dec_ipt else 0)
        self.conv_out1 = nn.Sequential(nn.Conv2d(in_ch_out, 1, 1, 1, 0))

        if self.config.ms_supervision:
            self.conv_ms_spvn_4 = nn.Conv2d(dec_blk_out_channels[0], 1, 1, 1, 0)
            self.conv_ms_spvn_3 = nn.Conv2d(dec_blk_out_channels[1], 1, 1, 1, 0)
            self.conv_ms_spvn_2 = nn.Conv2d(dec_blk_out_channels[2], 1, 1, 1, 0)

            if self.config.out_ref:
                _N = 16
                self.gdt_convs_4 = nn.Sequential(nn.Conv2d(dec_blk_out_channels[0], _N, 3, 1, 1, bias=False), build_norm_layer(_N, self.config.norm), build_act_layer(self.config.act))
                self.gdt_convs_pred_4 = nn.Sequential(nn.Conv2d(_N, 1, 1, 1, 0))
                self.gdt_convs_attn_4 = nn.Sequential(nn.Conv2d(_N, 1, 1, 1, 0))

                self.gdt_convs_3 = nn.Sequential(nn.Conv2d(dec_blk_out_channels[1], _N, 3, 1, 1, bias=False), build_norm_layer(_N, self.config.norm), build_act_layer(self.config.act))
                self.gdt_convs_pred_3 = nn.Sequential(nn.Conv2d(_N, 1, 1, 1, 0))
                self.gdt_convs_attn_3 = nn.Sequential(nn.Conv2d(_N, 1, 1, 1, 0))

                self.gdt_convs_2 = nn.Sequential(nn.Conv2d(dec_blk_out_channels[2], _N, 3, 1, 1, bias=False), build_norm_layer(_N, self.config.norm), build_act_layer(self.config.act))
                self.gdt_convs_pred_2 = nn.Sequential(nn.Conv2d(_N, 1, 1, 1, 0))
                self.gdt_convs_attn_2 = nn.Sequential(nn.Conv2d(_N, 1, 1, 1, 0))

                self.proj_p4_to_mask = nn.Sequential(nn.Conv2d(dec_blk_out_channels[0], 1, 1, 1, 0))
                self.proj_p3_to_mask = nn.Sequential(nn.Conv2d(dec_blk_out_channels[1], 1, 1, 1, 0))
                self.proj_p2_to_mask = nn.Sequential(nn.Conv2d(dec_blk_out_channels[2], 1, 1, 1, 0))

    def forward(self, features):
        if self.training and self.config.out_ref:
            outs_gdt_pred = []
            outs_gdt_label = []
            x, x1, x2, x3, x4, gdt_gt = features
        else:
            x, x1, x2, x3, x4 = features
        size_x1_to_x4_template = [(x.shape[2] // (2 ** i), x.shape[3] // (2 ** i)) for i in (2, 3, 4, 5)]
        if self.use_pyramid_neck:
            x1 = F.interpolate(x1, size=size_x1_to_x4_template[0], mode='bilinear', align_corners=True)
            x1 = self.pyramid_neck_x1(x1)

            x2 = F.interpolate(x2, size=size_x1_to_x4_template[1], mode='bilinear', align_corners=True)
            x2 = self.pyramid_neck_x2(x2)

            x3 = F.interpolate(x3, size=size_x1_to_x4_template[2], mode='bilinear', align_corners=True)
            x3 = self.pyramid_neck_x3(x3)

            x4 = F.interpolate(x4, size=size_x1_to_x4_template[3], mode='bilinear', align_corners=True)
            x4 = self.pyramid_neck_x4(x4)
        outs = []

        if self.config.dec_ipt:
            patches_batch = image2patches(x, patch_ref=x4, transformation='b c (h hg) (w wg) -> b (c hg wg) h w') if self.split else x
            inward_ref_5 = self.ipt_blk5(F.interpolate(patches_batch, size=x4.shape[2:], mode='bilinear', align_corners=True))
            x4 = torch.cat((x4, self.gate_5(x4, inward_ref_5) if self.config.use_SGG else inward_ref_5), 1)
        p4 = self.decoder_block4(x4)
        m4 = self.conv_ms_spvn_4(p4) if self.config.ms_supervision and self.training else None
        if self.config.out_ref:
            p4_gdt = self.gdt_convs_4(p4)
            if self.training:
                # >> GT:
                gdt_label_main_4 = gdt_gt * F.interpolate(self.proj_p4_to_mask(p4).sigmoid(), size=gdt_gt.shape[2:], mode='bilinear', align_corners=True)
                outs_gdt_label.append(gdt_label_main_4)
                # >> Pred:
                gdt_pred_4 = self.gdt_convs_pred_4(p4_gdt)
                outs_gdt_pred.append(gdt_pred_4)
            gdt_attn_4 = self.gdt_convs_attn_4(p4_gdt).sigmoid()
            # >> Finally:
            p4 = p4 * (1 + gdt_attn_4)
        _p4 = F.interpolate(p4, size=x3.shape[2:], mode='bilinear', align_corners=True)
        _p3 = _p4 + x3

        if self.config.dec_ipt:
            patches_batch = image2patches(x, patch_ref=_p3, transformation='b c (h hg) (w wg) -> b (c hg wg) h w') if self.split else x
            inward_ref_4 = self.ipt_blk4(F.interpolate(patches_batch, size=x3.shape[2:], mode='bilinear', align_corners=True))
            _p3 = torch.cat((_p3, self.gate_4(_p3, inward_ref_4) if self.config.use_SGG else inward_ref_4), 1)
        p3 = self.decoder_block3(_p3)
        m3 = self.conv_ms_spvn_3(p3) if self.config.ms_supervision and self.training else None
        if self.config.out_ref:
            p3_gdt = self.gdt_convs_3(p3)
            if self.training:
                # >> GT:
                # m3 --dilation--> m3_dia
                # G_3^gt * m3_dia --> G_3^m, which is the label of gradient
                gdt_label_main_3 = gdt_gt * F.interpolate(self.proj_p3_to_mask(p3).sigmoid(), size=gdt_gt.shape[2:], mode='bilinear', align_corners=True)
                outs_gdt_label.append(gdt_label_main_3)
                # >> Pred:
                # p3 --conv--norm--> F_3^G, where F_3^G predicts the \hat{G_3} with xx
                # F_3^G --sigmoid--> A_3^G
                gdt_pred_3 = self.gdt_convs_pred_3(p3_gdt)
                outs_gdt_pred.append(gdt_pred_3)
            gdt_attn_3 = self.gdt_convs_attn_3(p3_gdt).sigmoid()
            # >> Finally:
            # p3 = p3 * A_3^G
            p3 = p3 * (1 + gdt_attn_3)
        _p3 = F.interpolate(p3, size=x2.shape[2:], mode='bilinear', align_corners=True)
        _p2 = _p3 + x2

        if self.config.dec_ipt:
            patches_batch = image2patches(x, patch_ref=_p2, transformation='b c (h hg) (w wg) -> b (c hg wg) h w') if self.split else x
            inward_ref_3 = self.ipt_blk3(F.interpolate(patches_batch, size=x2.shape[2:], mode='bilinear', align_corners=True))
            _p2 = torch.cat((_p2, self.gate_3(_p2, inward_ref_3) if self.config.use_SGG else inward_ref_3), 1)
        p2 = self.decoder_block2(_p2)

        m2 = self.conv_ms_spvn_2(p2) if self.config.ms_supervision and self.training else None
        if self.config.out_ref:
            p2_gdt = self.gdt_convs_2(p2)
            if self.training:
                # >> GT:
                gdt_label_main_2 = gdt_gt * F.interpolate(self.proj_p2_to_mask(p2).sigmoid(), size=gdt_gt.shape[2:], mode='bilinear', align_corners=True)
                outs_gdt_label.append(gdt_label_main_2)
                # >> Pred:
                gdt_pred_2 = self.gdt_convs_pred_2(p2_gdt)
                outs_gdt_pred.append(gdt_pred_2)
            gdt_attn_2 = self.gdt_convs_attn_2(p2_gdt).sigmoid()
            # >> Finally:
            p2 = p2 * (1 + gdt_attn_2)
        _p2 = F.interpolate(p2, size=x1.shape[2:], mode='bilinear', align_corners=True)
        _p1 = _p2 + x1

        if self.config.dec_ipt:
            patches_batch = image2patches(x, patch_ref=_p1, transformation='b c (h hg) (w wg) -> b (c hg wg) h w') if self.split else x
            inward_ref_2 = self.ipt_blk2(F.interpolate(patches_batch, size=x1.shape[2:], mode='bilinear', align_corners=True))
            _p1 = torch.cat((_p1, self.gate_2(_p1, inward_ref_2) if self.config.use_SGG else inward_ref_2), 1)
        _p1 = self.decoder_block1(_p1)
        _p1 = F.interpolate(_p1, size=x.shape[2:], mode='bilinear', align_corners=True)

        if self.config.dec_ipt:
            patches_batch = image2patches(x, patch_ref=_p1, transformation='b c (h hg) (w wg) -> b (c hg wg) h w') if self.split else x
            inward_ref_1 = self.ipt_blk1(F.interpolate(patches_batch, size=x.shape[2:], mode='bilinear', align_corners=True))
            _p1 = torch.cat((_p1, self.gate_1(_p1, inward_ref_1) if self.config.use_SGG else inward_ref_1), 1)
        p1_out = self.conv_out1(_p1)

        if self.config.ms_supervision and self.training:
            outs.append(m4)
            outs.append(m3)
            outs.append(m2)
        outs.append(p1_out)
        return outs if not (self.config.out_ref and self.training) else ([outs_gdt_pred, outs_gdt_label], outs)
