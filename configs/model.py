import os


class ConfigModel:
    def __init__(self, base) -> None:
        self.ms_supervision = True
        self.out_ref = self.ms_supervision
        self.out_ref_type = ['im_lap', 'im_sob', 'gt_mpl', 'gt_lap', 'gt_sob'][2] if self.out_ref else None

        self.dec_ipt = True
        self.dec_ipt_split = self.dec_ipt
        self.dec_ipt_overlap = 0.2  # overlap width for image2patches, 0 means no overlap
        self.dec_ipt_compress = 64  # compress high-dim patch vectors via 1x1 conv, 0 or None to disable
        # Per-stage channels for InwardReferenceModule (5 stages: decoder 0-3 + final output).
        # int > 0 → direct channel count; float → ratio of pyramid_neck channel; 0 → disable that stage.
        self.inward_ref_channels = [96, 96, 96, 96, 96] if self.dec_ipt else None
        self.use_SGG = self.dec_ipt

        # Semantically Guided Gate type (for InwardReferenceModule)
        self.sgg_blk = [
            'SemanticallyGuidedGate0',              # 0: simple, semantic-only gating
            'SemanticallyGuidedGate1',              # 1: efficient dual-path with channel squeeze
            'SemanticallyGuidedGate2',              # 2: multi-scale + boundary-aware
            'SemanticallyGuidedGateAttn',           # 3: full cross-attention (O(N^2), stage 4 fallback)
            'SemanticallyGuidedGateAttnEfficient',  # 4: window cross-attention, fixed ws (O(N*W^2))
        ][4] if self.use_SGG else None
        if self.sgg_blk == 'SemanticallyGuidedGateAttnEfficient':
            self.sgg_window_size = 16           # fixed window size
        if self.sgg_blk and 'Attn' in self.sgg_blk:
            # Stage 4 gate: full attn [3] must fallback to Gate1; efficient [4] keeps its own gate.
            # Override to 'SemanticallyGuidedGate1' to force fallback for any Attn variant.
            self.sgg_blk_stage4 = 'SemanticallyGuidedGate1' if self.sgg_blk == 'SemanticallyGuidedGateAttn' else self.sgg_blk

        # GPU memory: [cxt_num, mul_scl_ipt]: [0, 0]-23.7GB, [0, 'cat']-41.6GB, [3, 'cat']-41.6GB
        self.cxt_num = [0, 3][0]    # multi-scale skip connections from encoder
        self.mul_scl_ipt = ['', 'add', 'cat'][0]

        # Decoder block type
        self.dec_blk = [
            'BasicDecBlk',                        # 0: conv only
            'ResBlk',                             # 1: pre-act residual
            'BasicDecBlkDualBranch',              # 2: dual-branch
            'BasicDecBlkDualBranch_MultiScale',   # 3: multi-scale boundary
            'BasicDecBlkDualBranch_Full',         # 4: full improvements
        ][2]

        self.squeeze_block = [
            '',                                     # 0: no squeeze
            'BasicDecBlk_x1',                       # 1: v1-style conv + ASPP
            'ResBlk_x4',                            # 2: residual blocks + ASPP
            'ASPP_x3',                              # 3: pure ASPP stack
            'BasicDecBlkDualBranch_x1',             # 4: DualBranch (boundary + transformer)
            'BasicDecBlkDualBranch_MultiScale_x1',  # 5: DualBranch multi-scale boundary + transformer
            'BasicDecBlkDualBranch_Full_x1',        # 6: DualBranch full (edge + multi-scale + cross-branch + transformer)
        ][1]
        if 'DualBranch' in self.dec_blk or 'DualBranch' in self.squeeze_block:
            self.transformer_block = [
                'BoundaryAwareTransformerBlock',      # 0: boundary-aware attention
            ][0]
            self.transformer_depth = [1, 2][0]
        self.norm = ['LN', 'BN', 'GN'][0]
        self.act = ['GELU', 'ReLU', 'SiLU'][0]

        # Backbone settings
        self.bb = [
            'vgg16', 'vgg16bn', 'resnet50',

            'pvt_v2_b5', 'pvt_v2_b2',
            'pvt_v2_b1', 'pvt_v2_b0',

            'swin_v1_l', 'swin_v1_b',                       # 237.8M, 111.3M,
            'swin_v1_s', 'swin_v1_t',                       # 66.3M, 45.0M,

            'dino_v3_7b', 'dino_v3_h_plus', 'dino_v3_l',    # 369.8M+6717.0M, 68.6M+840.5M, 54M+303M,
            'dino_v3_b', 'dino_v3_s_plus', 'dino_v3_s',     # 41.5M+85.6M, 26.8M+28.7M, 26.8M+21.6M,
        ][13]
        self.freeze_bb = 'dino_v3' in self.bb
        self.lateral_channels_in_collection = {
            'vgg16': [512, 512, 256, 128], 'vgg16bn': [512, 512, 256, 128], 'resnet50': [2048, 1024, 512, 256],

            'dino_v3_7b': [4096] * 4, 'dino_v3_h_plus': [1280] * 4, 'dino_v3_l': [1024] * 4,
            'dino_v3_b': [768] * 4, 'dino_v3_s_plus': [384] * 4, 'dino_v3_s': [384] * 4,

            'swin_v1_l': [1536, 768, 384, 192], 'swin_v1_b': [1024, 512, 256, 128],
            'swin_v1_s': [768, 384, 192, 96], 'swin_v1_t': [768, 384, 192, 96],

            'pvt_v2_b5': [512, 320, 128, 64], 'pvt_v2_b2': [512, 320, 128, 64],
            'pvt_v2_b1': [512, 320, 128, 64], 'pvt_v2_b0': [256, 160, 64, 32],
        }[self.bb]
        if self.mul_scl_ipt == 'cat':
            self.lateral_channels_in_collection = [channel * 2 for channel in self.lateral_channels_in_collection]
        self.cxt = self.lateral_channels_in_collection[1:][::-1][-self.cxt_num:] if self.cxt_num else []    # context features from encoder

        self.lat_blk = 'BasicLatBlk'
        self.dec_channels_inter = ['fixed', 'adap'][0]
        self.auxiliary_classification = False       # Only for DIS5K, where class labels are saved in `dataset.py`.
        self.model = 'BiRefNetv2'

        self.weights_root_dir = os.path.join(base.sys_home_dir, 'weights/cv')
        model_name_to_weights_file = {
            'dino_v3_7b': 'vit_7b_patch16_dinov3.lvd1689m.pth', 'dino_v3_h_plus': 'vit_huge_plus_patch16_dinov3.lvd1689m.pth',
            'dino_v3_l': 'vit_large_patch16_dinov3.lvd1689m.pth', 'dino_v3_b': 'vit_base_patch16_dinov3.lvd1689m.pth',
            'dino_v3_s_plus': 'vit_small_plus_patch16_dinov3.lvd1689m.pth', 'dino_v3_s': 'vit_small_patch16_dinov3.lvd1689m.pth',
            'swin_v1_l': 'swin_large_patch4_window12_384_22kto1k.pth', 'swin_v1_b': 'swin_base_patch4_window12_384_22kto1k.pth',
            'swin_v1_t': 'swin_tiny_patch4_window7_224_22kto1k_finetune.pth', 'swin_v1_s': 'swin_small_patch4_window7_224_22kto1k_finetune.pth',
            'pvt_v2_b5': 'pvt_v2_b5.pth', 'pvt_v2_b2': 'pvt_v2_b2.pth', 'pvt_v2_b1': 'pvt_v2_b1.pth', 'pvt_v2_b0': 'pvt_v2_b0.pth',
        }
        prefix_to_dir = {'dino_v3': 'DINOv3-timm', 'swin_v1': 'swin', 'pvt_v2': 'pvt'}
        self.weights = {
            name: os.path.join(self.weights_root_dir, next((d for p, d in prefix_to_dir.items() if p in name), ''), wf)
            for name, wf in model_name_to_weights_file.items()
        }
