import os


class ConfigModel:
    def __init__(self, base) -> None:
        # MODEL settings
        self.ms_supervision = True
        self.out_ref = self.ms_supervision and True
        self.out_ref_type = ['im_lap', 'im_sob', 'gt_mpl', 'gt_lap', 'gt_sob'][2] if self.out_ref else None

        self.dec_ipt = True
        self.dec_ipt_split = True and self.dec_ipt
        self.dec_ipt_overlap = 0.2  # overlap width for image2patches, 0 means no overlap
        self.use_SGG = self.dec_ipt and True

        # Semantically Guided Gate type (for InwardReferenceModule)
        self.sgg_blk = [
            'SemanticallyGuidedGate0',   # 0: simple, semantic-only gating
            'SemanticallyGuidedGate1',   # 1: efficient dual-path with channel squeeze
            'SemanticallyGuidedGate2',   # 2: multi-scale + boundary-aware
        ][1] if self.use_SGG else None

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

        # Transformer block for context branch (used by DualBranch decoder blocks)
        self.transformer_block = [
            'BoundaryAwareTransformerBlock',      # 0: boundary-aware attention
        ][0]

        # Transformer depth (number of stacked transformer blocks)
        self.transformer_depth = 1

        self.squeeze_block = ['', 'BasicDecBlk_x1', 'ResBlk_x4', 'ASPP_x3'][1]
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

        # Depth Prior (PDFNet-style)
        # 主开关: 启用后将深度图作为额外输入
        self.use_depth_prior = True  # 默认关闭

        self.depth_prior_config = {
            # 深度图路径设置 (相对于 data_root_dir 的父目录)
            # 例如: data_root_dir = '/workspace/datasets/others/dis/DIS5K'
            #       depth_root = '/workspace/datasets/others/dis/DIS5K-depth_da3'
            'depth_root_suffix': '-depth_da3',  # 深度图根目录后缀，拼接在 task 后面

            # 融合方式
            'fusion_method': ['early', 'feature_level', 'attention'][1],
            # early: RGB + Depth 在输入层 concat (4通道输入)
            # feature_level: RGB 和 Depth 分别编码后特征级融合 (默认)
            # attention: 使用注意力机制融合

            # 深度编码器设置
            'depth_encoder': ['shared', 'separate_light', 'separate_full'][0],
            # shared: 与RGB共享backbone (PDFNet方式)
            # separate_light: 独立的轻量编码器
            # separate_full: 独立的完整backbone

            # 特征融合设置
            'fusion_levels': [0, 1, 2, 3],  # 在哪些层级进行融合 (0=x4最深, 3=x1最浅)
            'fusion_op': ['add', 'concat', 'gate'][1],  # 融合操作
        }

        # MODEL settings - inactive
        self.lat_blk = ['BasicLatBlk'][0]
        self.dec_channels_inter = ['fixed', 'adap'][0]
        self.auxiliary_classification = False       # Only for DIS5K, where class labels are saved in `dataset.py`.
        self.model = [
            'BiRefNetv2',
        ][0]

        # PATH settings - inactive
        self.weights_root_dir = os.path.join(base.sys_home_dir, 'weights/cv')
        model_name_to_weights_file = {
            'dino_v3_7b': 'vit_7b_patch16_dinov3.lvd1689m.pth', 'dino_v3_h_plus': 'vit_huge_plus_patch16_dinov3.lvd1689m.pth',
            'dino_v3_l': 'vit_large_patch16_dinov3.lvd1689m.pth', 'dino_v3_b': 'vit_base_patch16_dinov3.lvd1689m.pth',
            'dino_v3_s_plus': 'vit_small_plus_patch16_dinov3.lvd1689m.pth', 'dino_v3_s': 'vit_small_patch16_dinov3.lvd1689m.pth',
            'swin_v1_l': 'swin_large_patch4_window12_384_22kto1k.pth', 'swin_v1_b': 'swin_base_patch4_window12_384_22kto1k.pth',
            'swin_v1_t': 'swin_tiny_patch4_window7_224_22kto1k_finetune.pth', 'swin_v1_s': 'swin_small_patch4_window7_224_22kto1k_finetune.pth',
            'pvt_v2_b5': 'pvt_v2_b5.pth', 'pvt_v2_b2': 'pvt_v2_b2.pth', 'pvt_v2_b1': 'pvt_v2_b1.pth', 'pvt_v2_b0': 'pvt_v2_b0.pth',
        }
        self.weights = {}
        for model_name, weights_file in model_name_to_weights_file.items():
            if 'dino_v3' in model_name:
                model_name_dir = 'DINOv3-timm'
            elif 'swin_v1' in model_name:
                model_name_dir = 'swin'
            elif 'pvt_v2' in model_name:
                model_name_dir = 'pvt'
            else:
                model_name_dir = ''
            self.weights[model_name] = os.path.join(self.weights_root_dir, model_name_dir, weights_file)
