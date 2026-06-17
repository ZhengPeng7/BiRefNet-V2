import os


class ConfigModel:
    def __init__(self, base) -> None:
        self.ms_supervision = True

        # Outward Reference (OR) strategy selector.
        #   None       → OR disabled (IR-only; breaks Bi-Reference naming, for ablation)
        #   'gradient' → edge/gradient aux supervision + optional feature injection (current baseline)
        # Add a new strategy: implement BaseOR, register in models/outward_ref/__init__.py,
        # extend the list below, and add a per-strategy dict.
        self.out_ref = [None, 'gradient'][1] if self.ms_supervision else None

        if self.out_ref == 'gradient':
            self.or_gradient = {
                'supervision_type': 'gt_mpl',  # im_lap | im_sob | gt_mpl | gt_lap | gt_sob
                'boundary_aware': True,        # add boundary_conv branch + fusion
                'inject': True,                # features * (1 + sigmoid(attn)); False → pure aux head
                'hidden_channels': 16,
                'loss': {'bce': 1.0},
            }

        self.dec_ipt = True
        self.dec_ipt_split = self.dec_ipt
        self.dec_ipt_overlap = 0.2  # overlap width for image2patches, 0 means no overlap
        self.dec_ipt_compress = 64  # compress high-dim patch vectors via 1x1 conv, 0 or None to disable
        # Per-stage channels for InwardReferenceModule (5 stages: decoder 0-3 + final output).
        # int > 0 → direct channel count; float → ratio of pyramid_neck channel; 0 → disable that stage.
        self.inward_ref_channels = [96, 96, 96, 96, 96] if self.dec_ipt else None
        self.use_SGG = self.dec_ipt

        # High-frequency detail branch (L2b): a full-res conv stem on the input image adds a
        # gated logit residual to the final prediction, injecting thin-structure/edge detail
        # that the coarse frozen DINOv3 64x64 grid misses. gate init 0 → starts == baseline.
        # Default off → module not built / not called → byte-identical to baseline.
        self.hf_detail = {'enable': False, 'channels': 32}

        # Semantically Guided Gate type (for InwardReferenceModule)
        # Ablation (2026-04, exps-final_ablation/): Gate0 (.920), Gate2 (.921), GateAttn (.924 but O(N²)) removed.
        self.sgg_blk = [
            'SemanticallyGuidedGate1',              # 0: efficient dual-path with channel squeeze
            'SemanticallyGuidedGateAttnEfficient',  # 1: window cross-attention, fixed ws (O(N*W^2))
        ][1] if self.use_SGG else None
        if self.sgg_blk == 'SemanticallyGuidedGateAttnEfficient':
            self.sgg_window_size = 16           # fixed window size
        if self.sgg_blk and 'Attn' in self.sgg_blk:
            # Stage 4 (1024x1024): all Attn variants fallback to Gate1 (validated: gate1s4 > efficient at stage 4).
            self.sgg_blk_stage4 = 'SemanticallyGuidedGate1'

        # Ablation (2026-04, exps-final_ablation/): cxt_num=3 (.922), mul_scl_ipt='add' (.923) removed — no gain.

        # Decoder block type
        self.dec_blk = [
            'BasicDecBlk',                        # 0: conv only
            'ResBlk',                             # 1: pre-act residual
            'BasicDecBlkDualBranch',              # 2: dual-branch
            'BasicDecBlkDualBranch_MultiScale',   # 3: multi-scale boundary
            'BasicDecBlkDualBranch_Full',         # 4: full improvements
        ][2]

        # Ablation (2026-04, exps-final_ablation/): ResBlk_x4 (.922), ASPP_x3 (.919),
        #   DualBranch_x1 (.922), DualBranch_Full_x1 (.919) removed — all ≤ baseline .926.
        self.squeeze_block = [
            '',                                     # 0: no squeeze
            'BasicDecBlk_x1',                       # 1: v1-style conv + ASPP
            'BasicDecBlkDualBranch_MultiScale_x1',  # 2: DualBranch multi-scale boundary + transformer
        ][1]
        if 'DualBranch' in self.dec_blk or 'DualBranch' in self.squeeze_block:
            self.transformer_block = [
                'BoundaryAwareTransformerBlock',      # 0: boundary-aware attention
            ][0]
            # Ablation (2026-04, exps-final_ablation/): transformer_depth=2 (.922) removed — no gain over depth=1.
            self.transformer_depth = 1
        # Ablation (2026-04, exps-final_ablation/): BN (.893 collapsed), GN (.215 failed), ReLU (.922), SiLU (.923) removed.
        self.norm = ['LN'][0]
        self.act = ['GELU'][0]

        # Backbone settings
        self.bb = [
            'vgg16', 'vgg16bn', 'resnet50',

            'pvt_v2_b5', 'pvt_v2_b2',
            'pvt_v2_b1', 'pvt_v2_b0',

            'swin_v1_l', 'swin_v1_b',                       # 237.8M, 111.3M,
            'swin_v1_s', 'swin_v1_t',                       # 66.3M, 45.0M,

            'dino_v3_7b', 'dino_v3_h_plus', 'dino_v3_l',    # 369.8M+6717.0M, 68.6M+840.5M, 9.6M+303.1M,
            'dino_v3_b', 'dino_v3_s_plus', 'dino_v3_s',     # 41.5M+85.6M, 26.8M+28.7M, 26.8M+21.6M,
        ][13]
        self.freeze_bb = 'dino_v3' in self.bb
        # Light backbone unfreeze (L2c): keep the last N backbone blocks trainable at a low LR
        # (config.bb_lr_mult) to inject thin-structure discriminability the frozen 64x64 features
        # lack. 0 = fully frozen (byte-identical baseline); cells override to >0.
        self.unfreeze_bb_last_n = 0
        self.bb_lr_mult = 0.03      # LR mult for the unfrozen backbone blocks (consumed by model_optim)
        # Granularity within unfrozen blocks (v3): 'full' = all params (default, byte-identical);
        # 'norm_bias' = only 1-D params (LayerNorm weight/bias, biases, LayerScale γ) → BitFit-style
        # PEFT (~0.3M for all 24 blocks vs ~25M full last-2). Consumed by birefnet2 freeze loop.
        self.unfreeze_bb_mode = 'full'
        # Progressive unfreeze (v3): 1 = trainable from epoch 1 (default); K>1 = lr-gate the bb group
        # to 0 for epochs 1..K-1 (DDP-safe; requires_grad unchanged), train it from epoch K onward.
        # Consumed by trainer after lr_scheduler.step(). Meaningful only with unfreeze_bb_last_n > 0.
        self.unfreeze_bb_start_epoch = 1
        # Config-level guard: unfreeze is meaningless without a frozen backbone → force the knobs
        # inert when freeze_bb is False (so a non-frozen backbone trains wholly at the full LR).
        if not self.freeze_bb:
            self.unfreeze_bb_last_n, self.bb_lr_mult = 0, None
            self.unfreeze_bb_mode, self.unfreeze_bb_start_epoch = 'full', 1

        self.lateral_channels_in_collection = {
            'vgg16': [512, 512, 256, 128], 'vgg16bn': [512, 512, 256, 128], 'resnet50': [2048, 1024, 512, 256],

            'dino_v3_7b': [4096] * 4, 'dino_v3_h_plus': [1280] * 4, 'dino_v3_l': [1024] * 4,
            'dino_v3_b': [768] * 4, 'dino_v3_s_plus': [384] * 4, 'dino_v3_s': [384] * 4,

            'swin_v1_l': [1536, 768, 384, 192], 'swin_v1_b': [1024, 512, 256, 128],
            'swin_v1_s': [768, 384, 192, 96], 'swin_v1_t': [768, 384, 192, 96],

            'pvt_v2_b5': [512, 320, 128, 64], 'pvt_v2_b2': [512, 320, 128, 64],
            'pvt_v2_b1': [512, 320, 128, 64], 'pvt_v2_b0': [256, 160, 64, 32],
        }[self.bb]

        self.lat_blk = 'BasicLatBlk'
        self.dec_channels_inter = 64    # decoder block internal bottleneck channels
        self.auxiliary_classification = False       # Only for DIS5K, where class labels are saved in `dataset.py`.
        self.model = 'BiRefNet2'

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
        self.bb_weights = {
            name: os.path.join(self.weights_root_dir, next((d for p, d in prefix_to_dir.items() if p in name), ''), wf)
            for name, wf in model_name_to_weights_file.items()
        }
