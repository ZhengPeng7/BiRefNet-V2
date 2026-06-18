import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin

from configs.config import config
from dataset import class_labels_TR_sorted
from models.backbones.build_backbone import build_backbone
from models.modules.decoder_blocks import DEC_BLK_REGISTRY
from .decoder import Decoder
from utils import get_model_complexity, get_model_speed


class BiRefNet2(
    nn.Module,
    PyTorchModelHubMixin,
    library_name="birefnet2",
    repo_url="https://github.com/ZhengPeng7/BiRefNet2",
    tags=['Image Segmentation', 'Background Removal', 'Mask Generation', 'Dichotomous Image Segmentation', 'Camouflaged Object Detection', 'Salient Object Detection']
):
    def __init__(self, bb_pretrained=True):
        super().__init__()
        self.config = config
        self.epoch = 1
        self.bb = build_backbone(self.config.bb, pretrained=bb_pretrained)

        channels = self.config.lateral_channels_in_collection

        if self.config.auxiliary_classification:
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.cls_head = nn.Sequential(
                nn.Linear(channels[0], len(class_labels_TR_sorted))
            )

        if self.config.squeeze_block:
            squeeze_cls_name = self.config.squeeze_block.split('_x')[0]
            squeeze_cls = DEC_BLK_REGISTRY[squeeze_cls_name]
            squeeze_num = int(self.config.squeeze_block.split('_x')[1])
            kwargs = {'aspp': True} if squeeze_cls_name in ('BasicDecBlk', 'ResBlk') else {}
            self.squeeze_module = nn.Sequential(*[
                squeeze_cls(channels[0], channels[0], **kwargs)
                for _ in range(squeeze_num)
            ])

        self.decoder = Decoder(channels)

        if self.config.freeze_bb:
            # L2c: optionally keep the last N DINOv3 transformer blocks trainable. n=0 → all
            # bb frozen (byte-identical baseline). Unfrozen blocks get a low LR in model_optim.
            n_unfreeze = self.config.unfreeze_bb_last_n
            unfrozen_blocks = set()
            if n_unfreeze > 0:
                blk_idxs = sorted({int(m.group(1)) for key, _ in self.named_parameters()
                                   for m in [re.search(r'bb\.model\.blocks\.(\d+)\.', key)] if m})
                unfrozen_blocks = set(blk_idxs[-n_unfreeze:])   # last N blocks → kept trainable
            bitfit = self.config.unfreeze_bb_mode == 'norm_bias'   # BitFit: only 1-D norm/bias/scale
            for key, value in self.named_parameters():
                if key.startswith('bb.') and 'refiner.' not in key:
                    m = re.search(r'bb\.model\.blocks\.(\d+)\.', key)
                    if m and int(m.group(1)) in unfrozen_blocks and (not bitfit or value.ndim == 1):
                        continue  # unfrozen block: full params, or (BitFit) only 1-D params
                    value.requires_grad = False

    def forward_enc(self, x):
        if self.config.bb in ['vgg16', 'vgg16bn', 'resnet50']:
            x1 = self.bb.conv1(x); x2 = self.bb.conv2(x1); x3 = self.bb.conv3(x2); x4 = self.bb.conv4(x3)
        else:
            x1, x2, x3, x4 = self.bb(x)
        class_preds = self.cls_head(self.avgpool(x4).view(x4.shape[0], -1)) if self.training and self.config.auxiliary_classification else None
        return (x1, x2, x3, x4), class_preds

    @staticmethod
    def _resize_to(t, size_wh):
        # config sizes are (W, H); tensor / F.interpolate use (H, W).
        target_hw = (size_wh[1], size_wh[0])
        if tuple(t.shape[-2:]) == target_hw:
            return t
        return F.interpolate(t, size=target_hw, mode='bilinear', align_corners=True)

    def forward(self, x, gts=None):
        cfg = self.config
        # Decouple resolutions. When ir_size / or_size all equal size, every _resize_to
        # short-circuits to identity → byte-equivalent to baseline.
        x_bb = self._resize_to(x, cfg.size)
        x_ir = self._resize_to(x, cfg.ir_size)

        (x1, x2, x3, x4), class_preds = self.forward_enc(x_bb)

        if cfg.squeeze_block:
            x4 = self.squeeze_module(x4)

        features = [x_ir, x1, x2, x3, x4]

        or_ctx = None
        if self.training and self.decoder.or_module is not None:
            x_or = self._resize_to(x, cfg.or_size)
            gts_or = self._resize_to(gts, cfg.or_size)
            or_ctx = self.decoder.or_module.prepare(x_or, gts_or, training=True)

        decoder_out = self.decoder(features, or_ctx=or_ctx)

        if self.training:
            if self.decoder.or_module is not None:
                scaled_preds, or_auxes = decoder_out
            else:
                scaled_preds, or_auxes = decoder_out, None
            if self.config.scf:
                scf_feat = x4 if self.config.scf_feat == 'x4' else x2   # x4=block23 (inside unfreeze region) for nodetach
                bb_feat = scf_feat.detach() if self.config.scf_detach else scf_feat
            else:
                bb_feat = None
            return [scaled_preds, [class_preds], bb_feat, or_auxes]
        return decoder_out

    def complexity(self, input_size=None, verbose=True):
        if input_size is None:
            input_size = (1, 3, self.config.max_size[0], self.config.max_size[1])
        return get_model_complexity(self, input_size, verbose)

    def speed(self, input_size=None, warmup_runs=10, test_runs=100, verbose=True):
        if input_size is None:
            input_size = (1, 3, self.config.max_size[0], self.config.max_size[1])
        return get_model_speed(self, input_size, warmup_runs, test_runs, verbose)

