import torch
import torch.nn as nn
import torch.nn.functional as F
import kornia
from huggingface_hub import PyTorchModelHubMixin

from configs.config import config
from dataset import class_labels_TR_sorted
from models.backbones.build_backbone import build_backbone
from models.modules.decoder_blocks import BasicDecBlk, ResBlk
from models.modules.aspp import ASPP
from .decoder import Decoder
from utils import get_model_complexity, get_model_speed, generate_gt_gdt


class BiRefNetv2(
    nn.Module,
    PyTorchModelHubMixin,
    library_name="birefnetv2",
    repo_url="https://github.com/ZhengPeng7/BiRefNetv2",
    tags=['Image Segmentation', 'Background Removal', 'Mask Generation', 'Dichotomous Image Segmentation', 'Camouflaged Object Detection', 'Salient Object Detection']
):
    def __init__(self, bb_pretrained=True):
        super(BiRefNetv2, self).__init__()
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
            squeeze_cls = eval(squeeze_cls_name)
            squeeze_num = eval(self.config.squeeze_block.split('_x')[1])
            # Pass aspp=True for decoder blocks that support it
            kwargs = {'aspp': True} if squeeze_cls_name in ('BasicDecBlk', 'ResBlk') else {}
            self.squeeze_module = nn.Sequential(*[
                squeeze_cls(channels[0]+sum(self.config.cxt), channels[0], **kwargs)
                for _ in range(squeeze_num)
            ])

        self.decoder = Decoder(channels)

        if self.config.freeze_bb:
            # Freeze the backbone...
            for key, value in self.named_parameters():
                if 'bb.' in key and 'refiner.' not in key:
                    value.requires_grad = False

    def forward_enc(self, x):
        if self.config.bb in ['vgg16', 'vgg16bn', 'resnet50']:
            x1 = self.bb.conv1(x); x2 = self.bb.conv2(x1); x3 = self.bb.conv3(x2); x4 = self.bb.conv4(x3)
        else:
            x1, x2, x3, x4 = self.bb(x)
        if self.config.mul_scl_ipt:
            B, C, H, W = x.shape
            x_pyramid = F.interpolate(x, size=(H//2, W//2), mode='bilinear', align_corners=True)
            if self.config.mul_scl_ipt == 'cat':
                if self.config.bb in ['vgg16', 'vgg16bn', 'resnet50']:
                    x1_ = self.bb.conv1(x_pyramid); x2_ = self.bb.conv2(x1_); x3_ = self.bb.conv3(x2_); x4_ = self.bb.conv4(x3_)
                else:
                    x1_, x2_, x3_, x4_ = self.bb(x_pyramid)
                x1 = torch.cat([x1, F.interpolate(x1_, size=x1.shape[2:], mode='bilinear', align_corners=True)], dim=1)
                x2 = torch.cat([x2, F.interpolate(x2_, size=x2.shape[2:], mode='bilinear', align_corners=True)], dim=1)
                x3 = torch.cat([x3, F.interpolate(x3_, size=x3.shape[2:], mode='bilinear', align_corners=True)], dim=1)
                x4 = torch.cat([x4, F.interpolate(x4_, size=x4.shape[2:], mode='bilinear', align_corners=True)], dim=1)
            elif self.config.mul_scl_ipt == 'add':
                x1_, x2_, x3_, x4_ = self.bb(x_pyramid)
                x1 = x1 + F.interpolate(x1_, size=x1.shape[2:], mode='bilinear', align_corners=True)
                x2 = x2 + F.interpolate(x2_, size=x2.shape[2:], mode='bilinear', align_corners=True)
                x3 = x3 + F.interpolate(x3_, size=x3.shape[2:], mode='bilinear', align_corners=True)
                x4 = x4 + F.interpolate(x4_, size=x4.shape[2:], mode='bilinear', align_corners=True)
        class_preds = self.cls_head(self.avgpool(x4).view(x4.shape[0], -1)) if self.training and self.config.auxiliary_classification else None
        if self.config.cxt:
            x4 = torch.cat(
                (
                    *[
                        F.interpolate(x1, size=x4.shape[2:], mode='bilinear', align_corners=True),
                        F.interpolate(x2, size=x4.shape[2:], mode='bilinear', align_corners=True),
                        F.interpolate(x3, size=x4.shape[2:], mode='bilinear', align_corners=True),
                    ][-len(self.config.cxt):],
                    x4
                ),
                dim=1
            )
        return (x1, x2, x3, x4), class_preds

    def forward(self, x, gts=None, out_ref_type=None):
        if out_ref_type is None:
            out_ref_type = self.config.out_ref_type

        ########## Encoder ##########
        (x1, x2, x3, x4), class_preds = self.forward_enc(x)

        if self.config.squeeze_block:
            x4 = self.squeeze_module(x4)

        ########## Decoder ##########
        features = [x, x1, x2, x3, x4]
        if self.training and self.decoder.config.out_ref:
            out_ref = self._get_out_ref_by_type(x, gts, out_ref_type)
            features.append(out_ref)
        scaled_preds = self.decoder(features)
        return [scaled_preds, [class_preds]] if self.training else scaled_preds

    def _get_out_ref_by_type(self, x, gts, out_ref_type):
        if out_ref_type == 'im_lap':
            lap = kornia.filters.laplacian(kornia.color.rgb_to_grayscale(x), kernel_size=5)
            lap = torch.abs(lap)
            out_ref = torch.tanh(lap)
        elif out_ref_type == 'im_sob':
            lap = kornia.filters.sobel(kornia.color.rgb_to_grayscale(x))
            lap = torch.abs(lap)
            out_ref = torch.tanh(lap)
        elif out_ref_type == 'gt_mpl':
            if gts is not None:
                out_ref = generate_gt_gdt(gts, kernel_size=5)
            else:
                print('out_ref_type is set to gt_gdt, but gts is None. Exit now!')
                exit()
        elif out_ref_type == 'gt_lap':
            if gts is not None:
                lap = kornia.filters.laplacian(gts, kernel_size=5)
                lap = torch.abs(lap)
                out_ref = torch.tanh(lap)
            else:
                print('out_ref_type is set to gt_gdt, but gts is None. Exit now!')
                exit()
        elif out_ref_type == 'gt_sob':
            if gts is not None:
                lap = kornia.filters.sobel(kornia.color.rgb_to_grayscale(x))
                lap = torch.abs(lap)
                out_ref = torch.tanh(lap)
            else:
                print('out_ref_type is set to gt_gdt, but gts is None. Exit now!')
                exit()
        else:
            print('out_ref_type:', type(out_ref_type), out_ref_type)
            print('Unknown out_ref_type: {:s}. Exit now!'.format(out_ref_type))
            exit()
        return out_ref

    def complexity(self, input_size=None, verbose=True):
        """Analyze model complexity (parameters and FLOPs).

        Args:
            input_size: Input tensor size (B, C, H, W), default uses config.size
            verbose: Whether to print detailed information

        Returns:
            dict: Complexity statistics
        """
        if input_size is None:
            input_size = (1, 3, self.config.size[0], self.config.size[1])
        return get_model_complexity(self, input_size, verbose)

    def speed(self, input_size=None, warmup_runs=10, test_runs=100, verbose=True):
        """Analyze model complexity (parameters and FLOPs).

        Args:
            input_size: Input tensor size (B, C, H, W), default uses config.size
            verbose: Whether to print detailed information

        Returns:
            dict: Complexity statistics
        """
        if input_size is None:
            input_size = (1, 3, self.config.size[0], self.config.size[1])
        return get_model_speed(self, input_size, warmup_runs, test_runs, verbose)

