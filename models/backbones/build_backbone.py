import torch
import torch.nn as nn
from collections import OrderedDict
from torchvision.models import vgg16, vgg16_bn, VGG16_Weights, VGG16_BN_Weights, resnet50, ResNet50_Weights
from models.backbones.pvt_v2 import pvt_v2_b0, pvt_v2_b1, pvt_v2_b2, pvt_v2_b5
from models.backbones.swin_v1 import swin_v1_t, swin_v1_s, swin_v1_b, swin_v1_l
from models.backbones.dino_v3 import dino_v3_s, dino_v3_s_plus, dino_v3_b, dino_v3_l, dino_v3_h_plus, dino_v3_7b
from configs.config import config


# Name → builder registry (config.bb selects by string; replaces eval()).
BACKBONE_BUILDERS = {
    'pvt_v2_b0': pvt_v2_b0, 'pvt_v2_b1': pvt_v2_b1, 'pvt_v2_b2': pvt_v2_b2, 'pvt_v2_b5': pvt_v2_b5,
    'swin_v1_t': swin_v1_t, 'swin_v1_s': swin_v1_s, 'swin_v1_b': swin_v1_b, 'swin_v1_l': swin_v1_l,
    'dino_v3_s': dino_v3_s, 'dino_v3_s_plus': dino_v3_s_plus, 'dino_v3_b': dino_v3_b,
    'dino_v3_l': dino_v3_l, 'dino_v3_h_plus': dino_v3_h_plus, 'dino_v3_7b': dino_v3_7b,
}


def build_backbone(bb_name, pretrained=True):
    if bb_name == 'vgg16':
        bb_net = list(vgg16(weights=VGG16_Weights.DEFAULT if pretrained else None).children())[0]
        bb = nn.Sequential(OrderedDict({'conv1': bb_net[:10], 'conv2': bb_net[10:17], 'conv3': bb_net[17:24], 'conv4': bb_net[24:31]}))
    elif bb_name == 'vgg16bn':
        bb_net = list(vgg16_bn(weights=VGG16_BN_Weights.DEFAULT if pretrained else None).children())[0]
        bb = nn.Sequential(OrderedDict({'conv1': bb_net[:14], 'conv2': bb_net[14:24], 'conv3': bb_net[24:34], 'conv4': bb_net[34:44]}))
    elif bb_name == 'resnet50':
        bb_net = list(resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None).children())
        bb = nn.Sequential(OrderedDict({'conv1': nn.Sequential(*bb_net[0:4], bb_net[4]), 'conv2': bb_net[5], 'conv3': bb_net[6], 'conv4': bb_net[7]}))
    else:
        bb = BACKBONE_BUILDERS[bb_name]()
        if pretrained:
            bb = load_weights(bb, bb_name)
    return bb

def load_weights(model, model_name):
    save_model = torch.load(config.bb_weights[model_name], map_location='cpu', weights_only=True)
    model_dict = model.state_dict()

    def _filter_matching(source):
        return {k: v if v.size() == model_dict[k].size() else model_dict[k] for k, v in source.items() if k in model_dict}

    state_dict = _filter_matching(save_model)
    if not state_dict:
        save_model_keys = list(save_model.keys())
        if len(save_model_keys) != 1:
            print('Weights are not successfully loaded. Check the state dict of weights file.')
            return None
        sub_item = save_model_keys[0]
        state_dict = _filter_matching(save_model[sub_item])
        if not state_dict:
            print('Weights are not successfully loaded. Check the state dict of weights file.')
            return None
        print(f'Found correct weights of {model_name} in the "{sub_item}" item of loaded state_dict.')

    model_dict.update(state_dict)
    model.load_state_dict(model_dict)
    return model
