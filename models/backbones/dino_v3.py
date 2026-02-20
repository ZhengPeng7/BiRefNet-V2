import timm


vit_model_to_out_indices = {
    'vit_small_patch16_dinov3.lvd1689m': (3, 5, 7, 11),
    'vit_small_plus_patch16_dinov3.lvd1689m': (3, 5, 7, 11),
    'vit_base_patch16_dinov3.lvd1689m': (3, 5, 7, 11),
    'vit_large_patch16_dinov3.lvd1689m': (5, 11, 17, 23),
    'vit_huge_plus_patch16_dinov3.lvd1689m': (7, 15, 23, 31),
    'vit_7b_patch16_dinov3.lvd1689m': (9, 19, 29, 39),
}


def _create_dino_v3(model_name):
    return timm.create_model(
        model_name=model_name,
        features_only=True,
        dynamic_img_size=True,
        out_indices=vit_model_to_out_indices[model_name],
    )


def dino_v3_s():
    return _create_dino_v3('vit_small_patch16_dinov3.lvd1689m')

def dino_v3_s_plus():
    return _create_dino_v3('vit_small_plus_patch16_dinov3.lvd1689m')

def dino_v3_b():
    return _create_dino_v3('vit_base_patch16_dinov3.lvd1689m')

def dino_v3_l():
    return _create_dino_v3('vit_large_patch16_dinov3.lvd1689m')

def dino_v3_h_plus():
    return _create_dino_v3('vit_huge_plus_patch16_dinov3.lvd1689m')

def dino_v3_7b():
    return _create_dino_v3('vit_7b_patch16_dinov3.lvd1689m')
