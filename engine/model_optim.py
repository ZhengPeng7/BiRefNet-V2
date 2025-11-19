import os
import torch
import torch.optim as optim

from utils import check_state_dict, pytorch_version_tuple
from models.birefnetv2 import BiRefNetv2
from configs.config import config


def init_models_optimizers(train_loader, args, device):
    # Init models
    if config.model == 'BiRefNetv2':
        model = BiRefNetv2(bb_pretrained=True and not os.path.isfile(str(args.resume)))
    else:
        print('Undefined model: {}.'.format(config.model))
        return None
    if args.resume:
        if os.path.isfile(args.resume):
            args.logger.info("=> loading checkpoint '{}'".format(args.resume))
            state_dict = torch.load(args.resume, map_location='cpu', weights_only=True)
            state_dict = check_state_dict(state_dict)
            model.load_state_dict(state_dict)
            config.epoch_st = int(args.resume.rstrip('.pth').split('epoch_')[-1]) + 1
        else:
            args.logger.info("=> no checkpoint found at '{}'".format(args.resume))
    model = model.to(device)
    if config.compile:
        model = torch.compile(model, mode=['default', 'reduce-overhead', 'max-autotune'][0])
    if config.precisionHigh:
        if pytorch_version_tuple < (2, 9, 0):
            torch.set_float32_matmul_precision('high')
        else:
            torch.backends.cuda.matmul.fp32_precision = "tf32"

    # Setting optimizer
    if config.optimizer == 'AdamW':
        optimizer = optim.AdamW(params=[p for p in model.parameters() if p.requires_grad], lr=config.lr, weight_decay=0.05)
    elif config.optimizer == 'Lion':
        from lion_pytorch import Lion
        optimizer = Lion(params=[p for p in model.parameters() if p.requires_grad], lr=config.lr, weight_decay=0.01, use_triton=True)
    elif config.optimizer == 'Muon':
        # Very bad now.
        # Use torch>=2.9.0 to have Muon in optim or `pip install muon` for muon.MuonWithAuxAdam.
        optimizer = optim.Muon(param_groups=[
            dict(params=[p for name, p in model.named_parameters() if p.ndim >= 2 and 'embed' not in name],
                 use_muon=True, lr=0.02, weight_decay=0.01),
            dict(params=[p for name, p in model.named_parameters() if p.ndim < 2 or 'embed' in name],
                 use_muon=False, lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01),
        ])
    resume_steps = (config.epoch_st - 1) * len(train_loader)
    total_training_steps = args.epochs * len(train_loader) - resume_steps
    warmup_steps = args.warmup_epochs * len(train_loader)
    if config.epoch_st > 1:
        # resume training, skip the warmup steps.
        lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_training_steps, eta_min=1e-6)
    else:
        lr_scheduler = optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_steps),
                optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_training_steps - warmup_steps, eta_min=1e-6),
            ],
            milestones=[warmup_steps],
            last_epoch=-1,
        )
    return model, optimizer, lr_scheduler
