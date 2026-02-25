import os
import math

import torch
import torch.optim as optim
from torch.optim.optimizer import Optimizer

from utils import check_state_dict
from models.birefnetv2 import BiRefNetv2
from configs.config import config


class MuonAdamW(Optimizer):
    """Muon (Newton-Schulz orthogonalized momentum) for matrix params (ndim >= 2),
    AdamW for scalar params (ndim < 2). Uses match_rms_adamw LR scaling so both
    parts share a single LR and work with one scheduler.

    Reference: https://kellerjordan.github.io/posts/muon/
    """

    _NS_COEFFS = (3.4445, -4.7750, 2.0315)

    def __init__(self, params, lr=3e-4, weight_decay=0.01,
                 momentum=0.95, nesterov=True, ns_steps=5,
                 betas=(0.95, 0.999), eps=1e-8):
        defaults = dict(lr=lr, weight_decay=weight_decay,
                        momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                        betas=betas, eps=eps)
        super().__init__(params, defaults)

    @staticmethod
    def _newton_schulz(G, steps, eps=1e-7):
        a, b, c = MuonAdamW._NS_COEFFS
        X = G.bfloat16()
        transposed = X.shape[0] > X.shape[1]
        if transposed:
            X = X.T
        X /= X.norm().clamp_(min=eps)
        for _ in range(steps):
            A = X @ X.T
            B = torch.addmm(A, A, A, beta=b, alpha=c)
            X = torch.addmm(X, B, X, beta=a)
        return X.T if transposed else X

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            wd = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]

                if p.ndim >= 2:
                    # Muon update
                    if 'momentum_buffer' not in state:
                        state['momentum_buffer'] = torch.zeros_like(grad)
                    buf = state['momentum_buffer']
                    buf.lerp_(grad, 1 - group['momentum'])
                    update = grad.lerp(buf, group['momentum']) if group['nesterov'] else buf

                    # Reshape to 2D → NS orthogonalization → reshape back
                    shape = update.shape
                    update = self._newton_schulz(
                        update.reshape(shape[0], -1), group['ns_steps']
                    ).reshape(shape).to(p.dtype)

                    # match_rms_adamw: adjusted_lr = lr * 0.2 * sqrt(max(A, B))
                    A, B = shape[0], grad[0].numel()
                    adjusted_lr = lr * 0.2 * math.sqrt(max(A, B))

                    p.mul_(1 - lr * wd)
                    p.add_(update, alpha=-adjusted_lr)
                else:
                    # AdamW update
                    if 'step' not in state:
                        state['step'] = 0
                        state['exp_avg'] = torch.zeros_like(p)
                        state['exp_avg_sq'] = torch.zeros_like(p)
                    state['step'] += 1

                    beta1, beta2 = group['betas']
                    exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']

                    exp_avg.lerp_(grad, 1 - beta1)
                    exp_avg_sq.lerp_(grad * grad, 1 - beta2)

                    bc1 = 1 - beta1 ** state['step']
                    bc2 = 1 - beta2 ** state['step']

                    p.mul_(1 - lr * wd)
                    p.addcdiv_(exp_avg,
                               (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(group['eps']),
                               value=-lr / bc1)

        return loss


def init_models_optimizers(train_loader, args, device):
    if config.model == 'BiRefNetv2':
        model = BiRefNetv2(bb_pretrained=not os.path.isfile(str(args.resume)))
    else:
        print(f'Undefined model: {config.model}.')
        return None
    if args.resume:
        if os.path.isfile(args.resume):
            args.logger.info(f"=> loading checkpoint '{args.resume}'")
            state_dict = torch.load(args.resume, map_location='cpu', weights_only=True)
            state_dict = check_state_dict(state_dict)
            model.load_state_dict(state_dict)
            config.epoch_st = int(args.resume.removesuffix('.pth').split('epoch_')[-1]) + 1
        else:
            args.logger.info(f"=> no checkpoint found at '{args.resume}'")
    model = model.to(device)
    if config.compile:
        model = torch.compile(model, mode='default')
    if config.precisionHigh:
        # torch==2.9.x has a warning of legacy deprecation on this, but fixed in 2.10.0.
        torch.set_float32_matmul_precision('high')

    if config.optimizer == 'AdamW':
        optimizer = optim.AdamW(params=[p for p in model.parameters() if p.requires_grad], lr=config.lr, weight_decay=0.05)
    elif config.optimizer == 'Lion':
        from lion_pytorch import Lion
        optimizer = Lion(params=[p for p in model.parameters() if p.requires_grad], lr=config.lr, weight_decay=0.01, use_triton=True)
    elif config.optimizer == 'Muon':
        optimizer = MuonAdamW(params=[p for p in model.parameters() if p.requires_grad], lr=config.lr, weight_decay=0.01)
    resume_steps = (config.epoch_st - 1) * len(train_loader)
    total_training_steps = args.epochs * len(train_loader) - resume_steps
    warmup_steps = args.warmup_epochs * len(train_loader)
    if config.epoch_st > 1:
        lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_training_steps, eta_min=1e-6)
    else:
        lr_scheduler = optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_steps),
                optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_training_steps - warmup_steps, eta_min=1e-6),
            ],
            milestones=[warmup_steps],
        )
    return model, optimizer, lr_scheduler
