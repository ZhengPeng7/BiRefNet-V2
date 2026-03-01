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
    lr_scheduler = build_lr_scheduler(
        optimizer,
        phases=config.lr_schedule,
        total_epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        steps_per_epoch=len(train_loader),
        is_resume=config.epoch_st > 1,
        resume_epochs=config.epoch_st - 1,
    )
    return model, optimizer, lr_scheduler


def _build_one_scheduler(optimizer, sched_type, phase_steps, kwargs):
    """Instantiate a single LR scheduler from its type name and parameters."""
    kwargs = dict(kwargs)
    # Allow 'eta_min' as an alias for end_factor in LinearLR
    if sched_type == 'LinearLR' and 'eta_min' in kwargs:
        base_lr = optimizer.param_groups[0].get('initial_lr', optimizer.param_groups[0]['lr'])
        kwargs['end_factor'] = kwargs.pop('eta_min') / base_lr
    cls = getattr(optim.lr_scheduler, sched_type)
    if sched_type == 'CosineAnnealingLR':
        return cls(optimizer, T_max=phase_steps, **kwargs)
    elif sched_type == 'CosineAnnealingWarmRestarts':
        # n_cycles: exact cycle count (preferred); T_0: int or float fraction (legacy)
        n_cycles = kwargs.pop('n_cycles', None)
        if n_cycles is not None:
            t0 = phase_steps // n_cycles
        else:
            t0 = kwargs.pop('T_0', phase_steps)
            if isinstance(t0, float) and 0 < t0 < 1:
                t0 = int(phase_steps * t0)
        return cls(optimizer, T_0=t0, **kwargs)
    elif sched_type == 'PolynomialLR' and 'eta_min' in kwargs:
        # Native PolynomialLR decays to 0; use LambdaLR to add eta_min floor
        eta_min = kwargs.pop('eta_min')
        power = kwargs.pop('power', 1.0)
        base_lr = optimizer.param_groups[0].get('initial_lr', optimizer.param_groups[0]['lr'])
        ratio = eta_min / base_lr
        def poly_lambda(step, total=phase_steps, p=power, r=ratio):
            t = min(step, total) / total
            return (1 - t) ** p * (1 - r) + r
        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=poly_lambda)
    elif sched_type in ('LinearLR', 'ConstantLR', 'PolynomialLR'):
        return cls(optimizer, total_iters=phase_steps, **kwargs)
    else:
        return cls(optimizer, **kwargs)



def build_lr_scheduler(optimizer, phases, total_epochs, warmup_epochs, steps_per_epoch, is_resume=False, resume_epochs=0):
    """Build a (possibly multi-phase) LR scheduler from a config phase list.

    Args:
        optimizer: the optimizer
        phases: list of phase dicts from config.lr_schedule
        total_epochs: total training epochs (e.g. 50)
        warmup_epochs: warmup epoch count (e.g. 5)
        steps_per_epoch: batches per epoch
        is_resume: whether resuming from checkpoint
        resume_epochs: number of epochs already completed
    """
    if is_resume:
        # Drop warmup phases on resume
        phases = [p for p in phases if p.get('epochs') != 'warmup']

    total_epochs_effective = total_epochs - resume_epochs
    total_steps = total_epochs_effective * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch

    # Pass 1: resolve fixed-duration phases ('warmup' and int)
    entries = []  # (phase_kwargs, step_count_or_marker)
    fixed_steps = 0
    for phase in phases:
        phase = dict(phase)
        sched_type = phase.pop('type')
        ep = phase.pop('epochs', None)

        if ep == 'warmup':
            steps = warmup_steps
            entries.append((sched_type, phase, steps))
            fixed_steps += steps
        elif isinstance(ep, int):
            steps = ep * steps_per_epoch
            entries.append((sched_type, phase, steps))
            fixed_steps += steps
        elif isinstance(ep, float) and 0 < ep < 1:
            entries.append((sched_type, phase, ('frac', ep)))
        elif ep is None:
            entries.append((sched_type, phase, 'rest'))
        else:
            raise ValueError(f"Invalid 'epochs' value in lr_schedule: {ep}")

    # Pass 2: resolve fractions and 'rest'
    remaining_for_dynamic = total_steps - fixed_steps
    final_entries = []
    dynamic_allocated = 0
    for sched_type, kwargs, steps_spec in entries:
        if isinstance(steps_spec, tuple) and steps_spec[0] == 'frac':
            steps = int(remaining_for_dynamic * steps_spec[1])
            final_entries.append((sched_type, kwargs, steps))
            dynamic_allocated += steps
        elif steps_spec == 'rest':
            final_entries.append((sched_type, kwargs, 'rest'))
        else:
            final_entries.append((sched_type, kwargs, steps_spec))
            dynamic_allocated  # already counted in fixed_steps

    # Assign remaining steps to 'rest' phases (should be exactly one, the last)
    rest_steps = total_steps - fixed_steps - dynamic_allocated
    final_entries = [
        (t, kw, rest_steps if s == 'rest' else s) for t, kw, s in final_entries
    ]

    # Ensure all step counts are positive
    final_entries = [(t, kw, max(1, s)) for t, kw, s in final_entries]

    # Build scheduler objects
    if len(final_entries) == 1:
        sched_type, kwargs, steps = final_entries[0]
        return _build_one_scheduler(optimizer, sched_type, steps, kwargs)

    schedulers = []
    milestones = []
    cumulative = 0
    for i, (sched_type, kwargs, steps) in enumerate(final_entries):
        schedulers.append(_build_one_scheduler(optimizer, sched_type, steps, kwargs))
        cumulative += steps
        if i < len(final_entries) - 1:
            milestones.append(cumulative)

    return optim.lr_scheduler.SequentialLR(optimizer, schedulers=schedulers, milestones=milestones)
