import os
import torch
import torch.optim as optim

from utils import check_state_dict
from models.birefnet2 import BiRefNet2
from configs.config import config


def init_models_optimizers(train_loader, args, device):
    if config.model == 'BiRefNet2':
        model = BiRefNet2(bb_pretrained=not os.path.isfile(str(args.finetune)))
    else:
        print(f'Undefined model: {config.model}.')
        return None
    if args.finetune:
        if os.path.isfile(args.finetune):
            args.logger.info(f"=> loading finetune weights: '{args.finetune}'")
            state_dict = torch.load(args.finetune, map_location='cpu', weights_only=True)
            state_dict = check_state_dict(state_dict)
            model.load_state_dict(state_dict)
        else:
            args.logger.info(f"=> finetune weights not found: '{args.finetune}'")
    model = model.to(device)
    if config.compile:
        model = torch.compile(model, mode='default')
    if config.precisionHigh:
        # torch==2.9.x has a warning of legacy deprecation on this, but fixed in 2.10.0.
        torch.set_float32_matmul_precision('high')

    # Param groups: ONLY when the backbone has unfrozen blocks (config.unfreeze_bb_last_n > 0 — the
    # config forces it to 0 unless the backbone is frozen) do we split a low-LR group for the
    # unfrozen blocks (config.bb_lr_mult), so fine-tuning pretrained DINOv3 doesn't wreck it.
    # Otherwise a single group == previous behavior (byte-identical). is_bb strips torch.compile's
    # _orig_mod. prefix and keys on the backbone attribute name (robust, not a backbone-internal string).
    if config.unfreeze_bb_last_n > 0:
        is_bb = lambda n: n.replace('_orig_mod.', '').startswith('bb.')
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        bb_params = [p for n, p in trainable if is_bb(n)]
        other_params = [p for n, p in trainable if not is_bb(n)]
        param_groups = [{'params': other_params, 'lr': config.lr},
                        {'params': bb_params, 'lr': config.lr * config.bb_lr_mult}]
    else:
        param_groups = [p for p in model.parameters() if p.requires_grad]

    if config.optimizer == 'AdamW':
        optimizer = optim.AdamW(param_groups, lr=config.lr, weight_decay=0.05)
    elif config.optimizer == 'Lion':
        from lion_pytorch import Lion
        optimizer = Lion(param_groups, lr=config.lr, weight_decay=0.01, use_triton=True)
    # Ablation (2026-04): Muon optimizer (.914-.918) removed — far below Lion baseline .926.
    lr_scheduler = build_lr_scheduler(
        optimizer,
        phases=config.lr_schedule,
        total_epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        steps_per_epoch=len(train_loader),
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



def build_lr_scheduler(optimizer, phases, total_epochs, warmup_epochs, steps_per_epoch):
    """Build a (possibly multi-phase) LR scheduler from a config phase list.

    Args:
        optimizer: the optimizer
        phases: list of phase dicts from config.lr_schedule
        total_epochs: total training epochs (e.g. 50)
        warmup_epochs: warmup epoch count (e.g. 5)
        steps_per_epoch: batches per epoch
    """
    total_steps = total_epochs * steps_per_epoch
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
            # fixed-duration phases: their steps are already counted in fixed_steps (Pass 1)
            final_entries.append((sched_type, kwargs, steps_spec))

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
