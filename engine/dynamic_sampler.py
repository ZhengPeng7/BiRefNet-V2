"""Per-step resolution sampling for dynamic-resolution training (config.dynamic_size is not None).

Every optimizer step trains on one (W, H) that is identical on all ranks, so the ranks' step times stay aligned
(a rank on 512^2 would otherwise idle at the all-reduce while another finishes 4864^2) and every rank feeds the
regional compile the same shape sequence. The size is a pure function of (rand_seed, epoch, step): reproducible
and free of cross-rank communication. accelerate's BatchSamplerShard hands rank p the batches
k * num_processes + p of this sampler, and all batches of step k are given the same size here (sharding checked
against accelerate 1.14.0 and 1.15.0).

Size distribution (keys of config.dynamic_size):
- with probability ladder_prob one rung of ladder_wh, equal weight per rung: the anchors the released model is
  expected to serve;
- otherwise a random size: long side uniform over multiples of 32 in rand_long_side; ln(long / short) half-normal
  around square (rand_aspect['sigma']), truncated at rand_aspect['max'] by inverse-CDF sampling; landscape or
  portrait with equal probability; short side rounded to a multiple of 32 and floored at rand_short_side_min.
The dataset receives (index, (W, H)) items and resizes image and label to that size (dataset.py __getitem__);
the model then trains on the batch as delivered (birefnet_v2.py dynamic_training).

num_workers is per rank (each torchrun process owns a DataLoader), so N GPUs run N * num_workers worker
processes; the other loader options match the fixed-size loader in engine/data.py.
"""
import math
from statistics import NormalDist

import numpy as np
import torch

from configs.config import config


def sample_size_wh(spec: dict, seed: int, epoch: int, step: int) -> tuple[int, int]:
    """(W, H) of one optimizer step: a ladder rung with probability ladder_prob, else the random segment."""
    rng = np.random.default_rng((seed, epoch, step))
    if rng.random() < spec['ladder_prob']:
        w, h = spec['ladder_wh'][rng.integers(len(spec['ladder_wh']))]
        return int(w), int(h)
    lo, hi = spec['rand_long_side']
    long_side = 32 * int(rng.integers(lo // 32, hi // 32 + 1))
    aspect = NormalDist(0.0, spec['rand_aspect']['sigma'])
    # Half-normal in ln(long / short) truncated at max: inverse CDF over [0.5, cdf(ln max)).
    log_ratio = aspect.inv_cdf(0.5 + rng.random() * (aspect.cdf(math.log(spec['rand_aspect']['max'])) - 0.5))
    short_side = max(32 * int(long_side / math.exp(log_ratio) / 32 + 0.5), spec['rand_short_side_min'])
    return (long_side, short_side) if rng.random() < 0.5 else (short_side, long_side)


class DynamicSizeBatchSampler(torch.utils.data.BatchSampler):
    """Batches of (index, (W, H)) whose size depends only on (seed, epoch, batch_idx // num_processes)."""

    def __init__(self, sampler, batch_size: int, num_processes: int, spec: dict, seed: int, epoch_st: int):
        super().__init__(sampler, batch_size, drop_last=True)
        self.num_processes, self.spec, self.seed = num_processes, spec, seed
        self.epoch = epoch_st

    def __iter__(self):
        # Own epoch counter: train.py never calls set_epoch, and accelerate calls it only on an unsharded batch sampler.
        epoch, self.epoch = self.epoch, self.epoch + 1
        for batch_idx, batch in enumerate(super().__iter__()):
            # accelerate's BatchSamplerShard gives rank p the batches k * num_processes + p: one size per step k.
            size_wh = sample_size_wh(self.spec, self.seed, epoch, batch_idx // self.num_processes)
            yield [(idx, size_wh) for idx in batch]


def prepare_dynamic_dataloader(dataset: torch.utils.data.Dataset, batch_size: int, num_processes: int):
    """Training DataLoader whose batches all share one sampled (W, H) per step across ranks."""
    spec = config.dynamic_size
    batch_sampler = DynamicSizeBatchSampler(
        torch.utils.data.RandomSampler(dataset), batch_size, num_processes,
        spec=spec, seed=config.rand_seed, epoch_st=config.epoch_st,
    )
    return torch.utils.data.DataLoader(
        dataset=dataset, batch_sampler=batch_sampler, num_workers=spec['num_workers'], pin_memory=True,
        prefetch_factor=2, persistent_workers=False,
    )
