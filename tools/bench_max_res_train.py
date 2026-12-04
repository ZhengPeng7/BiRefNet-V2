"""Max TRAINABLE resolution under the real training setting (the train.py path).

Unlike bench_max_res_full.py (single GPU, eager, synthetic loss, no optimizer), every probe here
replays train.py: accelerate (config.mixed_precision) + torch.compile (config.compile) + PixLoss (+ OR loss)
+ Lion step + lr_scheduler.step(), with config.batch_size = per-GPU bs. --nproc 1 runs one plain python
process (no torchrun, no DDP wrapper); --nproc N>1 runs torchrun DDP exactly like train.py.

Driver (default): ladder + GRAN bisection; each probe is its own subprocess, so an OOM on any rank
(torchrun then kills the other ranks) or a hang (timeout) cannot poison the next probe.
Worker (--probe RES --bs B): one rank of that probe; runs --steps real training steps (step 1 includes
the compile) and writes its peak VRAM to --out_dir/probe_<res>_bs<B>_rank<k>.json.
A missing backbone weight file is not an error: the backbone is randomly initialised (peak VRAM is
shape-driven) and env.pretrained_weights_loaded records it, as in bench_max_res_full.py.

Usage (from BiRefNet-V2/, same env as training):
    python tools/bench_max_res_train.py                       # all GPUs, bs 1 2 4, full ladder
    python tools/bench_max_res_train.py --nproc 2 --train_bs 2
    python tools/bench_max_res_train.py --nproc 1 --train_bs 1 --train_ladder 1920 2432 2944   # single GPU
    python tools/bench_max_res_train.py --train_ladder 1024 --train_bs 1 --no_write   # smoke
Artifacts: tools/data/max_res_train_<gpu_tag>_<mode>.{json,md} with mode = 1gpu | ddp<N>; benchmark_data.json
keys <gpu_tag>_train_<mode>_bs<B> under max_trainable_resolution.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
import types

import torch

import _bench_utils as bu
from bench_max_res_full import GRAN, _fmt, env_snapshot, find_max_res

if tuple(int(v) for v in torch.__version__.split('+')[0].split('.')[:3]) >= (2, 5, 0):
    # Same allocator setting train.py applies before any CUDA allocation.
    key = 'PYTORCH_CUDA_ALLOC_CONF' if tuple(int(v) for v in torch.__version__.split('+')[0].split('.')[:3]) < (2, 9, 0) else 'PYTORCH_ALLOC_CONF'
    os.environ[key] = 'expandable_segments:True'

EPOCHS = 120  # only sizes the lr schedule (steps_per_epoch x epochs); irrelevant to peak memory


def _classify_fail(e: Exception) -> str:
    return 'kernel_limit_int_max' if 'INT_MAX' in str(e) else f'runtime_error: {str(e)[:150]}'


# ---------------------------------------------------------------- worker (one rank)
class _Loader:
    """Stand-in for train_loader: init_models_optimizers only needs len() for the lr schedule."""
    def __len__(self):
        return 1000


class _Logger:
    def __init__(self, accelerator):
        self.acc = accelerator

    def info(self, msg):
        if self.acc.is_main_process:
            print(msg, flush=True)


def worker(args):
    bu.setup_project_path()
    bu.set_config_resolution(args.probe)
    from configs.config import config
    from engine.setup import get_accelerator
    from engine.model_optim import init_models_optimizers
    from losses.loss import PixLoss
    from utils import set_seed

    config.batch_size = args.bs
    import models.backbones.build_backbone as bb_module
    pretrained_loaded = os.path.isfile(config.bb_weights[config.bb])
    if not pretrained_loaded:  # shape-driven measurement: random init when the weight file is absent
        bb_module.load_weights = lambda model, _name: model
    accelerator = get_accelerator(mixed_precision=config.mixed_precision)
    device = accelerator.local_process_index
    rank, world = accelerator.process_index, accelerator.num_processes
    if config.rand_seed is not None:
        set_seed(config.rand_seed + device)  # same call as train.py; also sets cudnn.deterministic=True
    targs = types.SimpleNamespace(finetune=None, epochs=EPOCHS, warmup_epochs=max(5, int(EPOCHS * 0.05)),
                                  logger=_Logger(accelerator))
    out = {'res': args.probe, 'bs': args.bs, 'rank': rank, 'world': world, 'ok': False, 'reason': None,
           'peak_mb': -1.0, 'step_peak_mb': [], 'step_reserved_mb': [], 'step_free_mb': [], 'step_seconds': []}
    if rank == 0:
        out['gpu_tag'] = bu.gpu_tag()
        out['env'] = env_snapshot(pretrained_loaded=pretrained_loaded)
        out['env'].update(nproc=world, per_gpu_bs=args.bs, compile=config.compile,
                          mixed_precision=config.mixed_precision, precisionHigh=config.precisionHigh,
                          optimizer=config.optimizer,
                          setting='train.py path: ' + ('single process, no DDP' if world == 1 else 'torchrun DDP')
                          + ' + accelerate + torch.compile + PixLoss(+OR) + Lion step')
    try:
        model, optimizer, lr_scheduler = init_models_optimizers(_Loader(), targs, device)
        model, optimizer, lr_scheduler = accelerator.prepare(model, optimizer, lr_scheduler)
        or_module = accelerator.unwrap_model(model).decoder.or_module
        pix_loss = PixLoss()
        model.train()
        for step in range(args.steps):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            # Mirrors Trainer._train_batch + the per-batch lr_scheduler.step() of train_epoch.
            inputs = torch.randn(args.bs, 3, args.probe, args.probe, device=accelerator.device)
            gts = torch.rand(args.bs, 1, args.probe, args.probe, device=accelerator.device)
            optimizer.zero_grad()
            scaled_preds, or_auxes = model(inputs, gts=gts)
            loss_pix, _ = pix_loss(scaled_preds, torch.clamp(gts, 0, 1), pix_loss_lambda=1.0)
            loss = loss_pix
            if or_module is not None:
                loss_out_ref, _ = or_module.compute_loss(or_auxes)
                loss = loss + loss_out_ref
            accelerator.backward(loss)
            grad_clip = getattr(config, 'grad_clip_norm', 0)
            if grad_clip > 0:
                accelerator.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            lr_scheduler.step()
            torch.cuda.synchronize()
            out['step_peak_mb'].append(round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1))
            out['step_reserved_mb'].append(round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1))
            out['step_free_mb'].append(round(torch.cuda.mem_get_info()[0] / (1024 ** 2), 1))
            out['step_seconds'].append(round(time.perf_counter() - t0, 2))
            print(f"  [rank {rank}] step {step + 1}: loss {loss.item():.4g} peak {out['step_peak_mb'][-1]} MiB "
                  f"reserved {out['step_reserved_mb'][-1]} MiB free {out['step_free_mb'][-1]} MiB "
                  f"({out['step_seconds'][-1]}s)", flush=True)
            del scaled_preds, or_auxes, loss, loss_pix  # Trainer._train_batch frees its outputs on return
        out['ok'], out['peak_mb'] = True, max(out['step_peak_mb'])
    except torch.cuda.OutOfMemoryError:
        out['reason'] = 'oom'
    except RuntimeError as e:
        out['reason'] = _classify_fail(e)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f'probe_{args.probe}_bs{args.bs}_rank{rank}.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(f"  [rank {rank}] {args.probe}x{args.probe} bs={args.bs}: {'OK' if out['ok'] else 'FAIL ' + str(out['reason'])}", flush=True)
    sys.exit(0 if out['ok'] else 3)


# ---------------------------------------------------------------- driver
def run_probe(args, bs: int, res: int) -> dict:
    for f in glob.glob(os.path.join(args.out_dir, f'probe_{res}_bs{bs}_rank*.json')):
        os.remove(f)
    launcher = [] if args.nproc == 1 else ['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node', str(args.nproc)]
    cmd = [sys.executable, *launcher, os.path.abspath(__file__), '--probe', str(res), '--bs', str(bs),
           '--steps', str(args.steps), '--out_dir', args.out_dir, '--model', args.model]
    t0 = time.perf_counter()
    reason = None
    try:
        proc = subprocess.run(cmd, timeout=args.timeout)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        rc, reason = -1, f'timeout>{args.timeout}s'
    ranks = []
    for f in sorted(glob.glob(os.path.join(args.out_dir, f'probe_{res}_bs{bs}_rank*.json'))):
        with open(f) as fh:
            ranks.append(json.load(fh))
    ok = rc == 0 and len(ranks) == args.nproc and all(r['ok'] for r in ranks)
    if not ok and reason is None:
        reason = next((r['reason'] for r in ranks if r['reason']), None) or f'exit_code_{rc}'
    r0 = next((r for r in ranks if r['rank'] == 0), None)
    return {'res': res, 'ok': ok, 'reason': None if ok else reason,
            'peak_mb': max((r['peak_mb'] for r in ranks), default=-1.0) if ok else -1.0,
            'peak_mb_ranks': [r['peak_mb'] for r in ranks] if ok else [],
            'step_peak_mb_rank0': r0['step_peak_mb'] if r0 else [],
            'step_reserved_mb_rank0': r0['step_reserved_mb'] if r0 else [],
            'min_free_mb_ranks': [min(r['step_free_mb']) for r in ranks if r['step_free_mb']] if ok else [],
            'seconds': round(time.perf_counter() - t0, 2), 'env': (r0 or {}).get('env'), 'gpu_tag': (r0 or {}).get('gpu_tag')}


def driver(args):
    if args.nproc is None:
        args.nproc = int(subprocess.run([sys.executable, '-c', 'import torch; print(torch.cuda.device_count())'],
                                        capture_output=True, text=True, check=True).stdout.strip())
    os.makedirs(args.out_dir, exist_ok=True)
    mode = '1gpu' if args.nproc == 1 else f'ddp{args.nproc}'
    launch = 'single process (no DDP)' if args.nproc == 1 else 'torchrun DDP'
    print(f"max trainable resolution, train.py setting, {args.nproc} GPU(s) {launch}, per-GPU bs {args.train_bs}")
    results, env, tag = {}, None, None
    for bs in args.train_bs:
        def probe(res, _bs=bs):
            nonlocal env, tag
            p = run_probe(args, _bs, res)
            env, tag = env or p.pop('env'), tag or p.pop('gpu_tag')
            p.pop('env', None), p.pop('gpu_tag', None)
            return p
        results[f'bs{bs}'] = find_max_res(probe, list(args.train_ladder), f'train {mode} bs={bs}')
    print('\n' + '=' * 60)
    lines = [f"# Max trainable resolution (train.py setting) - {env['gpu_name'] if env else '?'} ({env['gpu_vram_gb'] if env else '?'} GB), "
             f"{args.nproc} GPU(s), {launch}", '',
             f"- date: {env['date'] if env else '?'}  host: {env['hostname'] if env else '?'}",
             f"- torch {env['torch'] if env else '?'}, cuda {env['cuda'] if env else '?'}, {env['mixed_precision'] if env else '?'}, "
             f"compile={env['compile'] if env else '?'}, optimizer={env['optimizer'] if env else '?'}, {args.steps} real steps per probe",
             f"- setting: {env['setting'] if env else '?'}", '']
    for bs, r in results.items():
        who = f"1 GPU, {bs}" if args.nproc == 1 else f"{args.nproc} GPUs x per-GPU {bs}, global batch {args.nproc * int(bs[2:])}"
        lines.append(f"- max trainable res ({who}): **{r['max_ok']}** "
                     f"(first fail {r['first_fail']}: {r.get('fail_reason')}; peak "
                     f"{next((p['peak_mb'] for p in r['probes'] if p['ok'] and p['res'] == r['max_ok']), '?')} MiB per GPU at max)")
    print('\n'.join(lines) + '\n' + '=' * 60)
    if args.no_write or env is None:
        return
    tag = tag or 'unknown_gpu'
    out_json = bu.DATA_DIR / f'max_res_train_{tag}_{mode}.json'
    out_md = bu.DATA_DIR / f'max_res_train_{tag}_{mode}.md'
    bu.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_json, 'w') as f:
        json.dump({'_meta': {'script': 'bench_max_res_train.py', 'model': args.model, 'nproc': args.nproc, 'steps': args.steps},
                   'env': env, 'max_trainable_resolution': results}, f, indent=1)
    out_md.write_text('\n'.join(lines) + '\n')

    def mutate(m):
        m.setdefault('max_trainable_resolution', {})
        for bs, r in results.items():
            m['max_trainable_resolution'][f'{tag}_train_{mode}_{bs}'] = r['max_ok']
    bu.update_method(args.model, mutate)
    print(f"\nARTIFACTS:\n  {out_json}\n  {out_md}\n  {bu.JSON_PATH}  (max_trainable_resolution keys updated)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='BiRefNetV2')
    parser.add_argument('--probe', type=int, default=None, help='worker mode: resolution of this probe (set by the driver)')
    parser.add_argument('--bs', type=int, default=1, help='worker mode: per-GPU batch size of this probe')
    parser.add_argument('--steps', type=int, default=2, help='real training steps per probe (step 1 includes compile)')
    parser.add_argument('--nproc', type=int, default=None, help='GPUs per probe (1 = plain python, >1 = torchrun DDP); default: all')
    parser.add_argument('--train_bs', type=int, nargs='+', default=[1, 2, 4], help='per-GPU batch sizes to search')
    parser.add_argument('--train_ladder', type=int, nargs='+', default=[1024, 1536, 2048, 2560, 3072, 3584, 4096, 5120, 6144])
    parser.add_argument('--timeout', type=int, default=1800, help='seconds per probe before it counts as failed')
    parser.add_argument('--out_dir', default='/tmp/bench_max_res_train', help='per-rank probe JSONs')
    parser.add_argument('--no_write', action='store_true', help='do not write tools/data artifacts (smoke)')
    args = parser.parse_args()
    if args.probe is not None:
        worker(args)
    else:
        driver(args)


if __name__ == '__main__':
    main()
