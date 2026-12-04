"""One-click, detailed max-resolution benchmark.

Measures, in one run:
  1. environment snapshot (GPU/driver/CUDA/torch/cudnn/host/date)
  2. max TRAINABLE resolution  (bf16 fwd+bwd, synthetic loss) per batch size,
     coarse ladder + 128-px binary-search refinement, peak VRAM per probe
  3. max INFERENCE resolution  (bf16, no_grad, bs=1), same refinement
  4. FPS curve (bf16, bs=1) with peak VRAM at each resolution

All measurements are weight-agnostic (shape-driven compute/memory): if pretrained
backbone weights are absent on this machine, the model falls back to random init
and the report records pretrained_weights_loaded=false. Note: the trainable probe
is one fwd+bwd (no optimizer state).

Artifacts:
  tools/data/max_res_detailed_<gpu_tag>.json   - full per-probe detail
  tools/data/max_res_detailed_<gpu_tag>.md     - human summary (paste-ready)
  tools/data/benchmark_data.json               - max_trainable_resolution keys updated
A stage skipped with --skip_train / --skip_fps keeps the section an earlier run wrote to the same
max_res_detailed file; _meta.kept_sections lists each kept section with the env it was measured in.

Usage:
    conda activate birefnet-v2
    python tools/bench_max_res_full.py                       # full run (~20-40 min)
    python tools/bench_max_res_full.py --train_bs 1          # single batch size
    python tools/bench_max_res_full.py --skip_fps            # skip FPS curve
    python tools/bench_max_res_full.py --skip_train --skip_fps   # max inference resolution only
"""
import os
# Must precede torch import; reduces fragmentation-induced false OOMs during bisect.
os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')

import argparse
import json
import platform
import time
from datetime import datetime

import torch

import _bench_utils as bu
from bench_max_res import try_train_step
from bench_fps import measure_fps


GRAN = 128  # resolution grid


def env_snapshot(pretrained_loaded: bool) -> dict:
    props = torch.cuda.get_device_properties(0)
    return {
        'date': datetime.now().isoformat(timespec='seconds'),
        'hostname': platform.node(),
        'gpu_name': torch.cuda.get_device_name(0),
        'gpu_vram_gb': round(props.total_memory / (1024 ** 3), 1),
        'gpu_count': torch.cuda.device_count(),
        'gpu_capability': f'{props.major}.{props.minor}',
        'driver': torch.cuda.driver_version if hasattr(torch.cuda, 'driver_version') else None,
        'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
        'torch': torch.__version__,
        'python': platform.python_version(),
        'alloc_conf': os.environ.get('PYTORCH_ALLOC_CONF'),
        'pretrained_weights_loaded': pretrained_loaded,
        'precision': 'bf16 autocast',
    }


def _classify_fail(e: Exception) -> str:
    """Non-OOM runtime failures still bound max-res (e.g. ATen NHWC upsample kernels
    use 32-bit indexing: channels * res^2 must stay below INT_MAX)."""
    s = str(e)
    if 'INT_MAX' in s:
        return 'kernel_limit_int_max'
    return f'runtime_error: {s[:150]}'


def probe_train(model, bs: int, res: int) -> dict:
    bu.set_config_resolution(res)
    t0 = time.perf_counter()
    try:
        ok, peak = try_train_step(model, bs, res)
        reason = None if ok else 'oom'
    except RuntimeError as e:  # try_train_step's finally already cleaned up
        ok, peak, reason = False, -1.0, _classify_fail(e)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    return {'res': res, 'ok': ok, 'reason': reason, 'peak_mb': round(peak, 1),
            'seconds': round(time.perf_counter() - t0, 2)}


def probe_infer(model, res: int) -> dict:
    bu.set_config_resolution(res)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model.eval()
    try:
        fps = measure_fps(model, res, runs=1, warmup=0)
        ok = fps is not None
        reason = None if ok else 'oom'
    except RuntimeError as e:  # measure_fps's finally already cleaned up
        ok, reason = False, _classify_fail(e)
        torch.cuda.empty_cache()
    peak = torch.cuda.max_memory_allocated() / (1024 ** 2) if ok else -1.0
    return {'res': res, 'ok': ok, 'reason': reason, 'peak_mb': round(peak, 1),
            'seconds': round(time.perf_counter() - t0, 2)}


def _fmt(p: dict) -> str:
    return (f"OK  peak {p['peak_mb']} MiB" if p['ok'] else f"FAIL ({p['reason']})") + f"  ({p['seconds']}s)"


def find_max_res(probe_fn, ladder: list[int], label: str) -> dict:
    """Climb `ladder` until first failure (OOM or kernel limit), then bisect
    [last_ok, first_fail) on the GRAN grid."""
    probes = []
    last_ok, first_fail = None, None
    for res in ladder:
        p = probe_fn(res)
        probes.append(p)
        print(f"  [{label}] {res}x{res}: {_fmt(p)}")
        if p['ok']:
            last_ok = res
        else:
            first_fail = res
            break

    if last_ok is None:
        return {'max_ok': None, 'first_fail': first_fail, 'granularity': GRAN, 'probes': probes}
    if first_fail is None:
        print(f"  [{label}] no failure up to {last_ok} — max_ok is a lower bound (extend ladder to refine)")
        return {'max_ok': last_ok, 'first_fail': None, 'granularity': GRAN, 'probes': probes,
                'note': 'no failure within ladder; max_ok is a lower bound'}

    lo, hi = last_ok, first_fail  # invariant: lo OK, hi failed
    while hi - lo > GRAN:
        mid = (lo + hi) // 2 // GRAN * GRAN
        if mid in (lo, hi):
            break
        p = probe_fn(mid)
        probes.append(p)
        print(f"  [{label}] bisect {mid}x{mid}: {_fmt(p)}")
        if p['ok']:
            lo = mid
        else:
            hi = mid
    fail_reason = next((p['reason'] for p in probes if not p['ok'] and p['res'] == hi), None)
    return {'max_ok': lo, 'first_fail': hi, 'fail_reason': fail_reason,
            'granularity': GRAN, 'probes': probes}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='BiRefNetV2')
    parser.add_argument('--train_bs', type=int, nargs='+', default=[1, 4],
                        help='Batch sizes for the max trainable resolution search')
    parser.add_argument('--train_ladder', type=int, nargs='+',
                        default=[1024, 1536, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192])
    parser.add_argument('--infer_ladder', type=int, nargs='+',
                        default=[1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192, 10240, 12288, 14336, 16384])
    parser.add_argument('--fps_resolutions', type=int, nargs='+',
                        default=[1024, 1280, 1536, 2048, 2560, 3072, 4096])
    parser.add_argument('--fps_runs', type=int, default=20)
    parser.add_argument('--skip_fps', action='store_true')
    parser.add_argument('--skip_train', action='store_true', help='skip the trainable search (--train_bs ignored)')
    args = parser.parse_args()
    if args.skip_train:
        args.train_bs = []

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required.')

    print(f"Building {args.model} on {torch.cuda.get_device_name(0)}...")
    try:
        model = bu.build_model(args.model, pretrained=True).cuda()
        pretrained_loaded = True
    except (FileNotFoundError, OSError, RuntimeError) as e:
        print(f"Pretrained backbone weights unavailable ({type(e).__name__}: {e})\n"
              f"-> random init. Max-res/FPS/memory results are unaffected (shape-driven).")
        model = bu.build_model(args.model, pretrained=False).cuda()
        pretrained_loaded = False

    results = {'_meta': {'script': 'bench_max_res_full.py', 'model': args.model},
               'env': env_snapshot(pretrained_loaded)}
    print(json.dumps(results['env'], indent=2))

    # Incremental dump after every stage: a late crash must not lose earlier
    # measurements.
    tag = bu.gpu_tag()
    out_json = bu.DATA_DIR / f'max_res_detailed_{tag}.json'

    # A skipped stage keeps the section an earlier run wrote to this file instead of blanking it;
    # _meta.kept_sections maps each kept section to the env it was measured in.
    skipped = [k for k, skip in (('max_trainable_resolution', args.skip_train),
                                 ('fps_curve_bs1_bf16', args.skip_fps)) if skip]
    previous = json.loads(out_json.read_text()) if skipped and out_json.exists() else {}
    kept = {k: previous[k] for k in skipped if previous.get(k)}
    if kept:
        kept_before = previous['_meta'].get('kept_sections', {})
        results.update(kept)
        results['_meta']['kept_sections'] = {k: kept_before.get(k, previous['env']) for k in kept}

    def dump():
        with open(out_json, 'w') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
            f.write('\n')

    dump()

    # --- 1. max trainable resolution per batch size ---
    results.setdefault('max_trainable_resolution', {})
    for bs in args.train_bs:
        print(f"\n=== Max TRAINABLE resolution (bf16 fwd+bwd, bs={bs}) ===")
        results['max_trainable_resolution'][f'bs{bs}'] = find_max_res(
            lambda r: probe_train(model, bs, r), args.train_ladder, f'train bs={bs}')
        dump()

    # --- 2. max inference resolution (bs=1) ---
    print(f"\n=== Max INFERENCE resolution (bf16, no_grad, bs=1) ===")
    results['max_inference_resolution'] = {'bs1': find_max_res(
        lambda r: probe_infer(model, r), args.infer_ladder, 'infer')}
    dump()

    # --- 3. FPS curve (bs=1) ---
    if not args.skip_fps:
        max_infer = results['max_inference_resolution']['bs1']['max_ok'] or 0
        fps_points = [r for r in args.fps_resolutions if r <= max_infer]
        print(f"\n=== FPS curve (bf16, bs=1, {args.fps_runs} runs) at {fps_points} ===")
        curve = []
        model.eval()
        for res in fps_points:
            bu.set_config_resolution(res)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            fps = measure_fps(model, res, runs=args.fps_runs, warmup=3)
            peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
            curve.append({'res': res, 'fps': round(fps, 2) if fps else None,
                          'peak_mb': round(peak, 1), 'runs': args.fps_runs})
            print(f"  {res}x{res}: {curve[-1]['fps']} FPS, peak {curve[-1]['peak_mb']} MiB")
        results['fps_curve_bs1_bf16'] = curve
        dump()

    # benchmark_data.json: same keys bench_max_res.py writes, kept consistent
    def mutate(m):
        existing = m.get('max_trainable_resolution') or {}
        for bs in args.train_bs:
            existing[f'{tag}_bs{bs}'] = results['max_trainable_resolution'][f'bs{bs}']['max_ok']
        m['max_trainable_resolution'] = existing
    bu.update_method(args.model, mutate)

    # human summary, paste-ready
    env = results['env']
    lines = [f"# Max-resolution benchmark - {env['gpu_name']} ({env['gpu_vram_gb']} GB)",
             '',
             f"- date: {env['date']}  host: {env['hostname']}",
             f"- torch {env['torch']}, cuda {env['cuda']}, cudnn {env['cudnn']}, {env['precision']}",
             f"- alloc: {env['alloc_conf']}, pretrained weights loaded: {env['pretrained_weights_loaded']}",
             '']
    def summary_line(label, r):
        peak = next((p['peak_mb'] for p in r['probes'] if p['ok'] and p['res'] == r['max_ok']), None)
        why = r.get('fail_reason') or 'n/a'
        return (f"- {label}: **{r['max_ok']}** "
                f"(first fail {r['first_fail']}: {why}; peak {peak} MiB at max)")

    for key, kept_env in results['_meta'].get('kept_sections', {}).items():
        lines.insert(-1, f"- {key}: kept from the run of {kept_env['date']} (torch {kept_env['torch']})")
    for key, r in results['max_trainable_resolution'].items():
        lines.append(summary_line(f"max trainable res (bs={key.removeprefix('bs')})", r))
    lines.append(summary_line('max inference res (bs=1)',
                              results['max_inference_resolution']['bs1']))
    if 'fps_curve_bs1_bf16' in results:
        lines += ['', '| res | FPS | peak MiB |', '|---|---|---|']
        lines += [f"| {p['res']} | {p['fps']} | {p['peak_mb']} |" for p in results['fps_curve_bs1_bf16']]
    out_md = bu.DATA_DIR / f'max_res_detailed_{tag}.md'
    out_md.write_text('\n'.join(lines) + '\n')

    print('\n' + '=' * 60)
    print('\n'.join(lines))
    print('=' * 60)
    print(f"\nARTIFACTS:")
    print(f"  {out_json}")
    print(f"  {out_md}")
    print(f"  {bu.JSON_PATH}  (max_trainable_resolution keys updated)")


if __name__ == '__main__':
    main()
