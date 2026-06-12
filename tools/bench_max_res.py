"""Find max trainable resolution via real forward+backward in BF16.

For each resolution, tries forward + backward with a synthetic BCE loss.
Captures OOM and records the largest passing resolution.
Each swept resolution re-pins config.size/ir_size/or_size (see
_bench_utils.set_config_resolution) so the tested resolution is real.

Usage:
    conda activate cv
    python tools/bench_max_res.py --model BiRefNet2 --bs 1
    python tools/bench_max_res.py --model BiRefNet2 --bs 1 --resolutions 1024 1280 1536
"""
import argparse
import gc

import torch

import _bench_utils as bu


def _collect_grad_tensors(obj):
    """Recursively yield float tensors that carry gradient (for dummy loss)."""
    if torch.is_tensor(obj):
        if obj.is_floating_point() and obj.requires_grad:
            yield obj
        return
    if isinstance(obj, (list, tuple)):
        for x in obj:
            yield from _collect_grad_tensors(x)


def try_train_step(model, bs: int, resolution: int) -> tuple[bool, float]:
    """Run one forward+backward pass. Returns (ok, peak_memory_MB). peak=-1 on OOM."""
    device = torch.device('cuda')
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    try:
        x = torch.randn(bs, 3, resolution, resolution, device=device, requires_grad=False)
        gts = torch.rand(bs, 1, resolution, resolution, device=device)
        model.train()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(x, gts=gts)
            grad_tensors = list(_collect_grad_tensors(out))
            if not grad_tensors:
                raise RuntimeError("No grad-carrying tensors in model output.")
            loss = sum(t.float().mean() for t in grad_tensors) / len(grad_tensors)
        loss.backward()
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
        return True, peak_mb
    except torch.cuda.OutOfMemoryError:
        return False, -1.0
    finally:
        # `del locals()[name]` is a no-op in CPython — rebind explicitly so the big
        # tensors (incl. grad_tensors, which holds refs into `out`) are actually
        # released before cache cleanup.
        x = gts = out = grad_tensors = loss = None  # noqa: F841
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='BiRefNet2')
    parser.add_argument('--bs', type=int, default=1)
    parser.add_argument(
        '--resolutions', type=int, nargs='+',
        default=[1024, 1536, 2048, 2560, 3072, 4096, 5120],
        help='Resolutions to test in order. Stops at first OOM.',
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required.")

    print(f"Building {args.model} on {torch.cuda.get_device_name(0)}...")
    model = bu.build_model(args.model, pretrained=True).cuda()

    max_ok = None
    for res in args.resolutions:
        bu.set_config_resolution(res)
        ok, peak = try_train_step(model, args.bs, res)
        if ok:
            print(f"  bs={args.bs} {res}x{res}: OK (peak {peak:.0f} MB)")
            max_ok = res
        else:
            print(f"  bs={args.bs} {res}x{res}: OOM (stopping)")
            break

    key = f"{bu.gpu_tag()}_bs{args.bs}"

    def mutate(m):
        existing = m.get('max_trainable_resolution') or {}
        existing[key] = max_ok
        m['max_trainable_resolution'] = existing

    bu.update_method(args.model, mutate)
    print(f"\n{key} max resolution: {max_ok}")
    print(f"Updated: {bu.JSON_PATH}")


if __name__ == '__main__':
    main()
