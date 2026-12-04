"""Measure inference FPS at multiple resolutions and write to benchmark_data.json.

Uses BF16 mixed precision + eval mode + torch.no_grad. Skips OOM resolutions.
Each swept resolution re-pins config.size/ir_size/or_size (see
_bench_utils.set_config_resolution) — otherwise forward resizes every input back
to the config default and all resolutions silently measure the same compute.

Usage:
    conda activate birefnet-v2
    python tools/bench_fps.py --model BiRefNetV2 --resolutions 1024 1536 2048 --runs 30
"""
import argparse
import time

import torch

import _bench_utils as bu


def measure_fps(model, resolution: int, runs: int, warmup: int = 5) -> float | None:
    device = torch.device('cuda')
    x = torch.randn(1, 3, resolution, resolution, device=device)
    try:
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for _ in range(warmup):
                model(x)
            torch.cuda.synchronize()

            start = time.perf_counter()
            for _ in range(runs):
                model(x)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        return runs / elapsed
    except torch.cuda.OutOfMemoryError:
        return None
    finally:
        del x
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='BiRefNetV2')
    parser.add_argument('--resolutions', type=int, nargs='+', default=[1024, 1536, 2048])
    parser.add_argument('--runs', type=int, default=30)
    parser.add_argument('--warmup', type=int, default=5)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for FPS benchmark.")

    print(f"Building {args.model} on {torch.cuda.get_device_name(0)}...")
    model = bu.build_model(args.model, pretrained=True).cuda().eval()

    fps_results: dict[str, float | None] = {}
    for res in args.resolutions:
        bu.set_config_resolution(res)
        torch.cuda.reset_peak_memory_stats()
        fps = measure_fps(model, res, args.runs, args.warmup)
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
        if fps is None:
            print(f"  {res}x{res}: OOM")
        else:
            print(f"  {res}x{res}: {fps:.2f} FPS  (peak {peak_mb:.0f} MB)")
        fps_results[str(res)] = round(fps, 2) if fps is not None else None

    gpu_name = torch.cuda.get_device_name(0)

    def mutate(m):
        existing = m.get('fps') or {}
        for k, v in fps_results.items():
            existing[k] = v
        existing['_gpu'] = gpu_name
        m['fps'] = existing

    bu.update_method(args.model, mutate)
    print(f"\nUpdated: {bu.JSON_PATH}")


if __name__ == '__main__':
    main()
