"""Measure trainable/total parameters and computational cost (MACs).

Usage:
    conda activate birefnet-v2
    python tools/bench_params.py --model BiRefNetV2
    python tools/bench_params.py --model BiRefNetV2 --macs-resolution 1024
    python tools/bench_params.py --model BiRefNetV2 --no-macs   # skip MACs (CPU-only)
"""
import argparse

import torch

import _bench_utils as bu


def detect_frozen_module(model) -> str | None:
    """Return name of the largest fully-frozen top-level submodule (e.g. backbone)."""
    candidates = []
    for name, mod in model.named_children():
        params = list(mod.parameters())
        if not params:
            continue
        if all(not p.requires_grad for p in params):
            n_frozen = sum(p.numel() for p in params)
            candidates.append((n_frozen, name))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def measure_gmacs(model, resolution: int) -> float:
    """Run one forward on CUDA (if available) and return GMACs via FlopCounterMode.

    Pins config.size/ir_size/or_size to `resolution` first — forward resizes its
    input back to config.size, so the input tensor alone does not determine the
    measured resolution (as in bench_fps/bench_max_res).
    """
    from utils.model import count_flops_macs
    bu.set_config_resolution(resolution)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    _, macs = count_flops_macs(model, input_size=(1, 3, resolution, resolution))
    return macs / 1e9


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='BiRefNetV2')
    parser.add_argument('--macs-resolution', type=int, default=1024,
                        help='Resolution at which to measure MACs (default: 1024).')
    parser.add_argument('--no-macs', action='store_true', help='Skip MACs measurement.')
    args = parser.parse_args()

    print(f"Building {args.model}...")
    pretrained = not args.no_macs  # MACs needs a real forward; grab weights for safety
    model = bu.build_model(args.model, pretrained=pretrained)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_name = detect_frozen_module(model)

    total_m = round(total / 1e6, 2)
    trainable_m = round(trainable / 1e6, 2)
    frozen_m = round((total - trainable) / 1e6, 2)

    print(f"\n=== {args.model} ===")
    print(f"  Total:     {total_m} M")
    print(f"  Trainable: {trainable_m} M")
    print(f"  Frozen:    {frozen_m} M  (module: {frozen_name})")

    gmacs = None
    gmacs_key = f"gmacs_{args.macs_resolution}"
    if not args.no_macs:
        print(f"  Measuring MACs at {args.macs_resolution}x{args.macs_resolution}...")
        gmacs = round(measure_gmacs(model, args.macs_resolution), 2)
        print(f"  GMACs:     {gmacs}")

    def mutate(m):
        existing = m.get('params') or {}
        params_block = dict(existing)
        params_block['trainable_M'] = trainable_m
        params_block['total_M'] = total_m
        if frozen_name and frozen_m > 0:
            params_block.setdefault('frozen_backbone', frozen_name)
        if gmacs is not None:
            params_block[gmacs_key] = gmacs
        m['params'] = params_block

    bu.update_method(args.model, mutate)
    print(f"\nUpdated: {bu.JSON_PATH}")


if __name__ == '__main__':
    main()
