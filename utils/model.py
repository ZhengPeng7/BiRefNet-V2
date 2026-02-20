import time
import torch
import torch.nn as nn


def count_parameters(model) -> tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def count_flops_macs(model, input_size=(1, 3, 1024, 1024)) -> tuple[float, float]:
    """Count FLOPs and MACs using hook-based method. Returns (total_flops, total_macs)."""
    flops_dict = {}

    def _accumulate(module, flops, macs):
        key = str(module)
        entry = flops_dict.setdefault(key, {'flops': 0, 'macs': 0})
        entry['flops'] += flops
        entry['macs'] += macs

    def conv_hook(module, input, output):
        output_channels, output_height, output_width = output[0].size()
        kernel_ops = module.kernel_size[0] * module.kernel_size[1] * (module.in_channels / module.groups)
        bias_ops = 1 if module.bias is not None else 0
        macs = output_height * output_width * output_channels * (kernel_ops + bias_ops)
        _accumulate(module, 2 * macs, macs)

    def linear_hook(module, input, output):
        macs = module.weight.numel() + (module.bias.numel() if module.bias is not None else 0)
        _accumulate(module, 2 * macs, macs)

    def norm_hook(module, input, output):
        elements = input[0].numel()
        _accumulate(module, 5 * elements, elements)

    hooks = []
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))
        elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
            hooks.append(module.register_forward_hook(norm_hook))

    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        model(torch.randn(*input_size).to(device))

    for hook in hooks:
        hook.remove()

    total_flops = sum(v['flops'] for v in flops_dict.values())
    total_macs = sum(v['macs'] for v in flops_dict.values())
    return total_flops, total_macs


def get_model_complexity(model, input_size=(1, 3, 1024, 1024), verbose=True) -> dict:
    total_params, trainable_params = count_parameters(model)
    frozen_params = total_params - trainable_params

    try:
        flops, macs = count_flops_macs(model, input_size)
    except Exception as e:
        print(f"Warning: FLOPs calculation failed: {e}")
        flops, macs = 0, 0

    results = {
        'params_total': total_params,
        'params_trainable': trainable_params,
        'params_frozen': frozen_params,
        'flops': flops,
        'macs': macs,
        'gflops': flops / 1e9,
        'gmacs': macs / 1e9,
        'params_m': total_params / 1e6,
        'params_trainable_m': trainable_params / 1e6,
        'params_frozen_m': frozen_params / 1e6,
    }

    if verbose:
        print("\n" + "="*60)
        print("Model Complexity Analysis")
        print("="*60)
        print(f"Input size: {input_size}")
        print(f"\nParameters:")
        print(f"  Total:      {total_params:,} ({total_params / 1e6:.2f}M)")
        print(f"  Trainable:  {trainable_params:,} ({trainable_params / 1e6:.2f}M)")
        print(f"  Frozen:     {frozen_params:,} ({frozen_params / 1e6:.2f}M)")
        print(f"\nComputational Complexity:")
        print(f"  FLOPs:  {flops:,} ({flops / 1e9:.2f} GFLOPs)")
        print(f"  MACs:   {macs:,} ({macs / 1e9:.2f} GMACs)")
        print("="*60 + "\n")

    return results


def get_model_speed(self, input_size=None, warmup_runs=10, test_runs=100, verbose=True) -> dict:
    device = next(self.parameters()).device
    input_tensor = torch.randn(input_size).to(device)

    was_training = self.training
    self.eval()

    if verbose:
        print(f"Running {warmup_runs} warmup iterations...")
    with torch.no_grad():
        for _ in range(warmup_runs):
            self(input_tensor)

    if device.type == 'cuda':
        torch.cuda.synchronize()

    if verbose:
        print(f"Running {test_runs} test iterations...")

    times = []
    with torch.no_grad():
        for _ in range(test_runs):
            start_time = time.time()
            self(input_tensor)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            times.append(time.time() - start_time)

    if was_training:
        self.train()

    times = torch.tensor(times)
    mean_time = times.mean().item()
    std_time = times.std().item()
    min_time = times.min().item()
    max_time = times.max().item()
    fps = 1.0 / mean_time

    stats = {
        'mean_latency_ms': mean_time * 1000,
        'std_latency_ms': std_time * 1000,
        'min_latency_ms': min_time * 1000,
        'max_latency_ms': max_time * 1000,
        'fps': fps,
        'device': str(device),
        'input_size': input_size,
        'warmup_runs': warmup_runs,
        'test_runs': test_runs,
    }

    if verbose:
        print("\n" + "="*60)
        print("Inference Speed Benchmark")
        print("="*60)
        print(f"Device:              {stats['device']}")
        print(f"Input size:          {input_size}")
        print(f"Warmup runs:         {warmup_runs}")
        print(f"Test runs:           {test_runs}")
        print("-"*60)
        print(f"Mean latency:        {stats['mean_latency_ms']:.2f} ± {stats['std_latency_ms']:.2f} ms")
        print(f"Min latency:         {stats['min_latency_ms']:.2f} ms")
        print(f"Max latency:         {stats['max_latency_ms']:.2f} ms")
        print(f"Throughput (FPS):    {stats['fps']:.2f}")
        print("="*60 + "\n")

    return stats
