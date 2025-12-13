import time
import torch
import torch.nn as nn


def count_parameters(model):
    """Count total and trainable parameters.

    Args:
        model: PyTorch model

    Returns:
        tuple: (total_params, trainable_params)
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def count_flops_macs(model, input_size=(1, 3, 1024, 1024)):
    """Count FLOPs and MACs using hook-based method.

    Args:
        model: PyTorch model
        input_size: Input tensor size (B, C, H, W)

    Returns:
        tuple: (total_flops, total_macs)
    """
    flops_dict = {}

    def conv_hook(module, input, output):
        batch_size, input_channels, input_height, input_width = input[0].size()
        output_channels, output_height, output_width = output[0].size()

        kernel_ops = module.kernel_size[0] * module.kernel_size[1] * (module.in_channels / module.groups)
        bias_ops = 1 if module.bias is not None else 0

        macs = output_height * output_width * output_channels * (kernel_ops + bias_ops)
        flops = 2 * macs

        module_name = str(module)
        if module_name not in flops_dict:
            flops_dict[module_name] = {'flops': 0, 'macs': 0}
        flops_dict[module_name]['flops'] += flops
        flops_dict[module_name]['macs'] += macs

    def linear_hook(module, input, output):
        weight_ops = module.weight.numel()
        bias_ops = module.bias.numel() if module.bias is not None else 0

        macs = weight_ops + bias_ops
        flops = 2 * macs

        module_name = str(module)
        if module_name not in flops_dict:
            flops_dict[module_name] = {'flops': 0, 'macs': 0}
        flops_dict[module_name]['flops'] += flops
        flops_dict[module_name]['macs'] += macs

    def norm_hook(module, input, output):
        elements = input[0].numel()
        flops = 5 * elements
        macs = elements

        module_name = str(module)
        if module_name not in flops_dict:
            flops_dict[module_name] = {'flops': 0, 'macs': 0}
        flops_dict[module_name]['flops'] += flops
        flops_dict[module_name]['macs'] += macs

    # Register hooks
    hooks = []
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))
        elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
            hooks.append(module.register_forward_hook(norm_hook))

    # Forward pass
    device = next(model.parameters()).device
    dummy_input = torch.randn(*input_size).to(device)
    model.eval()
    with torch.no_grad():
        _ = model(dummy_input)

    # Remove hooks
    for hook in hooks:
        hook.remove()

    # Sum up
    total_flops = sum(v['flops'] for v in flops_dict.values())
    total_macs = sum(v['macs'] for v in flops_dict.values())

    return total_flops, total_macs


def get_model_complexity(model, input_size=(1, 3, 1024, 1024), verbose=True):
    """Calculate and display model complexity.

    Args:
        model: PyTorch model
        input_size: Input tensor size (B, C, H, W)
        verbose: Whether to print detailed information

    Returns:
        dict: Complexity statistics
    """
    # Count parameters
    total_params, trainable_params = count_parameters(model)

    # Count FLOPs
    try:
        flops, macs = count_flops_macs(model, input_size)
    except Exception as e:
        print(f"Warning: FLOPs calculation failed: {e}")
        flops, macs = 0, 0

    results = {
        'params_total': total_params,
        'params_trainable': trainable_params,
        'params_frozen': total_params - trainable_params,
        'flops': flops,
        'macs': macs,
        'gflops': flops / 1e9,
        'gmacs': macs / 1e9,
        'params_m': total_params / 1e6,
        'params_trainable_m': trainable_params / 1e6,
        'params_frozen_m': (total_params - trainable_params) / 1e6,
    }

    if verbose:
        print("\n" + "="*60)
        print("Model Complexity Analysis")
        print("="*60)
        print(f"Input size: {input_size}")
        print(f"\nParameters:")
        print(f"  Total:      {total_params:,} ({results['params_m']:.2f}M)")
        print(f"  Trainable:  {trainable_params:,} ({results['params_trainable_m']:.2f}M)")
        print(f"  Frozen:     {results['params_frozen']:,} ({results['params_frozen_m']:.2f}M)")
        print(f"\nComputational Complexity:")
        print(f"  FLOPs:  {flops:,} ({results['gflops']:.2f} GFLOPs)")
        print(f"  MACs:   {macs:,} ({results['gmacs']:.2f} GMACs)")
        print("="*60 + "\n")

    return results


def get_model_speed(self, input_size=None, warmup_runs=10, test_runs=100, verbose=True):
    """Measure model inference speed.

    Args:
        input_size: Input tensor size (B, C, H, W), default uses config.size
        warmup_runs: Number of warmup iterations to stabilize GPU
        test_runs: Number of test iterations for averaging
        verbose: Whether to print detailed information

    Returns:
        dict: Speed statistics including FPS, latency, etc.
    """

    device = next(self.parameters()).device
    input_tensor = torch.randn(input_size).to(device)

    # Set model to eval mode
    was_training = self.training
    self.eval()

    # Warmup runs
    if verbose:
        print(f"Running {warmup_runs} warmup iterations...")
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = self(input_tensor)

    # Synchronize CUDA if using GPU
    if device.type == 'cuda':
        torch.cuda.synchronize()

    # Benchmark runs
    if verbose:
        print(f"Running {test_runs} test iterations...")

    times = []
    with torch.no_grad():
        for _ in range(test_runs):
            start_time = time.time()
            _ = self(input_tensor)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            end_time = time.time()
            times.append(end_time - start_time)

    # Restore training mode
    if was_training:
        self.train()

    # Calculate statistics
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
