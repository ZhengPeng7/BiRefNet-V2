"""Regional torch.compile for dynamic-resolution training (config.dynamic_size is not None and config.compile).

Why regions instead of one torch.compile over the whole model: with a new (W, H) on every optimizer step, a
whole-model graph specializes on each shape class, recompiles until Dynamo's cache limit and then falls back to
eager for good. Compiling every DINOv3 block and every decoder module separately with dynamic=True gives small
symbolic-shape graphs that are reused across sizes; the glue between modules, the SGG window attention
(_window_attention: padded / windowed views whose layout guards would recompile per size) and the loss stay eager.
Measured on 2x H200, torch 2.14.0, bs 1 per rank: 15 sizes from 256x384 to 4096^2 (non-aligned and transposed
included) ran without a recompile storm at 0.66-0.88x the step time and 0.77-0.82x the peak memory of eager.

The four knobs in config.dynamic_size['compile'] are private torch APIs; dropping any of them costs recompiles
or memory:
- optimize_ddp=False: Dynamo's DDPOptimizer splits every region graph at DDP bucket boundaries; with it on, the
  AOTAutograd cache is bypassed (warm compile 22 s instead of 6 s per shape), peak memory is +1.7% and the
  small-size steps are 4-8% slower.
- use_duck_shape=False: duck shaping merges symbols that share a hint (W and H on square inputs), so the first
  non-square batch invalidated the guards of every region and recompiled them all (first step 36.8 s vs 3.6 s).
- mix_order_reduction_non_strict_mode=True: Inductor's mixed-order reduction fusion guards on the C*H*W size and
  recompiled whenever the size crossed a threshold (42 vs 19 recompiles on the 7-segment ladder).
- conv_backward_aten_fallback=True: Inductor's convolution_backward lowering guards dX/dW strides to their hints,
  which pins H/W: every new shape recompiled 19-22 times (120 vs 19) and the first step took 62-76 s. Routing the
  op to the ATen fallback keeps the strides symbolic.

Recompiles: torch's default recompile_limit (8 cached compilations per code object) applies. Reaching it does not
crash training: Dynamo stops compiling that code object and runs it eagerly from then on, printing
"torch._dynamo hit config.recompile_limit" to stderr once. In a 400-step run the busiest code objects (SGG
GateWindowAttn and SimpleConvs layout guards) reached 6 of 8. After a run, grep -c "hit config.recompile_limit"
on the stderr log: 0 means every region stayed compiled.
"""
import torch
import torch._dynamo
import torch._inductor.config
import torch._inductor.kernel.conv
import torch._inductor.lowering
import torch.fx.experimental._config


def apply_compile_knobs(knobs: dict) -> None:
    """Set the process-global Dynamo / Inductor options of symbolic-shape regional compile."""
    torch._dynamo.config.optimize_ddp = knobs['optimize_ddp']
    torch.fx.experimental._config.use_duck_shape = knobs['use_duck_shape']
    torch._inductor.config.triton.mix_order_reduction_non_strict_mode = knobs['mix_order_reduction_non_strict_mode']
    if knobs['conv_backward_aten_fallback']:
        # Inductor's convolution_backward lowering guards dX/dW strides to their hints, which pins H/W.
        lowerings = torch._inductor.lowering.lowerings
        lowerings[torch.ops.aten.convolution_backward.default] = torch._inductor.kernel.conv.aten_convolution_backward_fallback


def compile_regions(model, knobs: dict):
    """Compile each DINOv3 block and each decoder module with dynamic=True; glue, SGG window attention, loss stay eager."""
    apply_compile_knobs(knobs)

    def compile_method(module, name='forward'):
        # Instance attribute: module tree and parameter names stay unchanged (no _orig_mod. prefix).
        setattr(module, name, torch.compile(getattr(module, name), mode='default', dynamic=True))

    for block in model.bb.model.blocks:
        compile_method(block)
    decoder, or_module = model.decoder, model.decoder.or_module
    modules = list(model.squeeze_module) if model.config.squeeze_block else []
    modules += list(decoder.decoder_blocks)
    if model.config.dec_ipt:
        for inward_ref in decoder.inward_refs.values():
            modules.append(inward_ref.ipt_blk)
            if inward_ref.gate is not None:
                modules.append(inward_ref.gate)
                if hasattr(inward_ref.gate, '_window_attention'):
                    inward_ref.gate._window_attention = torch.compiler.disable(inward_ref.gate._window_attention)
    if or_module is not None:
        modules += list(or_module.stages)
        compile_method(or_module, 'prepare')
    for module in modules:
        compile_method(module)
    return model
