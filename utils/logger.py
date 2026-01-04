import logging
import time
import torch
from functools import wraps


class Logger:
    def __init__(self, path="training.log", accelerator=None):
        self.logger = logging.getLogger('BiRefNetv2')
        self.stdout_handler = logging.StreamHandler()
        self.stdout_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        self.logger.addHandler(self.stdout_handler)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self.accelerator = accelerator if accelerator is not None else None
        if self.accelerator is None or self.accelerator.is_main_process:
            self.file_handler = logging.FileHandler(path, "w")
            self.file_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
            self.logger.addHandler(self.file_handler)

    def info(self, txt, only_main=True):
        if only_main:
            if self.accelerator is None or self.accelerator.is_main_process:
                self.logger.info(txt)
        else:
            self.logger.info(txt)

    def close(self):
        if hasattr(self, 'file_handler') and self.file_handler is not None:
            self.file_handler.close()
        self.stdout_handler.close()


class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0.0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class PerformanceProfiler:
    """
    Profiling tool to identify training bottlenecks.
    Measures GPU utilization, memory usage, and time breakdown.

    Usage:
        # In Trainer.__init__:
        enable_profiling(self, accelerator, logger, report_interval=100)
    """
    def __init__(self, accelerator):
        self.accelerator = accelerator
        self.timers = {}
        self.counts = {}
        self.current_timers = {}

    def start(self, name):
        if self.accelerator.is_main_process:
            torch.cuda.synchronize()
            self.current_timers[name] = time.time()

    def end(self, name):
        if self.accelerator.is_main_process:
            torch.cuda.synchronize()
            if name in self.current_timers:
                elapsed = time.time() - self.current_timers[name]
                if name not in self.timers:
                    self.timers[name] = 0
                    self.counts[name] = 0
                self.timers[name] += elapsed
                self.counts[name] += 1
                del self.current_timers[name]

    def reset(self):
        self.timers = {}
        self.counts = {}
        self.current_timers = {}

    def report(self, logger, prefix="Performance Report"):
        if not self.accelerator.is_main_process:
            return

        if not self.timers:
            return

        # Calculate statistics
        avg_times = {k: v / self.counts[k] for k, v in self.timers.items()}

        # ===== IMPORTANT: Calculate actual overhead =====
        # batch_overhead originally includes the entire _train_batch time
        # We need to subtract the individually timed components
        total_batch_time = avg_times.get('batch_overhead', 0)
        forward_time = avg_times.get('forward', 0)
        backward_time = avg_times.get('backward', 0)
        optimizer_time = avg_times.get('optimizer', 0)

        # Actual overhead = total time - core computation time
        true_overhead = total_batch_time - forward_time - backward_time - optimizer_time

        # Update avg_times (for subsequent display and analysis)
        avg_times['batch_overhead'] = true_overhead

        # GPU Memory
        mem_allocated = torch.cuda.memory_allocated() / 1024**3
        mem_reserved = torch.cuda.memory_reserved() / 1024**3

        # Build report
        logger.info("=" * 80)
        logger.info(f"📊 {prefix}")
        logger.info("=" * 80)
        logger.info(f"🔢 Iterations measured: {self.counts.get('total_iteration', 0)}")
        logger.info(f"💾 GPU Memory: {mem_allocated:.2f}GB allocated / {mem_reserved:.2f}GB reserved")
        logger.info("")
        logger.info("⏱️  Time Breakdown (Average per iteration):")
        logger.info("-" * 80)

        # Sort by time descending
        sorted_items = sorted(avg_times.items(), key=lambda x: x[1], reverse=True)

        for name, avg_time in sorted_items:
            if name == 'total_iteration':
                continue
            percentage = (avg_time / avg_times.get('total_iteration', 1)) * 100
            logger.info(f"  {name:.<30} {avg_time*1000:>8.2f} ms  ({percentage:>5.1f}%)")

        logger.info("-" * 80)
        logger.info(f"  {'TOTAL (per iteration)':.<30} {avg_times.get('total_iteration', 0)*1000:>8.2f} ms  (100.0%)")
        logger.info(f"  {'Throughput':.<30} {1/avg_times.get('total_iteration', 1):>8.2f} it/s")
        logger.info("=" * 80)

        # Bottleneck analysis
        self._analyze_bottlenecks(logger, avg_times)

    def _analyze_bottlenecks(self, logger, avg_times):
        total = avg_times.get('total_iteration', 1)
        data_loading = avg_times.get('data_loading', 0)
        forward = avg_times.get('forward', 0)
        batch_overhead = avg_times.get('batch_overhead', 0)  # Renamed
        backward = avg_times.get('backward', 0)
        optimizer = avg_times.get('optimizer', 0)

        logger.info("🔍 Bottleneck Analysis:")
        logger.info("-" * 80)

        if data_loading / total > 0.2:
            logger.info("⚠️  DATA LOADING is a bottleneck (>20% of time)")
            logger.info("   → Increase num_workers in DataLoader")
            logger.info("   → Enable pin_memory=True")

        if forward / total > 0.4:
            logger.info("⚠️  FORWARD PASS is a bottleneck (>40% of time)")
            logger.info("   → Enable torch.compile() if not already")
            logger.info("   → Use mixed precision (bf16/fp16)")

        # Updated explanation for batch overhead
        if batch_overhead / total > 0.15:
            logger.info("⚠️  BATCH OVERHEAD is high (>15% of time)")
            logger.info("   → This includes: data prep, loss computation, logging")
            logger.info("   → If OT Loss is enabled, check if it's too expensive")
            logger.info("   → Reduce num_samples in OTLoss if needed")

        if backward / total > 0.35:
            logger.info("⚠️  BACKWARD PASS is a bottleneck (>35% of time)")
            logger.info("   → This is often normal for large models")

        compute_time = forward + backward + optimizer
        if data_loading / total > compute_time / total:
            logger.info("⚠️  GPU is UNDERUTILIZED - Data loading is slower than compute")
            logger.info("   → This is the PRIMARY bottleneck")
            logger.info("   → Increasing batch_size won't help until data loading is fixed")
        else:
            logger.info("✅ GPU is well utilized - Compute dominates over data loading")
            if forward + backward > 0.8 * total:
                logger.info("   → GPU compute is saturated")
                logger.info("   → Increasing batch_size may not speed up training")

        logger.info("=" * 80)


def enable_profiling(trainer, accelerator, logger, report_interval=100):
    """
    Decorator-like function to inject performance profiling into Trainer.

    Zero code duplication - uses minimal hooks only.

    Args:
        trainer: Trainer instance
        accelerator: Accelerator instance
        logger: Logger instance
        report_interval: Report every N iterations

    Usage in Trainer.__init__:
        from utils import enable_profiling
        enable_profiling(self, accelerator, args.logger, report_interval=100)
    """
    import time
    import torch

    profiler = PerformanceProfiler(accelerator)

    # Backup original methods
    original_train_batch = trainer._train_batch
    original_train_epoch = trainer.train_epoch

    # Hook wrapper factory
    def create_timing_hook(name):
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                profiler.start(name)
                result = func(*args, **kwargs)
                profiler.end(name)
                return result
            return wrapper
        return decorator

    # Minimal wrapper for _train_batch - only add component-level timing
    @wraps(original_train_batch)
    def profiled_train_batch(batch):
        # Hook model forward method instead of __call__
        original_model_forward = trainer.model.forward
        trainer.model.forward = create_timing_hook('forward')(original_model_forward)

        # Hook optimizer step
        original_optimizer_step = trainer.optimizer.step
        trainer.optimizer.step = create_timing_hook('optimizer')(original_optimizer_step)

        # Hook backward
        original_backward = trainer.accelerator.backward
        trainer.accelerator.backward = create_timing_hook('backward')(original_backward)

        # Measure batch overhead (data prep + loss computation + misc operations)
        profiler.start('batch_overhead')
        try:
            # Execute original method (zero duplication!)
            loss_dict = original_train_batch(batch)
        finally:
            # Restore all hooks
            trainer.model.forward = original_model_forward
            trainer.optimizer.step = original_optimizer_step
            trainer.accelerator.backward = original_backward
            profiler.end('batch_overhead')

        return loss_dict

    # Minimal wrapper for train_epoch - only add iteration timing and data loading measurement
    @wraps(original_train_epoch)
    def profiled_train_epoch(epoch):
        profiler.reset()
        data_start_time = None

        # Intercept the train_loader iteration
        original_loader = trainer.train_loader

        class ProfiledDataLoader:
            def __iter__(self):
                nonlocal data_start_time
                for batch_idx, batch in enumerate(original_loader):
                    # Measure data loading time
                    if accelerator.is_main_process and data_start_time is not None:
                        torch.cuda.synchronize()
                        data_end_time = time.time()
                        if 'data_loading' not in profiler.timers:
                            profiler.timers['data_loading'] = 0
                            profiler.counts['data_loading'] = 0
                        profiler.timers['data_loading'] += (data_end_time - data_start_time)
                        profiler.counts['data_loading'] += 1

                    profiler.start('total_iteration')

                    # Yield batch for processing
                    yield batch

                    profiler.end('total_iteration')

                    # Report at interval
                    if batch_idx == report_interval:
                        profiler.report(logger)
                        profiler.reset()
                        data_start_time = None

                    # Record next data loading start time
                    if accelerator.is_main_process:
                        torch.cuda.synchronize()
                        data_start_time = time.time()

            def __len__(self):
                return len(original_loader)

        # Temporarily replace train_loader
        trainer.train_loader = ProfiledDataLoader()

        # Replace _train_batch temporarily
        original_current_train_batch = trainer._train_batch
        trainer._train_batch = profiled_train_batch

        try:
            # Execute original train_epoch (zero duplication!)
            result = original_train_epoch(epoch)

            # Final report
            profiler.report(logger, prefix=f"Epoch {epoch} Summary")

            return result
        finally:
            # Restore everything
            trainer.train_loader = original_loader
            trainer._train_batch = original_current_train_batch

    # Replace methods
    trainer.train_epoch = profiled_train_epoch

    logger.info("✅ Performance profiling ENABLED")
