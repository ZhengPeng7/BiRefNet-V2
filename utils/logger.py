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
        self.accelerator = accelerator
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
                elapsed = time.time() - self.current_timers.pop(name)
                self.timers[name] = self.timers.get(name, 0) + elapsed
                self.counts[name] = self.counts.get(name, 0) + 1

    def reset(self):
        self.timers = {}
        self.counts = {}
        self.current_timers = {}

    def report(self, logger, prefix="Performance Report"):
        if not self.accelerator.is_main_process:
            return

        if not self.timers:
            return

        avg_times = {k: v / self.counts[k] for k, v in self.timers.items()}

        # Subtract individually timed components from batch_overhead to get true overhead
        avg_times['batch_overhead'] = (
            avg_times.get('batch_overhead', 0)
            - avg_times.get('forward', 0)
            - avg_times.get('backward', 0)
            - avg_times.get('optimizer', 0)
        )

        mem_allocated = torch.cuda.memory_allocated() / 1024**3
        mem_reserved = torch.cuda.memory_reserved() / 1024**3

        logger.info("=" * 80)
        logger.info(f"📊 {prefix}")
        logger.info("=" * 80)
        logger.info(f"🔢 Iterations measured: {self.counts.get('total_iteration', 0)}")
        logger.info(f"💾 GPU Memory: {mem_allocated:.2f}GB allocated / {mem_reserved:.2f}GB reserved")
        logger.info("")
        logger.info("⏱️  Time Breakdown (Average per iteration):")
        logger.info("-" * 80)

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

        self._analyze_bottlenecks(logger, avg_times)

    def _analyze_bottlenecks(self, logger, avg_times):
        total = avg_times.get('total_iteration', 1)
        data_loading = avg_times.get('data_loading', 0)
        forward = avg_times.get('forward', 0)
        batch_overhead = avg_times.get('batch_overhead', 0)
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

        if batch_overhead / total > 0.15:
            logger.info("⚠️  BATCH OVERHEAD is high (>15% of time)")
            logger.info("   → This includes: data prep, loss computation, logging")
            logger.info("   → If OT Loss is enabled, check if it's too expensive")
            logger.info("   → Reduce num_samples in OTLoss if needed")

        if backward / total > 0.35:
            logger.info("⚠️  BACKWARD PASS is a bottleneck (>35% of time)")
            logger.info("   → This is often normal for large models")

        compute_time = forward + backward + optimizer
        if data_loading > compute_time:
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
    """Inject performance profiling into Trainer via method wrapping."""
    profiler = PerformanceProfiler(accelerator)

    original_train_batch = trainer._train_batch
    original_train_epoch = trainer.train_epoch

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

    @wraps(original_train_batch)
    def profiled_train_batch(batch):
        original_model_forward = trainer.model.forward
        trainer.model.forward = create_timing_hook('forward')(original_model_forward)

        original_optimizer_step = trainer.optimizer.step
        trainer.optimizer.step = create_timing_hook('optimizer')(original_optimizer_step)

        original_backward = trainer.accelerator.backward
        trainer.accelerator.backward = create_timing_hook('backward')(original_backward)

        profiler.start('batch_overhead')
        try:
            loss_dict = original_train_batch(batch)
        finally:
            trainer.model.forward = original_model_forward
            trainer.optimizer.step = original_optimizer_step
            trainer.accelerator.backward = original_backward
            profiler.end('batch_overhead')

        return loss_dict

    @wraps(original_train_epoch)
    def profiled_train_epoch(epoch):
        profiler.reset()
        data_start_time = None

        original_loader = trainer.train_loader

        class ProfiledDataLoader:
            def __iter__(self):
                nonlocal data_start_time
                for batch_idx, batch in enumerate(original_loader):
                    if accelerator.is_main_process and data_start_time is not None:
                        torch.cuda.synchronize()
                        elapsed = time.time() - data_start_time
                        profiler.timers['data_loading'] = profiler.timers.get('data_loading', 0) + elapsed
                        profiler.counts['data_loading'] = profiler.counts.get('data_loading', 0) + 1

                    profiler.start('total_iteration')

                    yield batch

                    profiler.end('total_iteration')

                    if batch_idx == report_interval:
                        profiler.report(logger)
                        profiler.reset()
                        data_start_time = None

                    if accelerator.is_main_process:
                        torch.cuda.synchronize()
                        data_start_time = time.time()

            def __len__(self):
                return len(original_loader)

        trainer.train_loader = ProfiledDataLoader()
        original_current_train_batch = trainer._train_batch
        trainer._train_batch = profiled_train_batch

        try:
            result = original_train_epoch(epoch)
            profiler.report(logger, prefix=f"Epoch {epoch} Summary")

            return result
        finally:
            trainer.train_loader = original_loader
            trainer._train_batch = original_current_train_batch

    trainer.train_epoch = profiled_train_epoch

    logger.info("✅ Performance profiling ENABLED")
