import os
import warnings
import datetime
import argparse
import torch
from torch.utils.tensorboard import SummaryWriter

from engine import get_accelerator, init_data_loaders, init_models_optimizers, Trainer
from utils import Logger, set_seed, pytorch_version_tuple, enable_profiling
from configs.config import config


if pytorch_version_tuple >= (2, 5, 0):
    # w/o compile + BF16 + BS 4 + GPUx8 + bb dino_v3_b: 32.5GB -> 26.5GB
    # w/  compile + BF16 + BS 4 + GPUx8 + bb dino_v3_b: 17.8GB -> 17.5GB
    if pytorch_version_tuple < (2, 9, 0):
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    else:
        os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'


def main():
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--finetune', default=None, type=str, help='Path to pretrained weights for finetuning.')
    parser.add_argument('--epochs', required=True, type=int, help='The number of training epochs (passed by scripts/train.sh per task).')
    parser.add_argument('--ckpt_dir', default='ckpts/tmp', help='The folder to save ckpts and logs.')
    args = parser.parse_args()
    args.warmup_epochs = max(5, int(args.epochs * 0.05))

    # Adjust per-GPU batch size to match global_batch_size across GPUs
    num_gpus = int(os.environ.get('WORLD_SIZE', torch.cuda.device_count() or 1))
    per_gpu_bs = min(config.batch_size, config.global_batch_size // num_gpus)
    per_gpu_bs = max(per_gpu_bs, 1)
    config.batch_size = per_gpu_bs

    accelerator = get_accelerator(mixed_precision=config.mixed_precision)
    device = accelerator.local_process_index
    os.makedirs(args.ckpt_dir, exist_ok=True)
    args.logger = Logger(os.path.join(args.ckpt_dir, "training.log"), accelerator=accelerator)
    if config.rand_seed is not None:
        set_seed(config.rand_seed + device)

    args.logger.info(f"datasets: load_all={config.load_all}, compile={config.compile}.")
    args.logger.info("argparser:")
    for key, value in vars(args).items():
        if key != 'logger':
            args.logger.info(f"  {key}: {value}")
    args.logger.info(accelerator.state)
    args.logger.info(f'backbone: {config.bb}, freeze_bb: {config.freeze_bb}.')
    args.logger.info(f'global_batch_size: {config.global_batch_size}, per_gpu_bs: {per_gpu_bs}, num_gpus: {num_gpus}.')

    if accelerator.is_main_process:
        tb_writer = SummaryWriter(log_dir=os.path.join(args.ckpt_dir, f"tb_logs_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"))
    else:
        # Unresolved as of torch 2.9.1; it comes from 1x1 convs in ASPP, inward_ref, etc.
        warnings.filterwarnings("ignore", message="Grad strides do not match bucket view strides", category=UserWarning)
        tb_writer = None

    train_loader = init_data_loaders(accelerator)
    model, optimizer, lr_scheduler = init_models_optimizers(train_loader, args, device)
    train_loader, model, optimizer, lr_scheduler = accelerator.prepare(train_loader, model, optimizer, lr_scheduler)
    trainer = Trainer(
        train_loader, model, optimizer, lr_scheduler,
        accelerator=accelerator,
        args=args,
        tb_writer=tb_writer,
    )
    if config.profile_training:
        enable_profiling(trainer, accelerator, args.logger)

    for epoch in range(config.epoch_st, args.epochs+1):
        trainer.train_epoch(epoch)
        if epoch >= args.epochs - config.save_last and epoch % config.save_step == 0:
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                state_dict = trainer.model.state_dict()
                dtype_map = {'bf16': torch.bfloat16, 'fp16': torch.float16}
                save_dtype = dtype_map.get(config.mixed_precision)
                if save_dtype is not None:
                    state_dict = {k: v.to(save_dtype) if v.is_floating_point() else v for k, v in state_dict.items()}
                torch.save(state_dict, os.path.join(args.ckpt_dir, f'epoch_{epoch}.pth'))
                del state_dict  # the bf16 copy would otherwise stay on the GPU until the next save
        if sum(config.refine_last_dict_scales.values()) > 0 and epoch == args.epochs - config.refined_last_epochs and epoch < args.epochs:
            trainer.pix_loss.adapt_losses_for_refined_training(refine_last_dict_scales=config.refine_last_dict_scales)
            args.logger.info(f'Refined training activated at epoch {epoch}. Loss weights: {trainer.pix_loss.lambdas_pix_last}')

    if accelerator.is_main_process and tb_writer:
        tb_writer.close()
    accelerator.end_training()


if __name__ == '__main__':
    main()
