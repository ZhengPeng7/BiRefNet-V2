import os
import warnings
import datetime
import argparse
import torch
from torch.utils.tensorboard import SummaryWriter

from engine import get_accelerator, init_data_loaders, init_models_optimizers, Trainer
from utils import Logger, set_seed, pytorch_version_tuple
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
    parser.add_argument('--resume', default=None, type=str, help='The path to latest checkpoint.')
    parser.add_argument('--epochs', default=120, type=int, help='The number of training epochs.')
    parser.add_argument('--ckpt_dir', default='ckpts/tmp', help='The folder to save ckpts and logs.')
    args = parser.parse_args()
    args.warmup_epochs = max(5, int(args.epochs * 0.05))

    accelerator = get_accelerator(mixed_precision=config.mixed_precision)
    device = accelerator.local_process_index
    os.makedirs(args.ckpt_dir, exist_ok=True)
    args.logger = Logger(os.path.join(args.ckpt_dir, "training.log"), accelerator=accelerator)
    if config.rand_seed is not None:
        set_seed(config.rand_seed + device)

    args.logger.info("datasets: load_all={}, compile={}.".format(config.load_all, config.compile))
    args.logger.info("argparser:")
    for key, value in vars(args).items():
        if key != 'logger':
            args.logger.info(f"  {key}: {value}")
    args.logger.info(accelerator.state)
    args.logger.info(f'backbone: {config.bb}, freeze_bb: {config.freeze_bb}, batch size: {config.batch_size}.')

    if accelerator.is_main_process:
        tb_writer = SummaryWriter(log_dir=os.path.join(args.ckpt_dir, f"tb_logs_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"))
    else:
        # Have tried all methods but still unable to solve it by torch 2.9.1. Problems exist in 1x1 convs in ASPP, inward_ref, etc.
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

    for epoch in range(config.epoch_st, args.epochs+1):
        if epoch > 30 and 0:
            break  # for debug only
        train_loss = trainer.train_epoch(epoch)
        # Save checkpoint
        if epoch >= args.epochs - config.save_last and epoch % config.save_step == 0:
            state_dict = trainer.model.state_dict()
            torch.save(state_dict, os.path.join(args.ckpt_dir, 'epoch_{}.pth'.format(epoch)))
        # Adapt loss weights for refined training
        if sum(config.refine_last_dict_scales.values()) > 0 and epoch == args.epochs - config.refined_last_epochs and epoch < args.epochs:
            trainer.pix_loss.adapt_losses_for_refined_training(refine_last_dict_scales=config.refine_last_dict_scales)
            args.logger.info(f'Refined training activated at epoch {epoch}. Loss weights: {trainer.pix_loss.lambdas_pix_last}')

    if accelerator.is_main_process and tb_writer:
        tb_writer.close()
    accelerator.end_training()


if __name__ == '__main__':
    main()
