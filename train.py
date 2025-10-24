import os
import datetime
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
pytorch_version_tuple = tuple(map(int, torch.__version__.split('+')[0].split(".")[:3]))
if pytorch_version_tuple >= (2, 5, 0):
    # w/o compile + BF16 + BS 4 + GPUx8 + bb dino_v3_b: 32.5GB -> 26.5GB
    # w/  compile + BF16 + BS 4 + GPUx8 + bb dino_v3_b: 17.8GB -> 17.5GB
    if pytorch_version_tuple < (2, 9, 0):
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    else:
        os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'

from config import Config
from losses.loss import PixLoss
from losses.cls import ClsLoss
from dataset import MyData, custom_collate_fn
from models.birefnetv2 import BiRefNetv2
from utils import Logger, AverageMeter, set_seed, check_state_dict


parser = argparse.ArgumentParser(description='')
parser.add_argument('--resume', default=None, type=str, help='The path to latest checkpoint.')
parser.add_argument('--epochs', default=120, type=int, help='The number of training epochs.')
parser.add_argument('--ckpt_dir', default='ckpts/tmp', help='The folder to save ckpts and logs.')
args = parser.parse_args()

config = Config()

from accelerate import Accelerator, utils
mixed_precision = config.mixed_precision
kwargs_handlers = [
        utils.InitProcessGroupKwargs(backend="nccl", timeout=datetime.timedelta(seconds=3600*10)),
        utils.DistributedDataParallelKwargs(find_unused_parameters=False),
        utils.GradScalerKwargs(backoff_factor=0.5),
]
if mixed_precision == 'fp8':
    kwargs_handlers.append(utils.AORecipeKwargs())
accelerator = Accelerator(
    mixed_precision=mixed_precision,
    gradient_accumulation_steps=1,
    kwargs_handlers=kwargs_handlers,
)
accelerator.print(accelerator.state)
accelerator.print('backbone:', config.bb, ', freeze_bb:', config.freeze_bb)

import warnings
if not accelerator.is_main_process:
    warnings.filterwarnings("ignore", message="Grad strides do not match bucket view strides", category=UserWarning)
    tb_writer = None
else:
    tb_writer = SummaryWriter(log_dir=os.path.join(args.ckpt_dir, f"tb_logs_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"))

device = accelerator.local_process_index

if config.rand_seed:
    set_seed(config.rand_seed + device)

epoch_st = 1
# make dir for ckpt
os.makedirs(args.ckpt_dir, exist_ok=True)

# Init log file
logger = Logger(os.path.join(args.ckpt_dir, "log.txt"), accelerator=accelerator)

if accelerator.is_main_process:
    # logger.info("Model details:"); logger.info(model)
    logger.info("datasets: load_all={}, compile={}.".format(config.load_all, config.compile))
    logger.info("Other hyperparameters:"); logger.info(args)
    print('batch size:', config.batch_size)

warmup_epochs = max(5, int(args.epochs * 0.05))

def prepare_dataloader(dataset: torch.utils.data.Dataset, batch_size: int, is_train=True):
    # Prepare dataloaders
    return torch.utils.data.DataLoader(
        dataset=dataset, batch_size=batch_size, num_workers=min(config.num_workers, batch_size), pin_memory=True,
        shuffle=is_train, sampler=None, drop_last=True, collate_fn=custom_collate_fn if is_train and config.dynamic_size else None,
        prefetch_factor=2, persistent_workers=False,
    )


def init_data_loaders():
    # Prepare datasets
    train_loader = prepare_dataloader(
        MyData(datasets=config.training_set, data_size=None if config.dynamic_size else config.size, is_train=True),
        config.batch_size, is_train=True
    )
    if accelerator.is_main_process:
        print(len(train_loader), "batches of train dataloader {} have been created.".format(config.training_set))
    return train_loader


def init_models_optimizers(train_loader):
    # Init models
    if config.model == 'BiRefNetv2':
        model = BiRefNetv2(bb_pretrained=True and not os.path.isfile(str(args.resume)))
    else:
        print('Undefined model: {}.'.format(config.model))
        return None
    if args.resume:
        if os.path.isfile(args.resume):
            logger.info("=> loading checkpoint '{}'".format(args.resume))
            state_dict = torch.load(args.resume, map_location='cpu', weights_only=True)
            state_dict = check_state_dict(state_dict)
            model.load_state_dict(state_dict)
            global epoch_st
            epoch_st = int(args.resume.rstrip('.pth').split('epoch_')[-1]) + 1
        else:
            logger.info("=> no checkpoint found at '{}'".format(args.resume))
    model = model.to(device)
    if config.compile:
        model = torch.compile(model, mode=['default', 'reduce-overhead', 'max-autotune'][0])
    if config.precisionHigh:
        if pytorch_version_tuple < (2, 9, 0):
            torch.set_float32_matmul_precision('high')
        else:
            torch.backends.cuda.matmul.fp32_precision = "tf32"

    # Setting optimizer
    if config.optimizer == 'AdamW':
        optimizer = optim.AdamW(params=[p for p in model.parameters() if p.requires_grad], lr=config.lr, weight_decay=0.05)
    elif config.optimizer == 'Lion':
        from lion_pytorch import Lion
        optimizer = Lion(params=[p for p in model.parameters() if p.requires_grad], lr=config.lr, weight_decay=0.01, use_triton=True)
    elif config.optimizer == 'Muon':
        # Very bad now.
        # Use torch>=2.9.0 to have Muon in optim or `pip install muon` for muon.MuonWithAuxAdam.
        optimizer = optim.Muon(param_groups=[
            dict(params=[p for name, p in model.named_parameters() if p.ndim >= 2 and 'embed' not in name],
                 use_muon=True, lr=0.02, weight_decay=0.01),
            dict(params=[p for name, p in model.named_parameters() if p.ndim < 2 or 'embed' in name],
                 use_muon=False, lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01),
        ])
    resume_steps = (epoch_st - 1) * len(train_loader)
    total_training_steps = args.epochs * len(train_loader) - resume_steps
    warmup_steps = warmup_epochs * len(train_loader)
    if epoch_st > 1:
        # resume training, skip the warmup steps.
        lr_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_training_steps, eta_min=1e-6)
    else:
        lr_scheduler = optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_steps),
                optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_training_steps - warmup_steps, eta_min=1e-6),
            ],
            milestones=[warmup_steps],
            last_epoch=-1,
        )
    return model, optimizer, lr_scheduler


class Trainer:
    def __init__(
        self, data_loaders, model_opt_lrsch, tb_writer=None,
    ):
        self.model, self.optimizer, self.lr_scheduler = model_opt_lrsch
        self.train_loader = data_loaders
        self.train_loader, self.model, self.optimizer, self.lr_scheduler = accelerator.prepare(self.train_loader, self.model, self.optimizer, self.lr_scheduler)
        self.tb_writer = tb_writer
        if config.out_ref:
            self.criterion_gdt = nn.BCELoss()

        # Setting Losses
        self.pix_loss = PixLoss()
        self.cls_loss = ClsLoss()
        
        # Others
        self.loss_log = AverageMeter()

    def _train_batch(self, batch):
        inputs = batch[0]
        gts = batch[1]
        class_labels = batch[2]
        self.optimizer.zero_grad()
        scaled_preds, class_preds_lst = self.model(inputs)
        if config.out_ref:
            (outs_gdt_pred, outs_gdt_label), scaled_preds = scaled_preds
            for _idx, (_gdt_pred, _gdt_label) in enumerate(zip(outs_gdt_pred, outs_gdt_label)):
                _gdt_pred = nn.functional.interpolate(_gdt_pred, size=_gdt_label.shape[2:], mode='bilinear', align_corners=True).sigmoid()
                _gdt_label = _gdt_label.sigmoid()
                loss_gdt = self.criterion_gdt(_gdt_pred, _gdt_label) if _idx == 0 else self.criterion_gdt(_gdt_pred, _gdt_label) + loss_gdt
            # self.loss_dict['loss_gdt'] = loss_gdt.item()
        if None in class_preds_lst:
            loss_cls = 0.
        else:
            loss_cls = self.cls_loss(class_preds_lst, class_labels)
            self.loss_dict['loss_cls'] = loss_cls.item()

        # Loss
        loss_pix, loss_dict_pix = self.pix_loss(scaled_preds, torch.clamp(gts, 0, 1), pix_loss_lambda=1.0)
        self.loss_dict.update(loss_dict_pix)
        self.loss_dict['loss_pix'] = loss_pix.item()
        # since there may be several losses for sal, the lambdas for them (lambdas_pix) are inside the loss.py
        loss = loss_pix + loss_cls
        if config.out_ref:
            loss = loss + loss_gdt * 1.0

        self.loss_log.update(loss.item(), inputs.size(0))
        loss = loss / accelerator.gradient_accumulation_steps
        accelerator.backward(loss)
        self.optimizer.step()

    def train_epoch(self, epoch):
        self.model.train()
        self.loss_dict = {}
        if epoch > args.epochs + config.finetune_last_epochs:
            if config.task == 'Matting':
                self.pix_loss.lambdas_pix_last['mae'] *= 1
                self.pix_loss.lambdas_pix_last['mse'] *= 0.9
                self.pix_loss.lambdas_pix_last['ssim'] *= 0.9
            else:
                self.pix_loss.lambdas_pix_last['bce'] *= 0
                self.pix_loss.lambdas_pix_last['ssim'] *= 1
                self.pix_loss.lambdas_pix_last['iou'] *= 0.5
                self.pix_loss.lambdas_pix_last['mae'] *= 0.9

        for batch_idx, batch in enumerate(self.train_loader):
            self._train_batch(batch)
            if accelerator.is_main_process and self.tb_writer:
                self.tb_writer.add_scalar('Hyper-Params/lr', self.optimizer.param_groups[0]['lr'], epoch * len(self.train_loader) + batch_idx)
            # self.lr_scheduler.step()
            # Logger
            if (epoch < 2 and batch_idx < 100 and batch_idx % 20 == 0) or batch_idx % max(100, len(self.train_loader) / 100 // 100 * 100) == 0:
                info_progress = f'Epoch[{epoch}/{args.epochs}] Iter[{batch_idx}/{len(self.train_loader)}].'
                info_loss = 'Training Losses:'
                for loss_name, loss_value in self.loss_dict.items():
                    info_loss += f' {loss_name}: {loss_value:.4g} |'
                    if accelerator.is_main_process and self.tb_writer:
                        tb_writer.add_scalar(f'Loss/{loss_name}', loss_value, epoch * len(self.train_loader) + batch_idx)
                logger.info(' '.join((info_progress, info_loss)))
        info_loss = f'@==Final== Epoch[{epoch}/{args.epochs}]  Training Loss: {self.loss_log.avg:.5g}  '
        logger.info(info_loss)
        return self.loss_log.avg


def main():

    train_loader = init_data_loaders()
    model, optimizer, lr_scheduler = init_models_optimizers(train_loader)
    trainer = Trainer(
        data_loaders=train_loader,
        model_opt_lrsch=(model, optimizer, lr_scheduler),
        tb_writer=tb_writer,
    )

    for epoch in range(epoch_st, args.epochs+1):
        train_loss = trainer.train_epoch(epoch)
        # Save checkpoint
        if epoch >= args.epochs - config.save_last and epoch % config.save_step == 0:
            state_dict = trainer.model.state_dict()
            torch.save(state_dict, os.path.join(args.ckpt_dir, 'epoch_{}.pth'.format(epoch)))

    if accelerator.is_main_process and tb_writer:
        tb_writer.close()
    accelerator.end_training()


if __name__ == '__main__':
    main()
