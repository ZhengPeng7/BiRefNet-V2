import torch
import torch.nn as nn

from losses.loss import PixLoss
from losses.cls import ClsLoss
from utils import AverageMeter
from config import config



class Trainer:
    def __init__(
        self, data_loaders, model_opt_lrsch, accelerator, args, tb_writer=None,
    ):
        self.model, self.optimizer, self.lr_scheduler = model_opt_lrsch
        self.train_loader = data_loaders
        self.train_loader, self.model, self.optimizer, self.lr_scheduler = accelerator.prepare(self.train_loader, self.model, self.optimizer, self.lr_scheduler)
        self.accelerator = accelerator
        self.args = args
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
        loss = loss / self.accelerator.gradient_accumulation_steps
        self.accelerator.backward(loss)
        self.optimizer.step()

    def train_epoch(self, epoch):
        self.model.train()
        self.loss_dict = {}
        if epoch > self.args.epochs + config.finetune_last_epochs:
            self.pix_loss = self.adapt_loss_weights_for_last_epochs(self.pix_loss, task=config.task)

        for batch_idx, batch in enumerate(self.train_loader):
            self._train_batch(batch)
            self.lr_scheduler.step()

            # Logger
            if self.accelerator.is_main_process and self.tb_writer:
                self.tb_writer.add_scalar('Hyper-Params/lr', self.optimizer.param_groups[0]['lr'], epoch * len(self.train_loader) + batch_idx)
            if (epoch < 2 and batch_idx < 100 and batch_idx % 20 == 0) or batch_idx % max(100, len(self.train_loader) / 100 // 100 * 100) == 0:
                info_progress = f'Epoch[{epoch}/{self.args.epochs}] Iter[{batch_idx}/{len(self.train_loader)}].'
                info_loss = 'Training Losses:'
                for loss_name, loss_value in self.loss_dict.items():
                    info_loss += f' {loss_name}: {loss_value:.4g} |'
                    if self.accelerator.is_main_process and self.tb_writer:
                        self.tb_writer.add_scalar(f'Loss/{loss_name}', loss_value, epoch * len(self.train_loader) + batch_idx)
                self.args.logger.info(' '.join((info_progress, info_loss)))
        info_loss = f'@==Final== Epoch[{epoch}/{self.args.epochs}]  Training Loss: {self.loss_log.avg:.5g}  '
        self.args.logger.info(info_loss)
        return self.loss_log.avg

    def adapt_loss_weights_for_last_epochs(self, task='DIS5K'):
        if task == 'Matting':
            self.pix_loss.lambdas_pix_last['mae'] *= 1
            self.pix_loss.lambdas_pix_last['mse'] *= 0.9
            self.pix_loss.lambdas_pix_last['ssim'] *= 0.9
        else:
            self.pix_loss.lambdas_pix_last['bce'] *= 0
            self.pix_loss.lambdas_pix_last['ssim'] *= 1
            self.pix_loss.lambdas_pix_last['iou'] *= 0.5
            self.pix_loss.lambdas_pix_last['mae'] *= 0.9
        return None
