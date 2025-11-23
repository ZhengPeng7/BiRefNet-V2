import torch
import torch.nn as nn

from losses.loss import PixLoss
from losses.cls import ClsLoss
from utils import AverageMeter, enable_profiling
from configs.config import config



class Trainer:
    def __init__(
        self, train_loader, model, optimizer, lr_scheduler, accelerator, args, tb_writer=None,
    ):
        self.train_loader, self.model, self.optimizer, self.lr_scheduler = train_loader, model, optimizer, lr_scheduler
        self.accelerator = accelerator
        self.args = args
        self.tb_writer = tb_writer
        if config.out_ref:
            self.criterion_gdt = nn.BCELoss()

        # Losses
        self.pix_loss = PixLoss()
        self.cls_loss = ClsLoss()

        # Others
        self.loss_log = AverageMeter()
        # enable_profiling(self, accelerator, args.logger, report_interval=100)

    def _train_batch(self, batch):
        loss_dict = {}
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
            loss_dict['gdt'] = loss_gdt.item()
        if None in class_preds_lst:
            loss_cls = 0.
        else:
            loss_cls = self.cls_loss(class_preds_lst, class_labels)
            loss_dict['cls'] = loss_cls.item()

        # Loss
        loss_pix, loss_dict_pix = self.pix_loss(scaled_preds, torch.clamp(gts, 0, 1), pix_loss_lambda=1.0)
        loss_dict.update(loss_dict_pix)
        loss_dict['0verall_loss_pix'] = loss_pix.item()
        # since there may be several losses for sal, the lambdas for them (lambdas_pix) are inside the loss.py
        loss = loss_pix + loss_cls
        if config.out_ref:
            loss = loss + loss_gdt * 1.0

        self.loss_log.update(loss.item(), inputs.size(0))
        loss = loss / self.accelerator.gradient_accumulation_steps
        self.accelerator.backward(loss)
        self.optimizer.step()
        return loss_dict

    def train_epoch(self, epoch):
        self.model.train()
        self.loss_log.reset()

        for batch_idx, batch in enumerate(self.train_loader):
            loss_dict = self._train_batch(batch)

            current_step = epoch * len(self.train_loader) + batch_idx
            self.pix_loss.step(current_step, self.args.epochs * len(self.train_loader))

            # Logger
            if self.accelerator.is_main_process and self.tb_writer:
                self.tb_writer.add_scalar('Hyper-Params/lr', self.optimizer.param_groups[0]['lr'], current_step)
                # if self.pix_loss.criterions_last.get('ot', 0):
                #     self.tb_writer.add_scalar('Hyper-Params/ot_blur', self.pix_loss.criterions_last['ot'].current_blur, current_step)
            self.lr_scheduler.step()

            if (epoch < 2 and batch_idx < 100 and batch_idx % 20 == 0) or batch_idx % max(100, len(self.train_loader) / 100 // 100 * 100) == 0:
                info_progress = f'Epoch[{epoch}/{self.args.epochs}] Iter[{batch_idx}/{len(self.train_loader)}].'
                info_loss = 'Training Losses:'
                for loss_name, loss_value in loss_dict.items():
                    info_loss += f' {loss_name}: {loss_value:.4g} |'
                    if self.accelerator.is_main_process and self.tb_writer:
                        self.tb_writer.add_scalar(f'Loss/{loss_name}', loss_value, current_step)
                self.args.logger.info(' '.join((info_progress, info_loss)))
        info_loss = f'@==Final== Epoch[{epoch}/{self.args.epochs}]  Training Loss: {self.loss_log.avg:.5g}  '
        self.args.logger.info(info_loss)
        return self.loss_log.avg
