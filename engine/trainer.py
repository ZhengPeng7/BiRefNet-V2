import torch
import torch.nn.functional as F

from losses.loss import PixLoss, CompositeLoss
from losses.cls import ClsLoss
from utils import AverageMeter
from configs.config import config


class Trainer:
    def __init__(
        self, train_loader, model, optimizer, lr_scheduler, accelerator, args, tb_writer=None, ema_model=None,
    ):
        self.train_loader, self.model, self.optimizer, self.lr_scheduler = train_loader, model, optimizer, lr_scheduler
        self.ema_model = ema_model
        self.accelerator = accelerator
        self.args = args
        self.tb_writer = tb_writer
        if config.out_ref:
            self.criterion_out_ref = CompositeLoss({'mae': 0.0, 'iou': 0.0, 'bce': 1.0, 'dice': 0.0, 'focal': 0.0,})

        self.pix_loss = PixLoss()
        self.cls_loss = ClsLoss()
        self.loss_log = AverageMeter()

    def _train_batch(self, batch):
        loss_dict = {}
        inputs, gts, class_labels = batch

        self.optimizer.zero_grad()
        scaled_preds, class_preds_lst = self.model(
            inputs,
            gts=gts if isinstance(config.out_ref_type, str) and config.out_ref_type.startswith('gt_') else None,
            out_ref_type=config.out_ref_type
        )
        if config.out_ref:
            (outs_out_ref_preds, outs_out_ref_labels), scaled_preds = scaled_preds
            loss_out_ref = 0
            loss_out_ref_dict = {}
            for p, gt in zip(outs_out_ref_preds, outs_out_ref_labels):
                if p.shape[-2:] != gt.shape[-2:]:
                    p = F.interpolate(p, size=gt.shape[2:], mode='bilinear', align_corners=True)
                _loss, _dict = self.criterion_out_ref(p, gt)
                loss_out_ref += _loss
                for k, v in _dict.items():
                    loss_out_ref_dict[k] = loss_out_ref_dict.get(k, 0.) + v
            loss_dict['out_ref'] = loss_out_ref.item()
            self._out_ref_sub_losses = loss_out_ref_dict

        if None in class_preds_lst:
            loss_cls = 0.
        else:
            loss_cls = self.cls_loss(class_preds_lst, class_labels)
            loss_dict['cls'] = loss_cls.item()

        loss_pix, loss_dict_pix = self.pix_loss(scaled_preds, torch.clamp(gts, 0, 1), pix_loss_lambda=1.0)
        loss_dict.update(loss_dict_pix)
        loss_dict['0verall_loss_pix'] = loss_pix.item()
        loss = loss_pix + loss_cls
        if config.out_ref:
            loss += loss_out_ref

        self.loss_log.update(loss.item(), inputs.size(0))
        loss = loss / self.accelerator.gradient_accumulation_steps
        self.accelerator.backward(loss)
        grad_clip = getattr(config, 'grad_clip_norm', 0)
        if grad_clip > 0:
            self._grad_norm = self.accelerator.clip_grad_norm_(self.model.parameters(), max_norm=grad_clip)
        self.optimizer.step()
        if self.ema_model is not None:
            self.ema_model.update_parameters(self.model)
        return loss_dict

    def train_epoch(self, epoch):
        self.model.train()
        self.loss_log.reset()

        for batch_idx, batch in enumerate(self.train_loader):
            loss_dict = self._train_batch(batch)

            current_step = epoch * len(self.train_loader) + batch_idx
            self.pix_loss.step(current_step, self.args.epochs * len(self.train_loader))

            if self.accelerator.is_main_process and self.tb_writer:
                self.tb_writer.add_scalar('Hyper-Params/lr', self.optimizer.param_groups[0]['lr'], current_step)
            self.lr_scheduler.step()

            if (epoch < 2 and batch_idx < 100 and batch_idx % 20 == 0) or batch_idx % max(100, len(self.train_loader) / 100 // 100 * 100) == 0:
                info_progress = f'Epoch[{epoch}/{self.args.epochs}] Iter[{batch_idx}/{len(self.train_loader)}].'
                info_loss = 'Training Losses:'
                for loss_name, loss_value in loss_dict.items():
                    info_loss += f' {loss_name}: {loss_value:.4g} |'
                    if self.accelerator.is_main_process and self.tb_writer:
                        self.tb_writer.add_scalar(f'Loss/{loss_name}', loss_value, current_step)
                if self.accelerator.is_main_process and self.tb_writer and hasattr(self, '_out_ref_sub_losses'):
                    for sub_name, sub_value in self._out_ref_sub_losses.items():
                        self.tb_writer.add_scalar(f'OutRef/{sub_name}', sub_value, current_step)
                if self.accelerator.is_main_process and self.tb_writer and hasattr(self, '_grad_norm'):
                    self.tb_writer.add_scalar('Grad/grad_norm', self._grad_norm, current_step)
                self.args.logger.info(' '.join((info_progress, info_loss)))
        info_loss = f'@==Final== Epoch[{epoch}/{self.args.epochs}]  Training Loss: {self.loss_log.avg:.5g}  '
        self.args.logger.info(info_loss)
        return self.loss_log.avg
