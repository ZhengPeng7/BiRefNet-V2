import torch

from losses.loss import PixLoss
from losses.cls import ClsLoss
from utils import AverageMeter
from configs.config import config


class Trainer:
    def __init__(
        self, train_loader, model, optimizer, lr_scheduler, accelerator, args, tb_writer=None,
    ):
        self.train_loader, self.model, self.optimizer, self.lr_scheduler = train_loader, model, optimizer, lr_scheduler
        self.accelerator = accelerator
        self.args = args
        self.tb_writer = tb_writer

        # Unwrap so we can reach the OR strategy after accelerator.prepare() wraps the model.
        self.or_module = accelerator.unwrap_model(model).decoder.or_module

        self.pix_loss = PixLoss()
        self.cls_loss = ClsLoss()
        self.loss_log = AverageMeter()

    def _train_batch(self, batch):
        loss_dict = {}
        inputs, gts, class_labels = batch[:3]

        self.optimizer.zero_grad()
        scaled_preds, class_preds_lst, bb_feat, or_auxes = self.model(inputs, gts=gts)

        loss_out_ref = None
        if self.or_module is not None:
            loss_out_ref, loss_out_ref_dict = self.or_module.compute_loss(or_auxes)
            loss_dict['out_ref'] = loss_out_ref.item()
            self._out_ref_sub_losses = loss_out_ref_dict

        if None in class_preds_lst:
            loss_cls = 0.
        else:
            loss_cls = self.cls_loss(class_preds_lst, class_labels)
            loss_dict['cls'] = loss_cls.item()

        loss_pix, loss_dict_pix = self.pix_loss(scaled_preds, torch.clamp(gts, 0, 1), pix_loss_lambda=1.0, bb_feat=bb_feat)
        loss_dict.update(loss_dict_pix)
        # Key prefixed with '0' on purpose: sorts this aggregate first in the TensorBoard scalar list.
        loss_dict['0verall_loss_pix'] = loss_pix.item()
        loss = loss_pix + loss_cls
        if loss_out_ref is not None:
            loss = loss + loss_out_ref

        self.loss_log.update(loss.item(), inputs.size(0))
        self.accelerator.backward(loss)
        grad_clip = getattr(config, 'grad_clip_norm', 0)
        if grad_clip > 0:
            self._grad_norm = self.accelerator.clip_grad_norm_(self.model.parameters(), max_norm=grad_clip)
        self.optimizer.step()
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
            # Progressive unfreeze (v3): gate the bb group LR to 0 until epoch K (DDP-safe; the
            # scheduler rewrites all group LRs each step, so override AFTER step). Default K=1 → skip.
            if config.unfreeze_bb_start_epoch > 1 and epoch < config.unfreeze_bb_start_epoch:
                for g in self.optimizer.param_groups[1:]:
                    g['lr'] = 0.0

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
