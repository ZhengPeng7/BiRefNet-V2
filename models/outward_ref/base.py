from abc import ABC, abstractmethod
import torch.nn as nn


class BaseOR(nn.Module, ABC):
    """Base class for Outward Reference strategies.

    Lifecycle inside a training forward:
        1. ctx = or.prepare(x, gts, training=True)                          # once per batch
        2. for each of the 3 low-res decoder stages:
               feat, aux = or.forward_stage(i, feat, ms_out, ctx, training) # optional per-stage hook
        3. pred_logit, aux = or.forward_final(pred_logit, ctx, training)    # optional final-pred hook
        4. loss, sub = or.compute_loss(collected_auxes)                     # trainer side

    A strategy may use only forward_stage, only forward_final, or both.
    Unused hooks keep the default no-op (return input unchanged and aux=None).

    Inference: hooks may still run with training=False if the strategy refines
    features/predictions at test time; prepare / compute_loss are skipped.

    Subclasses MUST implement prepare / compute_loss, and at least one of
    forward_stage / forward_final (the other can stay default).
    """

    @abstractmethod
    def prepare(self, x, gts, training):
        """Build supervision context from inputs / GT.

        Returns a dict (consumed by forward_stage / forward_final) or None when inactive.
        """

    def forward_stage(self, stage_idx, feat, ms_out, ctx, training):
        """Per-stage hook on low-res decoder features (stages 0,1,2).

        Default: no-op. Override when the strategy acts on intermediate decoder features.
        Returns (refined_feat, aux_or_None). Collected aux dicts should tag origin='stage'.
        """
        return feat, None

    def forward_final(self, pred_logit, ctx, training, image=None):
        """Final-pred hook on the full-resolution output (p1_out, before sigmoid).

        `image` is the decoder's input image (x_ir, available at train AND inference) — for
        image-guided strategies that snap the boundary to source detail.

        Default: no-op. Override when the strategy acts on the final prediction
        (e.g. flood / enclosure refinement — where the full-resolution output matters).
        Returns (refined_pred_logit, aux_or_None). Collected aux dicts should tag origin='final'.
        """
        return pred_logit, None

    @abstractmethod
    def compute_loss(self, collected_auxes):
        """Aggregate per-stage / final aux outputs into the OR loss.

        collected_auxes is a list of dicts. Each dict carries 'origin' ∈ {'stage', 'final'}
        plus the strategy-specific payload.
        Returns (total_loss, sub_loss_dict).
        """
