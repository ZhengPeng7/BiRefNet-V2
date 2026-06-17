import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage


class SCFLoss(nn.Module):
    """Semantically Consistent Foreground (SCF) loss.

    Penalizes a predicted mask whose FG/BG partition disagrees with the
    DINOv3 feature-space clustering on the same image.

    Variants (with m = downsampled sigmoid mask, f = L2-normalized backbone
    features, d_ij = 1 - cos(f_i, f_j)):
      - 'legacy':    Σ m_i m_j d_ij² / Σ m_i m_j d_ij   (historical, tail-biased;
                                                         retained for reproducibility)
      - 'laplacian': Σ W_ij (m_i - m_j)² / Σ W_ij,
                     W_ij = relu(cos(f_i, f_j) - τ)^p   (symmetric)
      - 'proto':     Σ m_i relu(τ - cos(f_i, p)) / Σ m_i,  p = normalize(Σ m_i f_i / Σ m_i)
                     directional anti-leak vs the soft FG prototype (O(N); only penalizes
                     FG pixels dissimilar to the prototype — never pulls BG up or smooths
                     across boundaries, unlike 'laplacian')
      - 'multicomp': connected-component anti-leak. Splits the predicted FG into spatial
                     connected components, takes the largest as anchor, and penalizes pixels
                     in OTHER components by their dissimilarity to the anchor prototype:
                     Σ_{i∉anchor} m_i relu(τ - cos(f_i, p_anchor)) / Σ_{i∉anchor} m_i.
                     Targets the (rare but cos-separable) semantic "island" leak — a spatially
                     separate wrong object — WITHOUT penalizing connected diverse FG parts
                     (proto's recall failure). Offline DIS-VD: island leak AUC 0.644 vs FG.

    bb_feat is detached — the loss only shapes the mask.
    """

    def __init__(self, variant='laplacian', sim_threshold=0.3, sim_power=1, downsample_size=64):
        super().__init__()
        assert variant in ('legacy', 'laplacian', 'proto', 'multicomp'), f'unknown SCF variant: {variant}'
        self.variant = variant
        self.sim_threshold = sim_threshold
        self.sim_power = sim_power
        self.downsample_size = downsample_size

    def forward(self, pred_mask, bb_feat):
        """
        Args:
            pred_mask: (B, 1, H, W) sigmoid-activated predicted mask
            bb_feat:   (B, C, Hf, Wf) backbone features (will be detached)

        Implementation note: Each variant uses an algebraic identity that avoids
        materializing a second (B, N, N) tensor (diff_sq / fg_pairs / hard_weight),
        saving ~B*N²*sizeof(dtype) of peak memory. In the real training path the
        inputs are FP32 (Accelerator casts model outputs back to fp32), so the whole
        computation runs in FP32 and matches the original pairwise form to ~1e-9.
        The .float() promotions on the (B, N) reductions are a cheap defensive guard
        keeping the sums/subtractions in FP32 even if the loss is ever called on bf16
        inputs directly. The loss scalar is returned in FP32 (not cast to the mask
        dtype) — identical to the original — so it never quantizes onto the bf16 grid.
        """
        bb_feat = bb_feat.detach()
        ds = self.downsample_size

        feat_ds = F.interpolate(bb_feat, size=(ds, ds), mode='bilinear', align_corners=True)
        mask_ds = F.interpolate(pred_mask, size=(ds, ds), mode='bilinear', align_corners=True)

        B, C, H, W = feat_ds.shape
        N = H * W

        feat_flat = F.normalize(feat_ds, dim=1).reshape(B, C, N)      # (B, C, N)
        eps = 1e-6

        if self.variant == 'proto':
            # Directional anti-leak (O(N), no N×N matrix): penalize pixels you call FG
            # (high m) whose feature is far from the soft FG prototype. Only punishes
            # leak — never pulls BG up or smooths across boundaries (unlike 'laplacian').
            f = feat_flat.float()                                          # (B, C, N) unit-norm
            m = mask_ds.reshape(B, N).float()                             # (B, N) in [0,1]
            proto = F.normalize((f * m.unsqueeze(1)).sum(dim=2)
                                / m.sum(dim=1, keepdim=True).add(eps), dim=1)   # (B, C)
            s = torch.bmm(proto.unsqueeze(1), f).squeeze(1)              # (B, N) cos(f_i, proto)
            leak = (self.sim_threshold - s).clamp(min=0.0)              # relu(τ − s)
            return ((m * leak).sum(dim=1) / m.sum(dim=1).add(eps)).mean()

        if self.variant == 'multicomp':
            # Connected-component anti-leak: penalize spatially-separate FG blobs that are
            # dissimilar to the largest (anchor) component. CC labeling is non-differentiable
            # routing (detached); gradient flows through m on penalized island pixels only.
            f = feat_flat.float()                                        # (B, C, N) unit-norm
            m = mask_ds.reshape(B, N).float()                            # (B, N)
            losses = []
            for b in range(B):
                mb = m[b]
                binar = mb > 0.5                                          # detached (bool)
                if int(binar.sum()) < 4:
                    continue
                lab2d, ncomp = ndimage.label(
                    binar.reshape(H, W).detach().cpu().numpy().astype(np.uint8),
                    structure=np.ones((3, 3)))
                if ncomp <= 1:
                    continue                                             # single blob → nothing to penalize
                lab = torch.from_numpy(lab2d.reshape(-1)).to(mb.device)  # (N,) component ids 1..ncomp
                sizes = torch.bincount(lab[lab > 0], minlength=ncomp + 1)
                anchor = int(sizes.argmax())
                anchor_mask = (lab == anchor)
                proto = F.normalize(
                    (f[b] * anchor_mask.float().unsqueeze(0)).sum(dim=1)
                    / anchor_mask.sum().clamp(min=1), dim=0)            # (C,)
                s = (proto.unsqueeze(0) @ f[b]).squeeze(0)              # (N,) cos(f_i, anchor)
                leak = (self.sim_threshold - s).clamp(min=0.0)
                non_anchor = (binar & (~anchor_mask)).float()
                # normalize by ANCHOR mass (independent of island m) so the loss is linear in
                # island m → direct suppression gradient leak_i/anchor_mass on every dissimilar
                # island pixel (a Σm/Σm_island mean would give 0 grad on a uniform island).
                denom = (mb * anchor_mask.float()).sum().clamp(min=eps)
                losses.append((mb * leak * non_anchor).sum() / denom)
            if losses:
                return torch.stack(losses).mean()
            return (mask_ds * 0.0).sum()                                # no island in batch → 0 (keeps graph)

        cos_sim = torch.bmm(feat_flat.transpose(1, 2), feat_flat)     # (B, N, N)

        # Upcast m to cos_sim dtype so the bmm dtype-matches. In real training
        # bb_feat is fp32 (Accelerator casts model outputs), so cos_sim is fp32 and
        # this upcasts the bf16 mask to fp32; the bmm then runs in fp32.
        m = mask_ds.reshape(B, N).to(cos_sim.dtype)                   # (B, N)

        if self.variant == 'laplacian':
            # Σ W_ij (m_i − m_j)² = 2 (m⊤ D m − m⊤ W m),  D = diag(rowsum W)
            W = (cos_sim - self.sim_threshold).clamp(min=0.0)
            if self.sim_power != 1:
                W = W.pow(self.sim_power)
            D = W.sum(dim=2).float()                                       # (B, N)
            Wm = torch.bmm(W, m.unsqueeze(2)).squeeze(2).float()           # (B, N)
            m_f = m.float()
            num = ((m_f.pow(2)) * D - m_f * Wm).sum(dim=1) * 2              # (B,)
            den = D.sum(dim=1) + eps                                        # (B,)
            return (num / den).mean()

        if self.variant == 'legacy':
            # num = Σ m_i m_j (1 − cos_ij)² = (Σm)² − 2 (m⊤ cos m) + m⊤ (cos²) m
            # den = Σ m_i m_j (1 − cos_ij)  = (Σm)² − (m⊤ cos m)
            cos_sq = cos_sim * cos_sim                                      # (B, N, N) in input dtype
            cm  = torch.bmm(cos_sim, m.unsqueeze(2)).squeeze(2).float()    # (B, N)
            csm = torch.bmm(cos_sq, m.unsqueeze(2)).squeeze(2).float()      # (B, N)
            del cos_sq
            m_f = m.float()
            m_sum_sq = m_f.sum(dim=1).pow(2)                                # (B,)
            m_cos_m = (m_f * cm).sum(dim=1)                                 # (B,)
            m_cs_m = (m_f * csm).sum(dim=1)                                 # (B,)
            num = m_sum_sq - 2 * m_cos_m + m_cs_m
            den = m_sum_sq - m_cos_m + eps
            return (num / den).mean()
