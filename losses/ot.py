import torch
import torch.nn as nn
import torch.nn.functional as F
from geomloss import SamplesLoss
import kornia
import math


class BoundaryDetector(nn.Module):
    """
    Multi-mode boundary detection for OT loss.
    Supports: sobel_laplacian, morphological, adaptive
    """
    def __init__(self, mode='sobel_laplacian', kernel_sizes=None):
        super().__init__()
        self.mode = mode
        self.kernel_sizes = kernel_sizes if kernel_sizes is not None else [3, 5, 7]

    def forward(self, masks):
        """
        Args:
            masks: (B, 1, H, W) tensor
        Returns:
            boundary_probs: (B, 1, H, W) boundary probability map
        """
        masks_f = masks.float()

        if self.mode == 'sobel_laplacian':
            boundary_sobel = kornia.filters.sobel(masks_f)
            boundary_laplacian = torch.abs(kornia.filters.laplacian(masks_f, kernel_size=5))
            return 0.5 * boundary_sobel + 0.5 * boundary_laplacian

        elif self.mode == 'morphological':
            kernel_size = max(self.kernel_sizes)
            pad = kernel_size // 2
            dilated = F.max_pool2d(masks_f, kernel_size, stride=1, padding=pad)
            eroded = -F.max_pool2d(-masks_f, kernel_size, stride=1, padding=pad)
            return dilated - eroded

        elif self.mode == 'adaptive':
            boundary_base = kornia.filters.sobel(masks_f)
            weit = 1 + 5 * torch.abs(F.avg_pool2d(masks_f, kernel_size=31, stride=1, padding=15) - masks_f)
            return boundary_base * weit

        return kornia.filters.sobel(masks_f)


class DynamicOTBoundaryLoss(nn.Module):
    """
    Advanced OT Loss with Curriculum Learning (Annealing).
    Supports Per-Step updates for smoother convergence.
    """
    def __init__(
            self,
            min_blur: float = 0.01,
            max_blur: float = 0.05,
            max_samples: int = 2**12,
            sampling_ratio: float = 0.8,
            boundary_mode: str = 'sobel_laplacian',
            boundary_kernel_sizes: list = None,
    ):
        super().__init__()
        self.min_blur = min_blur
        self.max_blur = max_blur
        self.max_samples = max_samples
        self.sampling_ratio = sampling_ratio

        self.current_blur = max_blur
        self._update_loss_fn()

        self.coords_cache = {}

        self.boundary_detector = BoundaryDetector(
            mode=boundary_mode,
            kernel_sizes=boundary_kernel_sizes,
        )

    def _update_loss_fn(self):
        self.ot_loss = SamplesLoss(
            loss="sinkhorn",
            p=1,
            blur=self.current_blur,
            scaling=0.5,
        )

    def step(self, current_step: int, total_steps: int):
        """
        Call this at the start of each training step (iteration).

        Args:
            current_step: Current global step (e.g., epoch * len(loader) + batch_idx)
            total_steps: Total training steps (e.g., total_epochs * len(loader))
        """
        if current_step > total_steps:
            current_step = total_steps

        progress = current_step / max(total_steps, 1)
        decay = 0.5 * (1 + math.cos(math.pi * progress))
        new_blur = self.min_blur + (self.max_blur - self.min_blur) * decay

        if abs(new_blur - self.current_blur) > 1e-5:
            self.current_blur = float(new_blur)
            self._update_loss_fn()

    def _get_grid(self, shape, device):
        H, W = shape
        key = (H, W, device)  # Include device in cache key
        if key not in self.coords_cache:
            grid_y, grid_x = torch.meshgrid(
                torch.arange(H, device=device, dtype=torch.float32),
                torch.arange(W, device=device, dtype=torch.float32),
                indexing='ij'
            )
            coords = torch.stack([grid_y / H, grid_x / W], dim=-1).view(-1, 2)
            self.coords_cache[key] = coords
        return self.coords_cache[key]

    def _get_boundary_distributions(self, masks):
        B, _, H, W = masks.shape
        device = masks.device
        num_points = H * W

        masks_f = masks.float()
        boundary_probs = self.boundary_detector(masks_f)

        weights = boundary_probs.view(B, -1)
        coords = self._get_grid((H, W), device)

        if num_points > self.max_samples:
            n_topk = int(self.max_samples * self.sampling_ratio)
            n_stoch = self.max_samples - n_topk

            sampled_coords_list = []
            sampled_weights_list = []

            for b in range(B):
                w_b = weights[b]

                topk_val, topk_idx = torch.topk(w_b, k=n_topk)

                remaining_weights = w_b.clone()
                remaining_weights[topk_idx] = 0

                sum_w = remaining_weights.sum()
                if sum_w > 1e-8:
                    sample_probs = remaining_weights / sum_w
                    try:
                        stoch_idx = torch.multinomial(sample_probs, num_samples=n_stoch, replacement=False)
                    except RuntimeError:
                        _, sorted_idx = remaining_weights.sort(descending=True)
                        top_candidates = sorted_idx[:min(n_stoch * 4, num_points)]
                        perm = torch.randperm(top_candidates.size(0), device=device)[:n_stoch]
                        stoch_idx = top_candidates[perm]
                else:
                    all_idx = torch.arange(num_points, device=device)
                    mask = torch.ones(num_points, dtype=torch.bool, device=device)
                    mask[topk_idx] = False
                    remaining_idx = all_idx[mask]
                    if remaining_idx.size(0) >= n_stoch:
                        perm = torch.randperm(remaining_idx.size(0), device=device)[:n_stoch]
                        stoch_idx = remaining_idx[perm]
                    else:
                        stoch_idx = torch.randperm(num_points, device=device)[:n_stoch]

                combined_idx = torch.cat([topk_idx, stoch_idx])

                sampled_coords_list.append(coords[combined_idx])
                sampled_weights_list.append(weights[b, combined_idx])

            coords = torch.stack(sampled_coords_list, dim=0)
            weights = torch.stack(sampled_weights_list, dim=0)
        else:
            coords = coords.unsqueeze(0).expand(B, -1, -1)

        weight_sums = weights.sum(dim=1, keepdim=True) + 1e-8
        weights = weights / weight_sums
        return coords.contiguous(), weights.contiguous()

    def forward(self, preds, labels):
        if preds.min() < 0 or preds.max() > 1.1:
             preds = torch.sigmoid(preds)

        pred_coords, pred_weights = self._get_boundary_distributions(preds)
        label_coords, label_weights = self._get_boundary_distributions(labels)

        loss = self.ot_loss(pred_weights, pred_coords, label_weights, label_coords)
        return loss.mean()


class DynamicOTRegionLoss(nn.Module):
    """
    OT Loss for High-Resolution DIS Tasks.
    Uses weighted sampling strategy: edges + errors + foreground.
    """
    def __init__(self,
                 blur: float = 0.005,
                 edge_weight: float = 5.0,
                 num_samples: int = 4096,
                 min_blur: float = 0.001,
                 max_blur: float = None,
                 edge_mode: str = 'sobel',
                 edge_kernel_size: int = 7):
        super(DynamicOTRegionLoss, self).__init__()
        self.blur = blur
        self.min_blur = min_blur
        self.max_blur = max_blur if max_blur is not None else blur
        self.loss_fn = SamplesLoss(
            loss='sinkhorn',
            p=2,
            blur=blur,
            scaling=0.9,
            backend='tensorized'
        )
        self.num_samples = num_samples
        self.edge_weight = edge_weight
        self.edge_mode = edge_mode
        self.edge_kernel_size = edge_kernel_size
        self.coords_cache = {}

    def step(self, current_step: int, total_steps: int):
        """
        Call this at the start of each training step for curriculum learning.
        Anneals blur from max_blur to min_blur using cosine schedule.
        """
        if current_step > total_steps:
            current_step = total_steps

        progress = current_step / max(total_steps, 1)
        decay = 0.5 * (1 + math.cos(math.pi * progress))
        new_blur = self.min_blur + (self.max_blur - self.min_blur) * decay

        if abs(new_blur - self.blur) > 1e-6:
            self.blur = float(new_blur)
            self.loss_fn = SamplesLoss(
                loss='sinkhorn',
                p=2,
                blur=self.blur,
                scaling=0.9,
                backend='tensorized'
            )

    def _get_grid(self, shape, device):
        H, W = shape
        key = (H, W, device)  # Include device in cache key
        if key not in self.coords_cache:
            y = torch.linspace(0, 1, H, device=device)
            x = torch.linspace(0, 1, W, device=device)
            grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
            coords = torch.stack([grid_y, grid_x], dim=-1).view(-1, 2)
            self.coords_cache[key] = coords
        return self.coords_cache[key]

    def _detect_edges(self, target_f):
        """Detect edges based on edge_mode."""
        if self.edge_mode == 'morphological':
            pad = self.edge_kernel_size // 2
            dilated = F.max_pool2d(target_f, self.edge_kernel_size, stride=1, padding=pad)
            eroded = -F.max_pool2d(-target_f, self.edge_kernel_size, stride=1, padding=pad)
            return (dilated - eroded) + 1e-6
        else:  # 'sobel' (default)
            return kornia.filters.sobel(target_f) + 1e-6

    def _sample_points(self, pred, target):
        """
        Sample points based on: edges (xedge_weight) + errors + foreground (x0.1).
        """
        B, _, H, W = pred.shape
        device = pred.device
        N = self.num_samples

        target_f = target.float()
        edges = self._detect_edges(target_f)
        error = torch.abs(pred - target_f)

        weights = edges * self.edge_weight + error + 0.1 * target_f
        weights = weights.view(B, -1)

        probs = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)

        coords_grid = self._get_grid((H, W), device)

        sample_indices = torch.multinomial(probs, num_samples=N, replacement=True)

        sampled_coords = coords_grid[sample_indices]

        pred_flat = pred.view(B, -1)
        target_flat = target.view(B, -1)

        sampled_pred_mass = torch.gather(pred_flat, 1, sample_indices).unsqueeze(-1)
        sampled_target_mass = torch.gather(target_flat, 1, sample_indices).unsqueeze(-1)

        sampled_pred_mass = sampled_pred_mass / (sampled_pred_mass.sum(dim=1, keepdim=True) + 1e-8)
        sampled_target_mass = sampled_target_mass / (sampled_target_mass.sum(dim=1, keepdim=True) + 1e-8)

        return sampled_pred_mass, sampled_coords, sampled_target_mass, sampled_coords

    def forward(self, pred, target):
        pred_weights, pred_coords, target_weights, target_coords = self._sample_points(pred, target)

        loss = self.loss_fn(pred_weights, pred_coords, target_weights, target_coords)
        return loss.mean()


class DynamicHybridOTLoss(nn.Module):
    """
    Hybrid OT Loss combining boundary-focused and region-balanced strategies.
    Dynamic weighting: 30% boundary (early) → 70% boundary (late).
    """
    def __init__(self, transition_ratio=0.5, alpha_start=0.3, alpha_end=0.7):
        super().__init__()
        self.boundary_loss = DynamicOTBoundaryLoss()
        self.region_loss = DynamicOTRegionLoss()
        self.transition_ratio = transition_ratio
        self.alpha_start = alpha_start
        self.alpha_end = alpha_end
        self.alpha_boundary = alpha_start

    def step(self, current_step: int, total_steps: int):
        """Update current step for dynamic weighting and propagate to child losses."""
        self.boundary_loss.step(current_step, total_steps)
        self.region_loss.step(current_step, total_steps)

        progress = current_step / max(total_steps, 1)
        if progress > self.transition_ratio:
            transition_progress = (progress - self.transition_ratio) / (1 - self.transition_ratio)
            self.alpha_boundary = self.alpha_start + (self.alpha_end - self.alpha_start) * transition_progress
        else:
            self.alpha_boundary = self.alpha_start

    def forward(self, pred, target):
        loss_boundary = self.boundary_loss(pred, target)
        loss_region = self.region_loss(pred, target)

        return self.alpha_boundary * loss_boundary + (1 - self.alpha_boundary) * loss_region


class MultiScaleOTLoss(nn.Module):
    """
    Applies OT loss to multiple prediction scales.
    Integrates with BiRefNetv2's multi-scale supervision.
    """
    def __init__(
            self,
            base_ot_loss=None,
            scale_weights: list = None,
    ):
        super().__init__()
        self.scale_weights = scale_weights if scale_weights is not None else [0.5, 0.75, 1.0]
        self.ot_loss = base_ot_loss if base_ot_loss is not None else DynamicOTBoundaryLoss()

    def step(self, current_step: int, total_steps: int):
        """Forward step to base OT loss."""
        if hasattr(self.ot_loss, 'step'):
            self.ot_loss.step(current_step, total_steps)

    def forward(self, preds, labels):
        """
        Args:
            preds: Single prediction or list of predictions at different scales
            labels: Ground truth at original scale
        Returns:
            Weighted sum of OT losses (or single loss if preds is not a list)
        """
        if not isinstance(preds, (list, tuple)):
            return self.ot_loss(preds, labels)

        total_loss = 0.
        num_scales = min(len(preds), len(self.scale_weights))

        for i, pred in enumerate(preds[-num_scales:]):
            weight = self.scale_weights[i]
            if weight > 0:
                if pred.shape[-2:] != labels.shape[-2:]:
                    scaled_labels = F.interpolate(
                        labels, size=pred.shape[-2:],
                        mode='bilinear', align_corners=True
                    )
                else:
                    scaled_labels = labels

                loss = self.ot_loss(pred, scaled_labels)
                total_loss += weight * loss

        return total_loss / sum(self.scale_weights[:num_scales])
