import torch
import torch.nn as nn
from geomloss import SamplesLoss
import kornia
import math


class DynamicOTBoundaryLoss(nn.Module):
    """
    Advanced OT Loss with Curriculum Learning (Annealing).
    Supports Per-Step updates for smoother convergence.
    """
    def __init__(
            self,
            min_blur: float = 0.01,       # Final blur value
            max_blur: float = 0.05,        # Initial blur value
            max_samples: int = 2**12,       # Max samples for OT computation
            sampling_ratio: float = 0.8    # Ratio of top-k to stochastic samples
    ):
        super().__init__()
        self.min_blur = min_blur
        self.max_blur = max_blur
        self.max_samples = max_samples
        self.sampling_ratio = sampling_ratio

        self.current_blur = max_blur

        # Initial OT loss function
        self._update_loss_fn()

        self.coords_cache = {}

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
        # Cosine annealing from max_blur to min_blur
        # We map step progress 0 -> 1 to Cosine 0 -> Pi
        if current_step > total_steps:
            current_step = total_steps

        progress = current_step / max(total_steps, 1)
        decay = 0.5 * (1 + math.cos(math.pi * progress))
        new_blur = self.min_blur + (self.max_blur - self.min_blur) * decay

        # Performance Guard:
        # Only re-initialize the heavy OT loss object if blur changes significantly (> 1e-5).
        # This allows calling .step() every iteration without slowdown.
        if abs(new_blur - self.current_blur) > 1e-5:
            # explicitly conversion to float to avoid tensor wrap
            self.current_blur = float(new_blur)
            self._update_loss_fn()

    def _get_grid(self, shape, device):
        H, W = shape
        key = (H, W)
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

        # Ensure input is valid for filters
        masks_f = masks.float()

        # DIS Optimization: 0.5/0.5 Balance
        boundary_sobel = kornia.filters.sobel(masks_f)
        boundary_laplacian = torch.abs(kornia.filters.laplacian(masks_f, kernel_size=5))
        boundary_probs = 0.5 * boundary_sobel + 0.5 * boundary_laplacian

        weights = boundary_probs.view(B, -1)
        coords = self._get_grid((H, W), device)

        # DIS Optimization: Top-K + Random Sampling
        if num_points > self.max_samples:
            n_topk = int(self.max_samples * self.sampling_ratio)
            n_stoch = self.max_samples - n_topk

            sampled_coords_list = []
            sampled_weights_list = []

            for b in range(B):
                w_b = weights[b]

                # --- Strategy A: Deterministic Top-K (Stability) ---
                topk_val, topk_idx = torch.topk(w_b, k=n_topk)

                # --- Strategy B: Stochastic Sampling (Distribution Coverage) ---
                remaining_weights = w_b.clone()
                remaining_weights[topk_idx] = 0

                sum_w = remaining_weights.sum()
                if sum_w > 1e-8:
                    sample_probs = remaining_weights / sum_w
                    try:
                        stoch_idx = torch.multinomial(sample_probs, num_samples=n_stoch, replacement=False)
                    except RuntimeError:
                        stoch_idx = torch.randperm(num_points, device=device)[:n_stoch]
                else:
                    stoch_idx = torch.randperm(num_points, device=device)[:n_stoch]

                combined_idx = torch.cat([topk_idx, stoch_idx])

                sampled_coords_list.append(coords[combined_idx])
                sampled_weights_list.append(weights[b, combined_idx])

            coords = torch.stack(sampled_coords_list, dim=0)
            weights = torch.stack(sampled_weights_list, dim=0)
        else:
            coords = coords.unsqueeze(0).expand(B, -1, -1)

        # Normalize
        weight_sums = weights.sum(dim=1, keepdim=True) + 1e-8
        weights = weights / weight_sums
        return coords, weights

    def forward(self, preds, labels):
        # Input Safety Check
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
                 num_samples: int = 4096):
        super(DynamicOTRegionLoss, self).__init__()
        self.loss_fn = SamplesLoss(
            loss='sinkhorn',
            p=2,
            blur=blur,
            scaling=0.9,
            backend='tensorized'
        )
        self.num_samples = num_samples
        self.edge_weight = edge_weight
        self.coords_cache = {}

    def _get_grid(self, shape, device):
        H, W = shape
        key = (H, W)
        if key not in self.coords_cache:
            y = torch.linspace(0, 1, H, device=device)
            x = torch.linspace(0, 1, W, device=device)
            grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
            coords = torch.stack([grid_y, grid_x], dim=-1).view(-1, 2)
            self.coords_cache[key] = coords
        return self.coords_cache[key]

    def _sample_points(self, pred, target):
        """
        Sample points based on: edges (×edge_weight) + errors + foreground (×0.1).
        """
        B, _, H, W = pred.shape
        device = pred.device
        N = self.num_samples

        target_f = target.float()
        edges = kornia.filters.sobel(target_f) + 1e-6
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
    def __init__(self, transition_ratio=0.5):
        super().__init__()
        self.boundary_loss = DynamicOTBoundaryLoss()
        self.region_loss = DynamicOTRegionLoss()
        self.transition_ratio = transition_ratio
        self.alpha_boundary = 0.3

    def step(self, current_step: int, total_steps: int):
        """Update current step for dynamic weighting."""
        self.current_step = current_step
        self.total_steps = total_steps
        if current_step > total_steps * self.transition_ratio:
            self.alpha_boundary = max(1 - self.alpha_boundary, self.alpha_boundary)

    def forward(self, pred, target):
        loss_boundary = self.boundary_loss(pred, target)
        loss_region = self.region_loss(pred, target)

        return self.alpha_boundary * loss_boundary + (1 - self.alpha_boundary) * loss_region
