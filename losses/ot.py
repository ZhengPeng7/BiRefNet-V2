import torch
import torch.nn as nn
import torch.nn.functional as F
from geomloss import SamplesLoss
import kornia


class OTBoundaryLoss(nn.Module):
    """
    Optimal Transport Boundary Loss (Tuned for High-Res DIS Tasks).

    Context:
    Designed for BiRefNet V2 on 1024x1024 images with complex, thin structures
    (Dichotomous Image Segmentation).

    Key Adjustments for DIS:
    1. High Precision: Operates on full resolution coordinates.
    2. Dense Sampling: Default max_samples increased to 4096 to capture complex perimeters.
    3. Low Blur: Reduced blur to enforce tight pixel-level alignment.
    """
    def __init__(self, scaling: float = 0.5, blur: float = 0.01,
                 max_samples: int = 4096, sampling_ratio: float = 0.8):
        """
        Args:
            scaling (float): Scaling parameter for GeomLoss.
            blur (float): Blur parameter. Controls the entropy regularization strength.
                          For DIS (thin structures), use small values (0.005 - 0.02)
                          to penalize small misalignments strictly.
            max_samples (int): Max points to sample.
                               For 1024x1024 DIS images, complex objects (mesh/trees)
                               have massive perimeters. Use >= 4096.
            sampling_ratio (float): Ratio of Top-K sampling.
                                    0.8 means 80% of points focus on strongest edges.
                                    This is critical for DIS to preserve thin connected components.
        """
        super().__init__()
        # Loss="sinkhorn" approximates Wasserstein distance.
        # p=1 (Manhattan) is often better for grid-aligned pixel shifts than p=2.
        self.ot_loss = SamplesLoss(
            loss="sinkhorn",
            p=1,
            blur=blur,
            scaling=scaling,
        )
        self.max_samples = max_samples
        self.sampling_ratio = sampling_ratio

        # Cache for coordinate grids: { (H, W): coords_tensor }
        self.coords_cache = {}

    def _get_grid(self, shape, device):
        """Generates and caches normalized coordinate grid."""
        H, W = shape
        key = (H, W)

        if key not in self.coords_cache:
            grid_y, grid_x = torch.meshgrid(
                torch.arange(H, device=device, dtype=torch.float32),
                torch.arange(W, device=device, dtype=torch.float32),
                indexing='ij'
            )
            # Normalize to [0, 1]
            coords = torch.stack([grid_y / H, grid_x / W], dim=-1).view(-1, 2) # (H*W, 2)
            self.coords_cache[key] = coords

        return self.coords_cache[key]

    def _get_boundary_distributions(self, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Extracts boundary points and weights from masks.
        """
        B, _, H, W = masks.shape
        device = masks.device
        num_points = H * W

        # 1. Robust Boundary Detection
        masks_f = masks.float()

        # Combine Sobel (structure) and Laplacian (fine details)
        # For DIS, Laplacian is valuable for detecting 1-pixel lines.
        boundary_sobel = kornia.filters.sobel(masks_f)
        boundary_laplacian = torch.abs(kornia.filters.laplacian(masks_f, kernel_size=3))

        # Weighted combination:
        # slightly increase Laplacian weight for fine details compared to standard seg
        boundary_probs = 0.5 * boundary_sobel + 0.5 * boundary_laplacian

        # Flatten weights: (B, H*W)
        weights = boundary_probs.view(B, -1)

        # Get cached coordinates: (H*W, 2)
        coords = self._get_grid((H, W), device)

        # 2. Adaptive Sampling Strategy
        if num_points > self.max_samples:
            n_topk = int(self.max_samples * self.sampling_ratio)
            n_stoch = self.max_samples - n_topk

            sampled_coords_list = []
            sampled_weights_list = []

            for b in range(B):
                w_b = weights[b] # (H*W,)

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

            coords = torch.stack(sampled_coords_list, dim=0)   # (B, max_samples, 2)
            weights = torch.stack(sampled_weights_list, dim=0) # (B, max_samples)

        else:
            coords = coords.unsqueeze(0).expand(B, -1, -1)

        # 3. Normalize weights
        weight_sums = weights.sum(dim=1, keepdim=True) + 1e-8
        weights = weights / weight_sums

        return coords, weights

    def forward(self, preds: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            preds: (B, 1, H, W) Logits or Probabilities.
            labels: (B, 1, H, W) Ground Truth (0/1).
        """
        # 1. Input Validation
        if preds.min() < 0 or preds.max() > 1.1:
             preds = torch.sigmoid(preds)

        # 2. Extract Distributions
        pred_coords, pred_weights = self._get_boundary_distributions(preds)
        label_coords, label_weights = self._get_boundary_distributions(labels)

        # 3. Compute Loss
        loss = self.ot_loss(pred_weights, pred_coords, label_weights, label_coords)

        return loss.mean()
