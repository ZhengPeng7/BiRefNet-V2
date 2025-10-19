import torch
import torch.nn as nn
from geomloss import SamplesLoss
import kornia


class OTBoundaryLoss(nn.Module):
    """
    Optimal Transport Boundary Loss for high-precision boundary segmentation.
    Uses Sinkhorn divergence to measure the Wasserstein distance between 
    predicted and ground truth boundary distributions.
    
    Features:
    - Adaptive sampling to handle large images
    - Robust to empty boundaries
    - Memory efficient
    """
    def __init__(self, epsilon: float = 0.01, scaling: float = 0.8, blur: float = 0.05, 
                 max_samples: int = 2 ** 12):
        super().__init__()
        self.ot_loss = SamplesLoss(
            loss="sinkhorn",
            p=2,  # Wasserstein-2 distance
            blur=blur,
            scaling=scaling,
        )
        self.max_samples = max_samples
        
    def _get_boundary_distributions(self, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Extract boundary distributions using multi-scale edge detection.
        
        Args:
            masks: (B, 1, H, W) probability masks
            
        Returns:
            coords: (B, N, 2) sampled boundary coordinates
            weights: (B, N) normalized boundary weights
        """
        B, _, H, W = masks.shape
        device = masks.device
        
        # 1. Multi-scale boundary detection for better precision
        # Sobel filter captures first-order edges
        boundary_sobel = kornia.filters.sobel(masks.float())  # (B, 1, H, W)
        
        # Laplacian captures second-order edges (finer details)
        boundary_laplacian = kornia.filters.laplacian(masks.float(), kernel_size=3)  # (B, 1, H, W)
        boundary_laplacian = torch.abs(boundary_laplacian)
        
        # Combine multi-scale boundaries (weighted towards Sobel for stability)
        boundary_probs = 0.7 * boundary_sobel + 0.3 * boundary_laplacian  # (B, 1, H, W)
        
        # 2. Flatten and prepare weights
        weights = boundary_probs.view(B, -1)  # (B, H*W)
        
        # Add small epsilon to avoid numerical issues
        weights = weights + 1e-8
        
        # 3. Create coordinate grid
        grid_y, grid_x = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing='ij'
        )
        # Normalize coordinates to [0, 1] for better numerical stability
        coords = torch.stack([grid_y / H, grid_x / W], dim=-1).view(-1, 2)  # (H*W, 2)
        
        # 4. Adaptive sampling if necessary
        num_points = H * W
        if num_points > self.max_samples:
            # Importance sampling based on boundary strength
            sample_probs = weights / weights.sum(dim=1, keepdim=True)  # (B, H*W)
            
            sampled_coords = []
            sampled_weights = []
            
            for b in range(B):
                try:
                    # Multinomial sampling without replacement
                    indices = torch.multinomial(
                        sample_probs[b], 
                        num_samples=min(self.max_samples, num_points), 
                        replacement=False
                    )
                except RuntimeError:
                    # Fallback: uniform sampling if multinomial fails
                    indices = torch.randperm(num_points, device=device)[:self.max_samples]
                
                sampled_coords.append(coords[indices])  # (max_samples, 2)
                sampled_weights.append(weights[b, indices])  # (max_samples,)
            
            coords = torch.stack(sampled_coords, dim=0)  # (B, max_samples, 2)
            weights = torch.stack(sampled_weights, dim=0)  # (B, max_samples)
        else:
            # Expand coords to batch dimension
            coords = coords.unsqueeze(0).expand(B, -1, -1)  # (B, H*W, 2)
        
        # 5. Normalize weights to form probability distributions
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-8)  # (B, N)
        
        return coords, weights
    
    def forward(self, preds: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # Extract boundary distributions
        pred_coords, pred_weights = self._get_boundary_distributions(preds)
        label_coords, label_weights = self._get_boundary_distributions(labels)
        
        # Check for valid boundaries
        valid_pred = pred_weights.sum(dim=1) > 1e-6
        valid_label = label_weights.sum(dim=1) > 1e-6
        valid_samples = valid_pred & valid_label
        
        if not valid_samples.any():
            # No valid boundaries, return zero loss
            return torch.tensor(0., device=preds.device, requires_grad=True)
        
        # Compute Sinkhorn divergence only for valid samples
        if valid_samples.all():
            loss = self.ot_loss(pred_weights, pred_coords, label_weights, label_coords)
        else:
            loss = self.ot_loss(
                pred_weights[valid_samples], pred_coords[valid_samples],
                label_weights[valid_samples], label_coords[valid_samples]
            )
        
        return loss.mean()
