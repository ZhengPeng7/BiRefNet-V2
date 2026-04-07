class ConfigLoss:
    def __init__(self, base) -> None:
        # Uniqueness of category constraint: penalize semantically inconsistent foreground
        self.uniq_of_categ_const = [None, 'pixel_affinity'][1]

        # Loss weights for pixel-level losses
        if base.task not in ['Matting']:
            self.lambdas_pix_last = {
                # Keep all losses at the same quantity scale.
                'bce': 30 * 1,
                'iou': 4 * 1,
                'ssim': 400 * 1,
                'bc': 15 * 0,
                'ot': 300 * 0,
                'uniq_of_categ_const': 7 * bool(self.uniq_of_categ_const),

                'iou_patch': 0.5 * 0,
                'mae': 30 * 0,
                'mse': 30 * 0,
                'reg': 100 * 0,
                'cnt': 5 * 0,
                'structure': 5 * 0,
            }
        else:
            self.lambdas_pix_last = {
                'bce': 30 * 1,
                'ssim': 10 * 1,
                'iou': 0.5 * 0,
                'bc': 15 * 0,
                'ot': 300 * 0,
                'uniq_of_categ_const': 7 * bool(self.uniq_of_categ_const),

                'iou_patch': 0.5 * 0,
                'mae': 100 * 1,
                'mse': 30 * 0,
                'reg': 100 * 0,
                'cnt': 5 * 0,
                'structure': 5 * 0,
            }

        # Loss weights for classification losses
        self.lambdas_cls = {
            'ce': 5.0
        }

        # OT Loss Configuration
        self.ot_config = {
            'variant': ['boundary', 'region', 'hybrid'][0],

            'enhanced_boundary': True,
            'boundary_mode': ['sobel_laplacian', 'morphological', 'adaptive'][2],
            'boundary_kernel_sizes': [3, 5, 7],

            'multi_scale': False,
            'multi_scale_weights': [0.5, 0.75, 1.0],

            # Blur annealing (always enabled via step())
            'min_blur': 0.01,
            'max_blur': 0.05,

            'max_samples': 4096,
            'sampling_ratio': 0.8,

            # Hybrid-specific
            'hybrid_transition_ratio': 0.5,
            'hybrid_alpha_start': 0.3,
            'hybrid_alpha_end': 0.7,

            # Region-specific
            'region_edge_weight': 5.0,
            'region_edge_mode': ['sobel', 'morphological'][0],  # 'morphological' for wider edges
            'region_edge_kernel_size': 7,  # kernel size for morphological mode
        }
