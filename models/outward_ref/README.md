# Outward Reference (OR)

This package implements the OR side of BiRefNet's Bi-Reference design. IR
(`InwardReferenceModule`, in `decoder.py`) injects HR image information **into**
the decoder; OR operates **out of** the decoder — on predictions vs. GT, or on
prediction × original image — to supply complementary supervision / refinement.

## Currently registered strategies

| Index in `out_ref` list | Name | File | Hook |
|------|------|------|------|
| 0 | `None` | — | — (OR disabled; breaks "Bi", ablation only) |
| 1 | `gradient` | `gradient.py` | `forward_stage` (×3) — GT morphological-gradient aux + SE injection (v1-style) |
| 2 | `flood` | `flood.py` | `forward_stage`+`forward_final` — border-seeded reachable-vs-enclosed bg, pure injection |
| 3 | `encircle` | `encirclement.py` | `forward_stage`+`forward_final` — 8-dir enclosure field, inject + deep-supervise — **DEFAULT** |

`encircle` is the default (round-2 winner, `logs/or_round2-DIS5K*.log`): the most genuinely
"outward" instantiation (an 8-direction outward-ray enclosure field), lightest, nominally best on
DIS5K. `flood` is its complementary geodesic-reachability variant (pure injection — round-2 found
aux supervision hurt flood). `gradient` is the original v1-style edge/morphological-gradient aux
supervision + multiplicative injection (heaviest). Strategies/sub-modes that lost (surround,
topology, gradient label/inject/supervision variants, flood/encircle stage_inject/aux toggles)
were removed 2026-06-24.

## How to switch strategy

Edit `configs/model.py`:

```python
self.out_ref = [None, 'gradient', 'flood', 'encircle'][N]
```

Per-strategy knobs live in `configs/model.py :: self.or_<name>`.

## Adding a new OR strategy

1. **Write a new file** `models/outward_ref/my_design.py`:
    ```python
    from .base import BaseOR

    class MyDesignOR(BaseOR):
        def __init__(self, stage_channels):
            super().__init__()
            cfg = config.or_my_design
            # ... build per-stage / final modules as needed

        def prepare(self, x, gts, training):
            # return a dict (ctx) with supervision signals, or None
            ...

        def forward_stage(self, stage_idx, feat, ms_out, ctx, training):
            # optional: act on low-res decoder features (stages 0,1,2)
            return feat, None

        def forward_final(self, pred_logit, ctx, training):
            # optional: act on full-resolution final pred
            return pred_logit, None

        def compute_loss(self, collected_auxes):
            # aggregate per-stage / final aux outputs → (loss, sub_dict)
            ...
    ```

2. **Register** in `models/outward_ref/__init__.py`:
    ```python
    from .my_design import MyDesignOR
    OR_REGISTRY = {
        'gradient': GradientOR,
        'my_design': MyDesignOR,
    }
    ```

3. **Declare in config** (`configs/model.py`):
    ```python
    self.out_ref = [None, 'gradient', 'my_design'][N]

    if self.out_ref == 'my_design':
        self.or_my_design = {'weight': 1.0, ...}
    ```

No edits to `decoder.py`, `birefnet2.py`, or `trainer.py` are required for new
strategies — the four hooks (`prepare`, `forward_stage`, `forward_final`,
`compute_loss`) are the only interface surface.

## Lessons from prior OR design exploration

A round of 9 candidate OR designs (clDice, FG/BG contrast, BoundaryDistance,
Binarization, Topology/PH, Connectivity, CLIP-FG, RegionPurity, SelfDistill)
was tested in 2026-04. None reliably beat the `gradient` baseline; differences
were within seed noise (~0.002–0.004 maxFm). The retired OR experiment group
(archived under `temp_save/exps_archived_2026-06/or_new/`) holds the per-design results.
