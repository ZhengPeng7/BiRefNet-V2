"""Shared helpers for bench_*.py scripts.

Handles project path setup, JSON read-modify-write, model construction,
and GPU-tag derivation. Bench scripts must `import _bench_utils as bu` first.
"""
import json
import os
import sys
from pathlib import Path

import torch


PROJ_ROOT = Path(__file__).resolve().parent.parent          # BiRefNet2/
DATA_DIR = Path(__file__).resolve().parent / 'data'
JSON_PATH = DATA_DIR / 'benchmark_data.json'


def setup_project_path():
    """Insert BiRefNet2/ on sys.path and chdir there (for relative ckpt/pred paths;
    configs itself is CWD-independent since the misc.py anchor fix)."""
    if str(PROJ_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJ_ROOT))
    os.chdir(PROJ_ROOT)


def load_json() -> dict:
    with open(JSON_PATH) as f:
        return json.load(f)


def save_json(data: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(JSON_PATH, 'w') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write('\n')


def update_method(method: str, mutator) -> dict:
    """Read JSON, run mutator(method_dict) in place, write back. Preserves other methods."""
    data = load_json()
    if method not in data['methods']:
        raise KeyError(f"Method '{method}' not in benchmark_data.json. Add a stub first.")
    mutator(data['methods'][method])
    from datetime import date
    data['_meta']['last_updated'] = date.today().isoformat()
    save_json(data)
    return data


def build_model(method: str, pretrained: bool = True):
    """Build a model by name. Currently only 'BiRefNet2' supported."""
    if method == 'BiRefNet2':
        setup_project_path()
        from models.birefnet2.birefnet2 import BiRefNet2
        return BiRefNet2(bb_pretrained=pretrained)
    raise ValueError(f"Unknown method: {method}")


def set_config_resolution(res: int):
    """Pin config.size/ir_size/or_size (+ derived max_size) to res x res.

    BiRefNet2.forward resizes its input to config.size / config.ir_size internally
    (birefnet2._resize_to), so sweeping only the input tensor measures config.size,
    not `res`. The model reads the config singleton live at forward time and has no
    build-time consumer of size, so mutating the singleton retargets an already-built
    model without rebuilding. Call before each per-resolution measurement.
    """
    if res <= 0 or res % 32 != 0:
        raise ValueError(f"resolution must be a positive multiple of 32 "
                         f"(configs/data.py size invariant), got {res}")
    setup_project_path()
    from configs.config import config
    config.size = config.ir_size = config.or_size = (res, res)
    config.max_size = (res, res)


def gpu_tag() -> str:
    """Generate canonical key like 'a4500_20gb' from torch.cuda device 0."""
    if not torch.cuda.is_available():
        return 'cpu'
    name = torch.cuda.get_device_name(0).lower()
    mem_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3))
    short = name.replace('nvidia ', '').replace('rtx ', '').replace(' ', '_')
    return f"{short}_{mem_gb}gb"
