"""Shared helpers for bench_*.py scripts.

Handles project path setup, JSON read-modify-write, model construction,
and GPU-tag derivation. Bench scripts must `import _bench_utils as bu` first.
"""
import json
import os
import sys
from pathlib import Path

import torch


PROJ_ROOT = Path(__file__).resolve().parent.parent          # BiRefNetv2/
DATA_DIR = Path(__file__).resolve().parent / 'data'
JSON_PATH = DATA_DIR / 'benchmark_data.json'


def setup_project_path():
    """Insert BiRefNetv2/ on sys.path and chdir there (config reads scripts/train.sh)."""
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
    """Build a model by name. Currently only 'BiRefNetv2' supported."""
    if method == 'BiRefNetv2':
        setup_project_path()
        from models.birefnetv2.birefnetv2 import BiRefNetv2
        return BiRefNetv2(bb_pretrained=pretrained)
    raise ValueError(f"Unknown method: {method}")


def gpu_tag() -> str:
    """Generate canonical key like 'a4500_20gb' from torch.cuda device 0."""
    if not torch.cuda.is_available():
        return 'cpu'
    name = torch.cuda.get_device_name(0).lower()
    mem_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3))
    short = name.replace('nvidia ', '').replace('rtx ', '').replace(' ', '_')
    short = short.split('_')[0] if '_' in short else short
    return f"{short}_{mem_gb}gb"
