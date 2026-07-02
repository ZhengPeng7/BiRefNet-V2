"""Outward Reference (OR) strategies.

IR injects HR image info into the decoder; OR complements it on the output side,
refining structural properties of the prediction (edges, holes, enclosure).

Package named `outward_ref` because `or` is a Python keyword. Add a strategy by
implementing BaseOR and registering it in OR_REGISTRY.
"""
from .base import BaseOR
from .gradient import GradientOR
from .flood import FloodReachOR
from .encirclement import EncirclementOR


OR_REGISTRY = {
    'gradient': GradientOR,
    'flood': FloodReachOR,
    'encircle': EncirclementOR,
}


def build_or(name, **kwargs):
    if name is None:
        return None
    if name not in OR_REGISTRY:
        raise ValueError(f"Unknown OR strategy: {name!r}. Available: {list(OR_REGISTRY)}")
    return OR_REGISTRY[name](**kwargs)


__all__ = ['BaseOR', 'GradientOR', 'FloodReachOR', 'EncirclementOR', 'OR_REGISTRY', 'build_or']
