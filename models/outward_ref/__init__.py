"""Outward Reference (OR) strategies.

OR complements InwardReferenceModule (IR) on the output side: while IR injects
HR image info into the decoder to improve prediction quality, OR operates on
prediction-vs-GT (optionally with image semantics) to either refine the
prediction's structural properties (binarization, connectivity, closure, mesh
clarity) or enforce semantic consistency.

Package is named `outward_ref` (not `or`) because `or` is a Python keyword and
would break `from ..or import ...`. The user-facing name remains "OR".

Add a new strategy by implementing BaseOR and registering it in OR_REGISTRY.
"""
from .base import BaseOR
from .gradient import GradientOR


OR_REGISTRY = {
    'gradient': GradientOR,
}


def build_or(name, **kwargs):
    if name is None:
        return None
    if name not in OR_REGISTRY:
        raise ValueError(f"Unknown OR strategy: {name!r}. Available: {list(OR_REGISTRY)}")
    return OR_REGISTRY[name](**kwargs)


__all__ = ['BaseOR', 'GradientOR', 'OR_REGISTRY', 'build_or']
