"""
KS AMC V1 Looping Flash: Looped Mixture-of-Experts Language Model
"""

from .config import KSAMCV1Config

__version__ = "0.1.0"
__all__ = ["KSAMCV1Config", "KSAMCV1Model"]


def __getattr__(name):
    # Lazy import keeps ``ks_loopmoe.cpu`` usable before PyTorch is imported,
    # so OMP/MKL thread environment variables can be set first.
    if name == "KSAMCV1Model":
        from .model import KSAMCV1Model

        return KSAMCV1Model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")