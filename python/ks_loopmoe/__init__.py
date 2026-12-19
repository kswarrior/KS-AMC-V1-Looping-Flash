"""
KS AMC V1 Looping Flash: Looped Mixture-of-Experts Language Model
"""

from .config import LoopMoEConfig
from .model import LoopMoEModel

__version__ = "0.1.0"
__all__ = ["LoopMoEConfig", "LoopMoEModel"]