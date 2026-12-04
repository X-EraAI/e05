"""Public Python interface for E0.5 (single-backbone and K=2 Mixture-of-Geometry)."""
from e05.models.wan22.e05 import E05
from e05.models.wan22.e05_mog import E05MoG


def create_e05(**kwargs):
    """Construct single-backbone E0.5 (K=1) for training or loading a checkpoint."""
    from e05.runtime import create_e05 as build
    return build(**kwargs)


def create_e05_mog(**kwargs):
    """Construct dual-backbone Mixture-of-Geometry E0.5 (K=2)."""
    from e05.runtime import create_e05_mog as build
    return build(**kwargs)


__all__ = ["E05", "E05MoG", "create_e05", "create_e05_mog"]
__version__ = "0.2.0"
