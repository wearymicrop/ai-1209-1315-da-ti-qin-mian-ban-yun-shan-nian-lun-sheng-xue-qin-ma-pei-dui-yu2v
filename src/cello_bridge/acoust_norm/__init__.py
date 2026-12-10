"""Release-bound high-precision Decimal acoustic anchor scaling and zero-variance protection."""

from .contracts import (
    ACOUSTIC_DIMS,
    DECIMAL_CTX,
    AcousticAnchor,
    AcousticNormProfile,
    NormalizedPairTray,
    NormalizedPairVec,
)
from .service import AcousticAnchorNormalizer

__all__ = [
    "ACOUSTIC_DIMS",
    "AcousticAnchor",
    "AcousticAnchorNormalizer",
    "AcousticNormProfile",
    "DECIMAL_CTX",
    "NormalizedPairTray",
    "NormalizedPairVec",
]
