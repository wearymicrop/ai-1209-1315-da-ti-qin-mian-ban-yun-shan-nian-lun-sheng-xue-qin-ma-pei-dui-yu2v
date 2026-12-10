"""Contracts for high-precision Decimal acoustic anchor moments and normalized pair vectors."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Context, Decimal, ROUND_HALF_EVEN
from typing import NamedTuple

ACOUSTIC_DIMS: tuple[str, ...] = ("grain_pitch_mm", "sound_vel_kms", "bridge_arch_mm", "damping_q_inv")
DECIMAL_CTX = Context(prec=50, rounding=ROUND_HALF_EVEN, Emin=-999999, Emax=999999)


class AcousticNormProfile(NamedTuple):
    """Release-bound sentinel markers and default centers for acoustic features."""

    release_id: str
    sentinel_codes: tuple[float, ...]
    default_centers: dict[str, Decimal]


class AcousticAnchor(NamedTuple):
    """Anchor-centered 50-digit Decimal moment summary for associative variance merging."""

    dim_name: str
    release_id: str
    obs_count: int
    anchor_dec: Decimal
    centered_sum: Decimal
    centered_sq_sum: Decimal
    mean_dec: Decimal
    variance_dec: Decimal
    sigma_dec: Decimal
    zero_spread: bool


@dataclass
class NormalizedPairVec:
    """Standardized cello spruce-bridge candidate vector with Decimal precision coordinates."""

    pair_sku: str
    atelier_id: str
    release_id: str
    z_dec: dict[str, Decimal]
    z_float: dict[str, float]
    wood_age_yrs: int
    wolf_tone_idx: float
    resonance_ref: Decimal
    sentinel_filled: tuple[str, ...] = ()
    valid_slot: bool = True


@dataclass
class NormalizedPairTray:
    """Normalized acoustic pair micro-batch bound to release and anchor table."""

    release_id: str
    tray_name: str
    vectors: list[NormalizedPairVec]
    anchors: dict[str, AcousticAnchor] = field(default_factory=dict)
