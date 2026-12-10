"""Contracts for wolf-tone resonance atelier screening and vintage wood long-tail protection."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import NamedTuple

from cello_bridge.workshop_db.contracts import WolfQuarantineEntry


class WolfPolicyLimits(NamedTuple):
    """Release-bound wolf-tone isolation thresholds and vintage wood retention bounds."""

    release_id: str
    downweight_wolf_avg: float = 0.36
    isolate_wolf_avg: float = 0.62
    dampen_ratio: float = 0.25
    vintage_age_min: int = 40
    max_vintage_wolf: float = 0.16


class AtelierWolfVerdict(NamedTuple):
    """Per-atelier wolf-tone screening decision and effective pairing multiplier."""

    atelier_id: str
    release_id: str
    ruling: str  # CLEAR | DOWNWEIGHTED | ISOLATED
    weight_factor: float
    mean_wolf_idx: float
    flag_reason: str
    vintage_skus: tuple[str, ...]


class ArbitratedPairItem(NamedTuple):
    """Cello spruce-bridge pair after wolf-tone arbitration and vintage retention."""

    pair_sku: str
    atelier_id: str
    release_id: str
    base_score_float: float
    final_score_dec: Decimal
    final_score_float: float
    applied_factor: float
    outcome_tag: str  # CLEAR | DOWNWEIGHTED | VINTAGE_KEPT | ISOLATED
    wood_age_yrs: int
    wolf_tone_idx: float
    final_rank: int = 0


@dataclass
class WolfArbitrationOutput:
    """Complete wolf-tone arbitration result with quarantine records for workshop_db."""

    release_id: str
    verdicts: dict[str, AtelierWolfVerdict]
    atelier_weights: dict[str, float]
    ranked_matches: list[ArbitratedPairItem]
    quarantine_entries: list[WolfQuarantineEntry] = field(default_factory=list)
    vintage_kept_count: int = 0
