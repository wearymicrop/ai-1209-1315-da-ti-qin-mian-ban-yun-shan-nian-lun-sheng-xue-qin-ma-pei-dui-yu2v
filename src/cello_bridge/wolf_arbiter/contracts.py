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
    # Probationary retention factor for aged material in the suspicious wolf band
    # (max_vintage_wolf, isolate_wolf_avg). The effective factor is capped by the
    # atelier ruling factor so a severely isolated workshop never releases a
    # suspicious old pair at full probation strength.
    suspect_vintage_factor: float = 0.25


class AtelierWolfVerdict(NamedTuple):
    """Per-atelier wolf-tone screening decision and effective pairing multiplier."""

    atelier_id: str
    release_id: str
    ruling: str  # CLEAR | DOWNWEIGHTED | ISOLATED
    weight_factor: float
    mean_wolf_idx: float
    flag_reason: str
    vintage_skus: tuple[str, ...]


class VintageAdjudication(NamedTuple):
    """System ruling for one aged (>= vintage_age_min) spruce pair with explicit basis."""

    pair_sku: str
    atelier_id: str
    release_id: str
    wood_age_yrs: int
    wolf_tone_idx: float
    atelier_ruling: str
    atelier_mean_wolf: float
    decision: str  # VINTAGE_KEPT_FULL | VINTAGE_SUSPECT_PROBATION | VINTAGE_SUSPECT_DETAINED | VINTAGE_SEVERE_ISOLATED
    outcome_tag: str  # VINTAGE_KEPT | VINTAGE_SUSPECT | ISOLATED
    applied_factor: float
    reason_code: str
    basis: tuple[str, ...]


class ArbitratedPairItem(NamedTuple):
    """Cello spruce-bridge pair after wolf-tone arbitration and vintage retention."""

    pair_sku: str
    atelier_id: str
    release_id: str
    base_score_float: float
    final_score_dec: Decimal
    final_score_float: float
    applied_factor: float
    outcome_tag: str  # CLEAR | DOWNWEIGHTED | VINTAGE_KEPT | VINTAGE_SUSPECT | ISOLATED
    wood_age_yrs: int
    wolf_tone_idx: float
    final_rank: int = 0
    # Pre-ruling model score kept in 50-digit precision for exact reconciliation.
    base_score_dec: Decimal = Decimal(0)
    # Sign-safe ruling ranking value. A discount must never lift a signed score
    # toward zero (which would let a heavily negative low-score pair overtake a
    # clean pair after downweighting); see WolfToneArbiter.ranking_value.
    rank_score_dec: Decimal = Decimal(0)


@dataclass
class WolfArbitrationOutput:
    """Complete wolf-tone arbitration result with quarantine records for workshop_db."""

    release_id: str
    verdicts: dict[str, AtelierWolfVerdict]
    atelier_weights: dict[str, float]
    ranked_matches: list[ArbitratedPairItem]
    quarantine_entries: list[WolfQuarantineEntry] = field(default_factory=list)
    vintage_kept_count: int = 0
    # Per-pair ruling multiplier keyed by (atelier_id, pair_sku). This is the
    # single source of truth for weight-update staging: every ranked pair's
    # gradient multiplier equals its arbitration applied_factor, so isolated
    # pairs (factor 0) leave weight updates and fully kept vintage pairs (1.0)
    # participate regardless of their workshop-level verdict.
    pair_weights: dict[tuple[str, str], float] = field(default_factory=dict)
    vintage_adjudications: tuple[VintageAdjudication, ...] = ()
    suspect_vintage_count: int = 0
