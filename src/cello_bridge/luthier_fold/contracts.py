"""Contracts for Decimal pairwise tree acoustic pairing reduction and atelier shard stats."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import NamedTuple


class ScoredPairCandidate(NamedTuple):
    """Single valid cello spruce-bridge pair scored in 50-digit Decimal precision."""

    pair_sku: str
    atelier_id: str
    release_id: str
    score_dec: Decimal
    score_float: float
    error_dec: Decimal
    wood_age_yrs: int
    wolf_tone_idx: float
    rank_no: int = 0


@dataclass
class AtelierShardStats:
    """Associative anchor-centered Decimal summary for one luthier workshop shard."""

    atelier_id: str
    release_id: str
    pair_count: int
    score_anchor: Decimal
    centered_score_sum: Decimal
    centered_score_sq: Decimal
    wolf_sum: Decimal
    max_wood_age: int

    @property
    def mean_score_float(self) -> float:
        if self.pair_count == 0:
            return 0.0
        return float(self.score_anchor + (self.centered_score_sum / Decimal(self.pair_count)))

    @property
    def mean_wolf_float(self) -> float:
        if self.pair_count == 0:
            return 0.0
        return float(self.wolf_sum / Decimal(self.pair_count))


@dataclass
class LuthierFoldSummary:
    """Merged acoustic pairing reduction output with canonical ranking across ateliers."""

    release_id: str
    valid_count: int
    masked_count: int
    total_score_dec: Decimal
    mean_score_float: float
    ranked_pairs: list[ScoredPairCandidate]
    atelier_shards: dict[str, AtelierShardStats] = field(default_factory=dict)
