"""Contracts for high-precision Decimal pairing weight accumulation and release drift guards."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import NamedTuple


class ReleaseDriftError(ValueError):
    """Raised when batch or checkpoint release_id mismatches active accumulator release."""


class PairModelWeights(NamedTuple):
    """Release-bound 50-digit Decimal weight parameters for spruce-bridge ranking."""

    release_id: str
    step_index: int
    weights_dec: dict[str, Decimal]
    step_alpha: Decimal
    norm_cap: Decimal

    def as_float_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in sorted(self.weights_dec.items())}

    def as_str_dict(self) -> dict[str, str]:
        return {k: str(v) for k, v in sorted(self.weights_dec.items())}


@dataclass
class WeightUpdateReceipt:
    """Outcome summary emitted after flushing canonically fused micro-batch gradients."""

    release_id: str
    prior_step: int
    current_step: int
    pairs_applied: int
    pads_ignored: int
    grad_l2_norm: float
    was_clipped: bool
    mean_grads_float: dict[str, float]
    weights_str: dict[str, str]
    weights_float: dict[str, float]
    # Valid pairs whose arbitration ruling forced factor <= 0 (isolated pairs/
    # workshops or detained suspicious old material); their gradients never stage.
    ruling_skipped: int = 0
