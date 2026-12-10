"""Contracts for acoustic pairing reconciliation, five-mode permutation audit, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple


class ModeParityTrace(NamedTuple):
    """Numerical trace captured for one batching/permutation execution mode."""

    label: str
    valid_pairs: int
    sku_order: tuple[str, ...]
    mean_score: float
    weights_after: dict[str, float]


@dataclass
class PermutationAuditReport:
    """Comparison across single-pair, micro-batch, full-batch, rearranged, and pad-injected runs."""

    release_id: str
    all_aligned: bool
    order_invariant: bool
    peak_score_gap: float
    peak_weight_gap: float
    tolerance: float
    traces: list[ModeParityTrace] = field(default_factory=list)


class ToneReconcileSummary(NamedTuple):
    """Pre-arbiter vs post-arbiter pairing conservation and factor audit."""

    release_id: str
    folded_pairs: int
    arbitrated_pairs: int
    isolated_pairs: int
    vintage_kept: int
    top_pair_sku: str
    factor_consistent: bool
    # True when emitted ranks are contiguous and follow the sign-safe ruling key,
    # i.e. downweighting can never let a low-score pair overtake a clean pair.
    ranking_safe: bool = True
    vintage_suspect: int = 0


class AcousticBenchResult(NamedTuple):
    """O(N) throughput, P95 tray latency, and tracemalloc peak memory readout."""

    release_id: str
    pairs_processed: int
    trays_run: int
    duration_ms: float
    pairs_per_sec: float
    p95_tray_ms: float
    peak_mem_kb: float
