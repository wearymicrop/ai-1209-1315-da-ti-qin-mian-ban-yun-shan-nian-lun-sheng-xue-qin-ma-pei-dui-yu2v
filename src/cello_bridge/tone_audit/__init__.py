"""Acoustic pairing reconciliation, five-mode permutation equivalence, and O(N) benchmark."""

from .contracts import (
    AcousticBenchResult,
    ModeParityTrace,
    PermutationAuditReport,
    ToneReconcileSummary,
)
from .service import ToneEquivalenceAuditor

__all__ = [
    "AcousticBenchResult",
    "ModeParityTrace",
    "PermutationAuditReport",
    "ToneEquivalenceAuditor",
    "ToneReconcileSummary",
]
