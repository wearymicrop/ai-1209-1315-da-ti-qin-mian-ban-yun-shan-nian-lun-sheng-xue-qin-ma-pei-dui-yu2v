"""NamedTuple contracts for acoustic pairing persistence, retractions, and version locking."""

from __future__ import annotations

from typing import Any, NamedTuple


class VersionLockError(RuntimeError):
    """Raised when optimistic lock revision verification fails during workshop writes."""


class AcousticRelease(NamedTuple):
    """Versioned spruce-bridge pairing release configuration stored in SQLite WAL."""

    release_id: str
    release_rev: int
    horizon_unix: int
    base_weights: dict[str, str]
    policy_config: dict[str, Any]
    is_current: bool


class CkptRecord(NamedTuple):
    """Persisted high-precision Decimal weight checkpoint bound to a release."""

    ckpt_uid: str
    release_id: str
    step_index: int
    pair_count: int
    weights_decimal_str: dict[str, str]
    lifecycle_state: str  # LIVE | RETRACTED | REWOUND


class DedupAck(NamedTuple):
    """Idempotency acknowledgement preventing duplicate micro-batch replay."""

    request_token: str
    ckpt_uid: str
    release_id: str
    batch_sha: str
    duplicate_hit: bool


class SampleRetraction(NamedTuple):
    """Late-arriving retraction for a defective atelier or spruce-bridge pair."""

    retract_uid: str
    release_id: str
    target_scope: str  # atelier_id or pair_sku
    invalidated_ckpt_uid: str
    cause_text: str


class WolfQuarantineEntry(NamedTuple):
    """Quarantined wolf-tone atelier record preserving vintage long-tail pair SKUs."""

    atelier_id: str
    release_id: str
    flag_reason: str
    mean_wolf_idx: float
    pair_total: int
    vintage_kept: tuple[str, ...]


class RewindLogEntry(NamedTuple):
    """Optimistic rollback record capturing checkpoint rewind to a safe step."""

    rewind_uid: str
    release_id: str
    prior_step: int
    restored_step: int
    note_text: str
