"""Contracts for spruce soundboard and maple bridge acoustic pairing micro-batches."""

from __future__ import annotations

from typing import NamedTuple


class HorizonGate(NamedTuple):
    """Release-bound temporal horizon and retracted scope specification."""

    release_id: str
    horizon_unix: int
    earliest_unix: int = 0
    retracted_scopes: frozenset[str] = frozenset()


class SpruceBridgePair(NamedTuple):
    """Single candidate spruce-top and maple-bridge pair with slot validity flag."""

    pair_sku: str
    atelier_id: str
    spruce_origin: str
    measured_unix: int
    grain_pitch_mm: float | None
    sound_vel_kms: float | None
    bridge_arch_mm: float | None
    damping_q_inv: float | None
    wood_age_yrs: int
    wolf_tone_idx: float
    resonance_ref: float
    valid_slot: bool
    skip_tag: str


class IntakeTally(NamedTuple):
    """Summary counters for valid pairs, padded slots, future drops, and retractions."""

    release_id: str
    total_rows: int
    valid_pairs: int
    blank_pads: int
    future_blocked: int
    duplicate_pairs: int
    retracted_hits: int


class MaskedPairTray(NamedTuple):
    """Canonical micro-batch tray holding valid and masked acoustic pair slots."""

    release_id: str
    tray_name: str
    pairs: tuple[SpruceBridgePair, ...]
    tally: IntakeTally
