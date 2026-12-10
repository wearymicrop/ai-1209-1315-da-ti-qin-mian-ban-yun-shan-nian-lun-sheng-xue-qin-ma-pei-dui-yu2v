"""Multi-atelier spruce-bridge candidate intake with blank-pad masking and future horizon gating."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable, Sequence

from cello_bridge.workshop_db.contracts import AcousticRelease

from .contracts import (
    HorizonGate,
    IntakeTally,
    MaskedPairTray,
    SpruceBridgePair,
)


def _as_clean_float(raw: Any) -> float | None:
    if raw is None:
        return None
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _as_default_float(raw: Any, fallback: float) -> float:
    val = _as_clean_float(raw)
    return fallback if val is None else val


class SprucePairIntake:
    """Ingests spruce-bridge acoustic candidates, masks blank slots, and blocks future timestamps."""

    def __init__(self, gate: HorizonGate) -> None:
        self._gate = gate

    @classmethod
    def from_release(
        cls,
        release: AcousticRelease,
        retracted_scopes: Iterable[str] = (),
        earliest_unix: int = 0,
    ) -> SprucePairIntake:
        return cls(
            HorizonGate(
                release_id=release.release_id,
                horizon_unix=release.horizon_unix,
                earliest_unix=earliest_unix,
                retracted_scopes=frozenset(retracted_scopes),
            )
        )

    @property
    def release_id(self) -> str:
        return self._gate.release_id

    def load_tray(
        self,
        raw_pairs: Sequence[dict[str, Any]],
        tray_name: str = "tray-0",
    ) -> MaskedPairTray:
        """Canonicalize incoming pair records, applying blank-slot, horizon, and retraction masks."""
        indexed = sorted(
            enumerate(raw_pairs),
            key=lambda p: (
                str(p[1].get("atelier_id") or "").strip(),
                str(p[1].get("pair_sku") or "").strip(),
                int(p[1].get("measured_unix") or 0),
                p[0],
            ),
        )
        seen_ids: set[tuple[str, str]] = set()
        out_pairs: list[SpruceBridgePair] = []
        blank_c = 0
        future_c = 0
        dup_c = 0
        ret_c = 0

        for _, obj in indexed:
            sku = str(obj.get("pair_sku") or "").strip()
            atelier = str(obj.get("atelier_id") or "").strip()
            origin = str(obj.get("spruce_origin") or "unspecified").strip()
            ts = int(obj.get("measured_unix") or 0)
            is_pad = bool(obj.get("blank_pad", False))

            if is_pad or not sku or not atelier:
                blank_c += 1
                out_pairs.append(self._masked_pair(sku, atelier, origin, ts, "BLANK_PAD"))
                continue

            if atelier in self._gate.retracted_scopes or sku in self._gate.retracted_scopes:
                ret_c += 1
                out_pairs.append(self._masked_pair(sku, atelier, origin, ts, "RETRACTED_SCOPE"))
                continue

            if ts > self._gate.horizon_unix or ts < self._gate.earliest_unix:
                future_c += 1
                out_pairs.append(self._masked_pair(sku, atelier, origin, ts, "FUTURE_HORIZON"))
                continue

            key = (atelier, sku)
            if key in seen_ids:
                dup_c += 1
                out_pairs.append(self._masked_pair(sku, atelier, origin, ts, "DUPLICATE_PAIR"))
                continue
            seen_ids.add(key)

            out_pairs.append(
                SpruceBridgePair(
                    pair_sku=sku,
                    atelier_id=atelier,
                    spruce_origin=origin,
                    measured_unix=ts,
                    grain_pitch_mm=_as_clean_float(obj.get("grain_pitch_mm")),
                    sound_vel_kms=_as_clean_float(obj.get("sound_vel_kms")),
                    bridge_arch_mm=_as_clean_float(obj.get("bridge_arch_mm")),
                    damping_q_inv=_as_clean_float(obj.get("damping_q_inv")),
                    wood_age_yrs=max(0, int(obj.get("wood_age_yrs") or 0)),
                    wolf_tone_idx=max(0.0, _as_default_float(obj.get("wolf_tone_idx"), 0.0)),
                    resonance_ref=_as_default_float(obj.get("resonance_ref"), 0.0),
                    valid_slot=True,
                    skip_tag="",
                )
            )

        valid_cnt = sum(1 for item in out_pairs if item.valid_slot)
        tally = IntakeTally(
            release_id=self._gate.release_id,
            total_rows=len(out_pairs),
            valid_pairs=valid_cnt,
            blank_pads=blank_c,
            future_blocked=future_c,
            duplicate_pairs=dup_c,
            retracted_hits=ret_c,
        )
        return MaskedPairTray(self._gate.release_id, tray_name, tuple(out_pairs), tally)

    def slice_trays(
        self,
        raw_pairs: Sequence[dict[str, Any]],
        tray_width: int,
        prefix: str = "tray",
    ) -> list[MaskedPairTray]:
        """Slice raw acoustic pairs into fixed-width trays after global canonical dedup."""
        if tray_width <= 0:
            raise ValueError("tray_width must be >= 1")
        master = self.load_tray(raw_pairs, tray_name=f"{prefix}-master")
        if not master.pairs:
            return [master]
        trays: list[MaskedPairTray] = []
        for idx in range(0, len(master.pairs), tray_width):
            sub = master.pairs[idx : idx + tray_width]
            tally = IntakeTally(
                release_id=self._gate.release_id,
                total_rows=len(sub),
                valid_pairs=sum(1 for x in sub if x.valid_slot),
                blank_pads=sum(1 for x in sub if x.skip_tag == "BLANK_PAD"),
                future_blocked=sum(1 for x in sub if x.skip_tag == "FUTURE_HORIZON"),
                duplicate_pairs=sum(1 for x in sub if x.skip_tag == "DUPLICATE_PAIR"),
                retracted_hits=sum(1 for x in sub if x.skip_tag == "RETRACTED_SCOPE"),
            )
            trays.append(MaskedPairTray(self._gate.release_id, f"{prefix}-{idx // tray_width}", sub, tally))
        return trays

    @staticmethod
    def tray_sha256(tray: MaskedPairTray) -> str:
        """Compute permutation-invariant SHA-256 digest over valid spruce-bridge pairs."""
        canonical = [
            (
                p.atelier_id,
                p.pair_sku,
                p.measured_unix,
                p.grain_pitch_mm,
                p.sound_vel_kms,
                p.bridge_arch_mm,
                p.damping_q_inv,
                p.wood_age_yrs,
                p.wolf_tone_idx,
                p.resonance_ref,
            )
            for p in sorted((x for x in tray.pairs if x.valid_slot), key=lambda y: (y.atelier_id, y.pair_sku))
        ]
        raw = json.dumps({"release": tray.release_id, "pairs": canonical}, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _masked_pair(
        sku: str,
        atelier: str,
        origin: str,
        ts: int,
        skip_tag: str,
    ) -> SpruceBridgePair:
        return SpruceBridgePair(
            pair_sku=sku,
            atelier_id=atelier,
            spruce_origin=origin,
            measured_unix=ts,
            grain_pitch_mm=None,
            sound_vel_kms=None,
            bridge_arch_mm=None,
            damping_q_inv=None,
            wood_age_yrs=0,
            wolf_tone_idx=0.0,
            resonance_ref=0.0,
            valid_slot=False,
            skip_tag=skip_tag,
        )
