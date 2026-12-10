"""50-digit Decimal anchor-centered scaling and pairwise tree fusion for acoustic pairing features."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Iterable, Sequence

from cello_bridge.spruce_intake.contracts import MaskedPairTray, SpruceBridgePair
from cello_bridge.workshop_db.contracts import AcousticRelease

from .contracts import (
    ACOUSTIC_DIMS,
    DECIMAL_CTX,
    AcousticAnchor,
    AcousticNormProfile,
    NormalizedPairTray,
    NormalizedPairVec,
)


def _to_dec(val: float | str | Decimal) -> Decimal:
    if isinstance(val, Decimal):
        return val
    if isinstance(val, str):
        return DECIMAL_CTX.create_decimal(val)
    if not math.isfinite(val):
        return Decimal(0)
    return DECIMAL_CTX.create_decimal(repr(val))


def _pairwise_dec_sum(values: Sequence[Decimal]) -> Decimal:
    """Balanced binary-tree Decimal summation for order-stable canonical accumulation."""
    n = len(values)
    if n == 0:
        return Decimal(0)
    if n == 1:
        return values[0]
    mid = n // 2
    left = _pairwise_dec_sum(values[:mid])
    right = _pairwise_dec_sum(values[mid:])
    return DECIMAL_CTX.add(left, right)


class AcousticAnchorNormalizer:
    """Fits anchor-centered Decimal variance moments and transforms spruce-bridge trays."""

    def __init__(self, profile: AcousticNormProfile) -> None:
        self._profile = profile

    @classmethod
    def from_release(cls, release: AcousticRelease) -> AcousticAnchorNormalizer:
        sentinels = tuple(float(x) for x in release.policy_config.get("sentinel_codes", (-555.0, -444.0)))
        raw_centers = release.policy_config.get("default_centers", {})
        centers = {dim: _to_dec(raw_centers.get(dim, 0.0)) for dim in ACOUSTIC_DIMS}
        return cls(AcousticNormProfile(release.release_id, sentinels, centers))

    @property
    def release_id(self) -> str:
        return self._profile.release_id

    def is_sentinel_reading(self, val: float | None) -> bool:
        if val is None or not math.isfinite(val):
            return True
        return any(math.isclose(val, s, rel_tol=0.0, abs_tol=1e-9) for s in self._profile.sentinel_codes)

    def fit_tray_anchors(self, tray: MaskedPairTray) -> dict[str, AcousticAnchor]:
        """Compute anchor-centered Decimal moments over valid non-sentinel readings in one tray."""
        if tray.release_id != self._profile.release_id:
            raise ValueError(f"Tray release '{tray.release_id}' mismatches normalizer '{self._profile.release_id}'")
        by_dim: dict[str, list[Decimal]] = {dim: [] for dim in ACOUSTIC_DIMS}
        for pair in tray.pairs:
            if not pair.valid_slot:
                continue
            for dim in ACOUSTIC_DIMS:
                raw = getattr(pair, dim)
                if not self.is_sentinel_reading(raw):
                    by_dim[dim].append(_to_dec(float(raw)))

        table: dict[str, AcousticAnchor] = {}
        for dim in ACOUSTIC_DIMS:
            vals = sorted(by_dim[dim])
            if not vals:
                table[dim] = self._empty_anchor(dim)
                continue
            anchor = vals[0]
            shifted = [DECIMAL_CTX.subtract(v, anchor) for v in vals]
            shifted_sq = [DECIMAL_CTX.multiply(d, d) for d in shifted]
            c_sum = _pairwise_dec_sum(shifted)
            c_sq = _pairwise_dec_sum(shifted_sq)
            table[dim] = self._build_anchor(dim, len(vals), anchor, c_sum, c_sq)
        return table

    def merge_anchors(self, a: AcousticAnchor, b: AcousticAnchor) -> AcousticAnchor:
        """Associatively and commutatively fuse two anchor-centered Decimal moment summaries."""
        if a.dim_name != b.dim_name or a.release_id != b.release_id:
            raise ValueError("Dimension or release mismatch during anchor merge")
        if a.obs_count == 0:
            return b
        if b.obs_count == 0:
            return a

        common = a.anchor_dec if a.anchor_dec <= b.anchor_dec else b.anchor_dec
        a_sum, a_sq = self._recenter(a, common)
        b_sum, b_sq = self._recenter(b, common)
        return self._build_anchor(
            a.dim_name,
            a.obs_count + b.obs_count,
            common,
            DECIMAL_CTX.add(a_sum, b_sum),
            DECIMAL_CTX.add(a_sq, b_sq),
        )

    def fit_multi_tray_anchors(self, trays: Iterable[MaskedPairTray]) -> dict[str, AcousticAnchor]:
        """Fold anchor moments across arbitrary micro-batch trays via balanced pairwise fusion."""
        partials = [self.fit_tray_anchors(t) for t in trays]
        if not partials:
            return {dim: self._empty_anchor(dim) for dim in ACOUSTIC_DIMS}
        return self._tree_merge_tables(partials)

    def transform_tray(
        self,
        tray: MaskedPairTray,
        anchors: dict[str, AcousticAnchor] | None = None,
    ) -> NormalizedPairTray:
        """Normalize active spruce-bridge pairs using 50-digit Decimal arithmetic."""
        if tray.release_id != self._profile.release_id:
            raise ValueError(f"Tray release '{tray.release_id}' mismatches normalizer '{self._profile.release_id}'")
        table = anchors if anchors is not None else self.fit_tray_anchors(tray)
        out_vecs: list[NormalizedPairVec] = []

        for pair in tray.pairs:
            if not pair.valid_slot:
                out_vecs.append(self._zero_pair(pair))
                continue
            z_dec: dict[str, Decimal] = {}
            z_flt: dict[str, float] = {}
            filled: list[str] = []

            for dim in ACOUSTIC_DIMS:
                raw = getattr(pair, dim)
                anc = table[dim]
                if self.is_sentinel_reading(raw):
                    filled.append(dim)
                    z_dec[dim] = Decimal(0)
                    z_flt[dim] = 0.0
                    continue
                if anc.zero_spread or anc.obs_count == 0:
                    z_dec[dim] = Decimal(0)
                    z_flt[dim] = 0.0
                    continue
                delta = DECIMAL_CTX.subtract(_to_dec(float(raw)), anc.mean_dec)
                z_val = DECIMAL_CTX.divide(delta, anc.sigma_dec)
                z_dec[dim] = z_val
                z_flt[dim] = float(z_val)

            out_vecs.append(
                NormalizedPairVec(
                    pair_sku=pair.pair_sku,
                    atelier_id=pair.atelier_id,
                    release_id=self._profile.release_id,
                    z_dec=z_dec,
                    z_float=z_flt,
                    wood_age_yrs=pair.wood_age_yrs,
                    wolf_tone_idx=pair.wolf_tone_idx,
                    resonance_ref=_to_dec(pair.resonance_ref),
                    sentinel_filled=tuple(filled),
                    valid_slot=True,
                )
            )
        return NormalizedPairTray(self._profile.release_id, tray.tray_name, out_vecs, table)

    def _tree_merge_tables(self, tables: list[dict[str, AcousticAnchor]]) -> dict[str, AcousticAnchor]:
        if len(tables) == 1:
            return tables[0]
        mid = len(tables) // 2
        left = self._tree_merge_tables(tables[:mid])
        right = self._tree_merge_tables(tables[mid:])
        return {dim: self.merge_anchors(left[dim], right[dim]) for dim in ACOUSTIC_DIMS}

    def _build_anchor(
        self,
        dim: str,
        count: int,
        anchor: Decimal,
        c_sum: Decimal,
        c_sq: Decimal,
    ) -> AcousticAnchor:
        if count <= 0:
            return self._empty_anchor(dim)
        n_dec = Decimal(count)
        shift_mean = DECIMAL_CTX.divide(c_sum, n_dec)
        mean_dec = DECIMAL_CTX.add(anchor, shift_mean)
        mean_sq = DECIMAL_CTX.divide(c_sq, n_dec)
        var_dec = DECIMAL_CTX.subtract(mean_sq, DECIMAL_CTX.multiply(shift_mean, shift_mean))
        if var_dec <= 0:
            return AcousticAnchor(dim, self._profile.release_id, count, anchor, c_sum, c_sq, mean_dec, Decimal(0), Decimal(0), True)
        sigma = DECIMAL_CTX.sqrt(var_dec)
        is_zero = sigma == 0
        return AcousticAnchor(dim, self._profile.release_id, count, anchor, c_sum, c_sq, mean_dec, var_dec, sigma, is_zero)

    @staticmethod
    def _recenter(anc: AcousticAnchor, target: Decimal) -> tuple[Decimal, Decimal]:
        shift = DECIMAL_CTX.subtract(anc.anchor_dec, target)
        if shift == 0:
            return anc.centered_sum, anc.centered_sq_sum
        n_dec = Decimal(anc.obs_count)
        new_sum = DECIMAL_CTX.add(anc.centered_sum, DECIMAL_CTX.multiply(n_dec, shift))
        term_mid = DECIMAL_CTX.multiply(Decimal(2), DECIMAL_CTX.multiply(shift, anc.centered_sum))
        term_tail = DECIMAL_CTX.multiply(n_dec, DECIMAL_CTX.multiply(shift, shift))
        new_sq = DECIMAL_CTX.add(anc.centered_sq_sum, DECIMAL_CTX.add(term_mid, term_tail))
        return new_sum, new_sq

    def _empty_anchor(self, dim: str) -> AcousticAnchor:
        center = self._profile.default_centers.get(dim, Decimal(0))
        return AcousticAnchor(dim, self._profile.release_id, 0, center, Decimal(0), Decimal(0), center, Decimal(0), Decimal(0), True)

    def _zero_pair(self, pair: SpruceBridgePair) -> NormalizedPairVec:
        return NormalizedPairVec(
            pair_sku=pair.pair_sku,
            atelier_id=pair.atelier_id,
            release_id=self._profile.release_id,
            z_dec={dim: Decimal(0) for dim in ACOUSTIC_DIMS},
            z_float={dim: 0.0 for dim in ACOUSTIC_DIMS},
            wood_age_yrs=0,
            wolf_tone_idx=0.0,
            resonance_ref=Decimal(0),
            sentinel_filled=(),
            valid_slot=False,
        )
