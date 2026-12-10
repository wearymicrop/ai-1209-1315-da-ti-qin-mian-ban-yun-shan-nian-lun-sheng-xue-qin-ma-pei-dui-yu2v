"""High-precision Decimal canonical pairwise tree fusion for multi-atelier acoustic pairing."""

from __future__ import annotations

from decimal import Decimal
from typing import Iterable, Sequence

from cello_bridge.acoust_norm.contracts import (
    ACOUSTIC_DIMS,
    DECIMAL_CTX,
    NormalizedPairTray,
    NormalizedPairVec,
)

from .contracts import (
    AtelierShardStats,
    LuthierFoldSummary,
    ScoredPairCandidate,
)


def _dec_from_any(val: float | str | Decimal) -> Decimal:
    if isinstance(val, Decimal):
        return val
    if isinstance(val, str):
        return DECIMAL_CTX.create_decimal(val)
    return DECIMAL_CTX.create_decimal(repr(float(val)))


def _pairwise_tree_sum(seq: Sequence[Decimal]) -> Decimal:
    """Balanced binary-tree Decimal reduction for canonical summation order."""
    length = len(seq)
    if length == 0:
        return Decimal(0)
    if length == 1:
        return seq[0]
    half = length // 2
    return DECIMAL_CTX.add(_pairwise_tree_sum(seq[:half]), _pairwise_tree_sum(seq[half:]))


class LuthierDecimalFolder:
    """Scores spruce-bridge candidates and fuses atelier shards via Decimal pairwise trees."""

    def __init__(self, release_id: str, weights_map: dict[str, float | str | Decimal]) -> None:
        self._release_id = release_id
        self._weights: dict[str, Decimal] = {
            dim: _dec_from_any(weights_map.get(dim, Decimal(0)))
            for dim in ACOUSTIC_DIMS
        }

    @property
    def release_id(self) -> str:
        return self._release_id

    @property
    def weights_decimal(self) -> dict[str, Decimal]:
        return dict(self._weights)

    def score_pair(self, vec: NormalizedPairVec) -> ScoredPairCandidate | None:
        """Compute 50-digit Decimal dot product and resonance residual for one valid pair."""
        if not vec.valid_slot:
            return None
        if vec.release_id != self._release_id:
            raise ValueError(f"Pair release '{vec.release_id}' mismatches folder '{self._release_id}'")
        products = [
            DECIMAL_CTX.multiply(self._weights[dim], vec.z_dec.get(dim, Decimal(0)))
            for dim in ACOUSTIC_DIMS
        ]
        score = _pairwise_tree_sum(products)
        err = DECIMAL_CTX.subtract(score, vec.resonance_ref)
        return ScoredPairCandidate(
            pair_sku=vec.pair_sku,
            atelier_id=vec.atelier_id,
            release_id=self._release_id,
            score_dec=score,
            score_float=float(score),
            error_dec=err,
            wood_age_yrs=vec.wood_age_yrs,
            wolf_tone_idx=vec.wolf_tone_idx,
        )

    def fold_tray(self, tray: NormalizedPairTray) -> LuthierFoldSummary:
        """Reduce a single normalized tray into atelier shards and canonically ranked pairs."""
        if tray.release_id != self._release_id:
            raise ValueError(f"Tray release '{tray.release_id}' mismatches folder '{self._release_id}'")
        scored: list[ScoredPairCandidate] = []
        masked_c = 0
        grouped: dict[str, list[ScoredPairCandidate]] = {}

        for vec in tray.vectors:
            if not vec.valid_slot:
                masked_c += 1
                continue
            cand = self.score_pair(vec)
            if cand is None:
                masked_c += 1
                continue
            scored.append(cand)
            grouped.setdefault(cand.atelier_id, []).append(cand)

        shards = {
            atelier: self._build_atelier_shard(atelier, members)
            for atelier, members in sorted(grouped.items())
        }
        return self._compile_summary(scored, shards, masked_c)

    def fold_trays(self, trays: Iterable[NormalizedPairTray]) -> LuthierFoldSummary:
        """Fuse an arbitrary sequence of trays via balanced binary-tree merging."""
        partials = [self.fold_tray(t) for t in trays]
        if not partials:
            return LuthierFoldSummary(self._release_id, 0, 0, Decimal(0), 0.0, [], {})
        return self._tree_fuse_summaries(partials)

    def fuse_summaries(self, left: LuthierFoldSummary, right: LuthierFoldSummary) -> LuthierFoldSummary:
        """Associatively and commutatively combine two luthier fold summaries."""
        if left.release_id != right.release_id:
            raise ValueError(f"Cannot fuse releases '{left.release_id}' and '{right.release_id}'")
        merged_shards: dict[str, AtelierShardStats] = {}
        for atelier in sorted(set(left.atelier_shards) | set(right.atelier_shards)):
            s_l = left.atelier_shards.get(atelier)
            s_r = right.atelier_shards.get(atelier)
            if s_l is not None and s_r is not None:
                merged_shards[atelier] = self.fuse_atelier_shards(s_l, s_r)
            elif s_l is not None:
                merged_shards[atelier] = self._copy_shard(s_l)
            elif s_r is not None:
                merged_shards[atelier] = self._copy_shard(s_r)

        combined = list(left.ranked_pairs) + list(right.ranked_pairs)
        return self._compile_summary(combined, merged_shards, left.masked_count + right.masked_count)

    def fuse_atelier_shards(self, a: AtelierShardStats, b: AtelierShardStats) -> AtelierShardStats:
        """Anchor-centered variance fusion of two shards from the same luthier atelier."""
        if a.atelier_id != b.atelier_id or a.release_id != b.release_id:
            raise ValueError("Atelier or release mismatch during shard fusion")
        if a.pair_count == 0:
            return self._copy_shard(b)
        if b.pair_count == 0:
            return self._copy_shard(a)

        common = a.score_anchor if a.score_anchor <= b.score_anchor else b.score_anchor
        a_s, a_sq = self._shift_shard(a, common)
        b_s, b_sq = self._shift_shard(b, common)
        return AtelierShardStats(
            atelier_id=a.atelier_id,
            release_id=a.release_id,
            pair_count=a.pair_count + b.pair_count,
            score_anchor=common,
            centered_score_sum=DECIMAL_CTX.add(a_s, b_s),
            centered_score_sq=DECIMAL_CTX.add(a_sq, b_sq),
            wolf_sum=DECIMAL_CTX.add(a.wolf_sum, b.wolf_sum),
            max_wood_age=max(a.max_wood_age, b.max_wood_age),
        )

    @staticmethod
    def atelier_score_std(shard: AtelierShardStats) -> float:
        """Compute anchor-centered standard deviation of acoustic pairing scores in one atelier."""
        if shard.pair_count <= 1:
            return 0.0
        n_dec = Decimal(shard.pair_count)
        m = DECIMAL_CTX.divide(shard.centered_score_sum, n_dec)
        v = DECIMAL_CTX.subtract(DECIMAL_CTX.divide(shard.centered_score_sq, n_dec), DECIMAL_CTX.multiply(m, m))
        if v <= 0:
            return 0.0
        return float(DECIMAL_CTX.sqrt(v))

    def _tree_fuse_summaries(self, items: list[LuthierFoldSummary]) -> LuthierFoldSummary:
        if len(items) == 1:
            return items[0]
        mid = len(items) // 2
        return self.fuse_summaries(
            self._tree_fuse_summaries(items[:mid]),
            self._tree_fuse_summaries(items[mid:]),
        )

    def _build_atelier_shard(self, atelier_id: str, members: list[ScoredPairCandidate]) -> AtelierShardStats:
        ordered = sorted(members, key=lambda c: (c.atelier_id, c.pair_sku))
        anchor = min(c.score_dec for c in ordered)
        diffs = [DECIMAL_CTX.subtract(c.score_dec, anchor) for c in ordered]
        diffs_sq = [DECIMAL_CTX.multiply(d, d) for d in diffs]
        wolves = [_dec_from_any(c.wolf_tone_idx) for c in ordered]
        return AtelierShardStats(
            atelier_id=atelier_id,
            release_id=self._release_id,
            pair_count=len(ordered),
            score_anchor=anchor,
            centered_score_sum=_pairwise_tree_sum(diffs),
            centered_score_sq=_pairwise_tree_sum(diffs_sq),
            wolf_sum=_pairwise_tree_sum(wolves),
            max_wood_age=max(c.wood_age_yrs for c in ordered),
        )

    @staticmethod
    def _shift_shard(sh: AtelierShardStats, new_anchor: Decimal) -> tuple[Decimal, Decimal]:
        d = DECIMAL_CTX.subtract(sh.score_anchor, new_anchor)
        if d == 0:
            return sh.centered_score_sum, sh.centered_score_sq
        n_dec = Decimal(sh.pair_count)
        ns = DECIMAL_CTX.add(sh.centered_score_sum, DECIMAL_CTX.multiply(n_dec, d))
        mid = DECIMAL_CTX.multiply(Decimal(2), DECIMAL_CTX.multiply(d, sh.centered_score_sum))
        tail = DECIMAL_CTX.multiply(n_dec, DECIMAL_CTX.multiply(d, d))
        nsq = DECIMAL_CTX.add(sh.centered_score_sq, DECIMAL_CTX.add(mid, tail))
        return ns, nsq

    @staticmethod
    def _copy_shard(sh: AtelierShardStats) -> AtelierShardStats:
        return AtelierShardStats(
            sh.atelier_id, sh.release_id, sh.pair_count, sh.score_anchor,
            sh.centered_score_sum, sh.centered_score_sq, sh.wolf_sum, sh.max_wood_age,
        )

    def _compile_summary(
        self,
        candidates: list[ScoredPairCandidate],
        shards: dict[str, AtelierShardStats],
        masked_count: int,
    ) -> LuthierFoldSummary:
        # Canonical deterministic tiebreak: score_dec DESC, atelier_id ASC, pair_sku ASC
        sorted_cands = sorted(candidates, key=lambda c: (-c.score_dec, c.atelier_id, c.pair_sku))
        ranked = [
            c._replace(rank_no=pos)
            for pos, c in enumerate(sorted_cands, start=1)
        ]
        # Canonical pairwise tree sum over (atelier_id, pair_sku) order for exact permutation invariance
        by_key = sorted(ranked, key=lambda c: (c.atelier_id, c.pair_sku))
        total_dec = _pairwise_tree_sum([c.score_dec for c in by_key])
        mean_f = float(DECIMAL_CTX.divide(total_dec, Decimal(len(ranked)))) if ranked else 0.0
        return LuthierFoldSummary(
            release_id=self._release_id,
            valid_count=len(ranked),
            masked_count=masked_count,
            total_score_dec=total_dec,
            mean_score_float=mean_f,
            ranked_pairs=ranked,
            atelier_shards=shards,
        )
