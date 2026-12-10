"""Canonical Decimal pairwise-tree micro-batch gradient accumulator for spruce-bridge weights."""

from __future__ import annotations

from decimal import Decimal
from typing import Iterable, Sequence

from cello_bridge.acoust_norm.contracts import (
    ACOUSTIC_DIMS,
    DECIMAL_CTX,
    NormalizedPairTray,
    NormalizedPairVec,
)
from cello_bridge.luthier_fold.contracts import ScoredPairCandidate
from cello_bridge.workshop_db.contracts import AcousticRelease, CkptRecord

from .contracts import (
    PairModelWeights,
    ReleaseDriftError,
    WeightUpdateReceipt,
)


def _to_decimal(val: float | str | Decimal) -> Decimal:
    if isinstance(val, Decimal):
        return val
    if isinstance(val, str):
        return DECIMAL_CTX.create_decimal(val)
    return DECIMAL_CTX.create_decimal(repr(float(val)))


def _tree_sum(vals: Sequence[Decimal]) -> Decimal:
    n = len(vals)
    if n == 0:
        return Decimal(0)
    if n == 1:
        return vals[0]
    m = n // 2
    return DECIMAL_CTX.add(_tree_sum(vals[:m]), _tree_sum(vals[m:]))


class PairWeightAccumulator:
    """Accumulates spruce-bridge model gradients canonically with strict release isolation."""

    def __init__(
        self,
        release_id: str,
        initial_weights: dict[str, float | str | Decimal],
        step_alpha: float = 0.06,
        norm_cap: float = 1.4,
        step_index: int = 0,
    ) -> None:
        self._release_id = release_id
        self._step_index = step_index
        self._step_alpha = _to_decimal(step_alpha)
        self._norm_cap = _to_decimal(norm_cap)
        self._weights: dict[str, Decimal] = {
            dim: _to_decimal(initial_weights.get(dim, Decimal(0)))
            for dim in ACOUSTIC_DIMS
        }
        # Keyed by (atelier_id, pair_sku) so reduction order is invariant to arrival permutation
        self._pending_grads: dict[tuple[str, str], dict[str, Decimal]] = {}
        self._pads_ignored: int = 0
        self._ruling_skipped: int = 0

    @staticmethod
    def _resolve_multiplier(
        key: tuple[str, str],
        atelier_id: str,
        atelier_weights: dict[str, float] | None,
        pair_weights: dict[tuple[str, str], float] | None,
    ) -> Decimal:
        """Resolve the ruling multiplier with per-pair factors taking precedence.

        The wolf arbiter emits one effective ``applied_factor`` per pair in
        ``pair_weights``; this is the authoritative ruling for weight updates.
        ``atelier_weights`` remains supported for callers that only screen at the
        workshop level and for backward compatibility.
        """
        if pair_weights is not None and key in pair_weights:
            return _to_decimal(pair_weights[key])
        if atelier_weights:
            return _to_decimal(atelier_weights.get(atelier_id, 1.0))
        return Decimal(1)

    @classmethod
    def from_release(cls, release: AcousticRelease, step_index: int = 0) -> PairWeightAccumulator:
        return cls(
            release_id=release.release_id,
            initial_weights=release.base_weights,
            step_alpha=float(release.policy_config.get("step_alpha", 0.06)),
            norm_cap=float(release.policy_config.get("norm_cap", 1.4)),
            step_index=step_index,
        )

    @property
    def release_id(self) -> str:
        return self._release_id

    @property
    def step_index(self) -> int:
        return self._step_index

    @property
    def pending_pair_count(self) -> int:
        return len(self._pending_grads)

    def current_weights(self) -> PairModelWeights:
        return PairModelWeights(
            self._release_id, self._step_index, dict(self._weights), self._step_alpha, self._norm_cap
        )

    def purge_pending(self) -> None:
        """Discard uncommitted pending gradients without modifying committed weights."""
        self._pending_grads.clear()
        self._pads_ignored = 0
        self._ruling_skipped = 0

    def switch_release(
        self,
        next_release_id: str,
        next_weights: dict[str, float | str | Decimal],
        step_alpha: float | None = None,
        norm_cap: float | None = None,
        step_index: int = 0,
    ) -> None:
        """Migrate to a new acoustic release while wiping stale uncommitted gradients."""
        self._release_id = next_release_id
        self._step_index = step_index
        if step_alpha is not None:
            self._step_alpha = _to_decimal(step_alpha)
        if norm_cap is not None:
            self._norm_cap = _to_decimal(norm_cap)
        self._weights = {
            dim: _to_decimal(next_weights.get(dim, Decimal(0)))
            for dim in ACOUSTIC_DIMS
        }
        self.purge_pending()

    def stage_tray(
        self,
        tray: NormalizedPairTray,
        atelier_weights: dict[str, float] | None = None,
        pair_weights: dict[tuple[str, str], float] | None = None,
    ) -> int:
        """Stage per-pair Decimal gradients from a normalized acoustic tray."""
        if tray.release_id != self._release_id:
            raise ReleaseDriftError(
                f"Cannot stage release '{tray.release_id}' into active release '{self._release_id}'"
            )
        staged = 0
        for vec in tray.vectors:
            if not vec.valid_slot:
                self._pads_ignored += 1
                continue
            key = (vec.atelier_id, vec.pair_sku)
            if key in self._pending_grads:
                continue
            mult = self._resolve_multiplier(key, vec.atelier_id, atelier_weights, pair_weights)
            if mult <= 0:
                # Ruling isolation/detention: the pair leaves weight updates entirely.
                self._ruling_skipped += 1
                self._pads_ignored += 1
                continue
            pred = self._dot_dec(vec)
            err = DECIMAL_CTX.subtract(pred, vec.resonance_ref)
            scaled_err = DECIMAL_CTX.multiply(mult, err)
            self._pending_grads[key] = {
                dim: DECIMAL_CTX.multiply(scaled_err, vec.z_dec.get(dim, Decimal(0)))
                for dim in ACOUSTIC_DIMS
            }
            staged += 1
        return staged

    def stage_trays(
        self,
        trays: Iterable[NormalizedPairTray],
        atelier_weights: dict[str, float] | None = None,
        pair_weights: dict[tuple[str, str], float] | None = None,
    ) -> int:
        total = 0
        for tray in trays:
            total += self.stage_tray(
                tray, atelier_weights=atelier_weights, pair_weights=pair_weights
            )
        return total

    def stage_scored_candidates(
        self,
        candidates: Iterable[ScoredPairCandidate],
        vec_lookup: dict[tuple[str, str], NormalizedPairVec],
        atelier_weights: dict[str, float] | None = None,
        pair_weights: dict[tuple[str, str], float] | None = None,
    ) -> int:
        """Stage gradients directly from pre-folded ScoredPairCandidate residuals."""
        staged = 0
        for cand in candidates:
            if cand.release_id != self._release_id:
                raise ReleaseDriftError(
                    f"Candidate release '{cand.release_id}' conflicts with '{self._release_id}'"
                )
            key = (cand.atelier_id, cand.pair_sku)
            vec = vec_lookup.get(key)
            if vec is None or not vec.valid_slot or key in self._pending_grads:
                self._pads_ignored += 1
                continue
            mult = self._resolve_multiplier(key, cand.atelier_id, atelier_weights, pair_weights)
            if mult <= 0:
                self._ruling_skipped += 1
                self._pads_ignored += 1
                continue
            scaled_err = DECIMAL_CTX.multiply(mult, cand.error_dec)
            self._pending_grads[key] = {
                dim: DECIMAL_CTX.multiply(scaled_err, vec.z_dec.get(dim, Decimal(0)))
                for dim in ACOUSTIC_DIMS
            }
            staged += 1
        return staged

    def commit_step(self) -> WeightUpdateReceipt:
        """Canonically fuse staged gradients via pairwise tree, clip L2 norm, and step weights."""
        prior = self._step_index
        n_pairs = len(self._pending_grads)
        if n_pairs == 0:
            rec = WeightUpdateReceipt(
                release_id=self._release_id,
                prior_step=prior,
                current_step=prior,
                pairs_applied=0,
                pads_ignored=self._pads_ignored,
                grad_l2_norm=0.0,
                was_clipped=False,
                mean_grads_float={dim: 0.0 for dim in ACOUSTIC_DIMS},
                weights_str={dim: str(self._weights[dim]) for dim in ACOUSTIC_DIMS},
                weights_float={dim: float(self._weights[dim]) for dim in ACOUSTIC_DIMS},
                ruling_skipped=self._ruling_skipped,
            )
            self.purge_pending()
            return rec

        ordered_keys = sorted(self._pending_grads.keys())
        n_dec = Decimal(n_pairs)
        mean_grads: dict[str, Decimal] = {}
        for dim in ACOUSTIC_DIMS:
            col = [self._pending_grads[k][dim] for k in ordered_keys]
            mean_grads[dim] = DECIMAL_CTX.divide(_tree_sum(col), n_dec)

        sq_norm = _tree_sum([DECIMAL_CTX.multiply(g, g) for g in mean_grads.values()])
        norm_dec = DECIMAL_CTX.sqrt(sq_norm) if sq_norm > 0 else Decimal(0)
        clipped = False
        scale = Decimal(1)
        if self._norm_cap > 0 and norm_dec > self._norm_cap:
            clipped = True
            scale = DECIMAL_CTX.divide(self._norm_cap, norm_dec)

        for dim in ACOUSTIC_DIMS:
            eff_g = DECIMAL_CTX.multiply(mean_grads[dim], scale)
            delta = DECIMAL_CTX.multiply(self._step_alpha, eff_g)
            self._weights[dim] = DECIMAL_CTX.subtract(self._weights[dim], delta)

        self._step_index += 1
        rec = WeightUpdateReceipt(
            release_id=self._release_id,
            prior_step=prior,
            current_step=self._step_index,
            pairs_applied=n_pairs,
            pads_ignored=self._pads_ignored,
            grad_l2_norm=float(norm_dec),
            was_clipped=clipped,
            mean_grads_float={dim: float(mean_grads[dim]) for dim in ACOUSTIC_DIMS},
            weights_str={dim: str(self._weights[dim]) for dim in ACOUSTIC_DIMS},
            weights_float={dim: float(self._weights[dim]) for dim in ACOUSTIC_DIMS},
            ruling_skipped=self._ruling_skipped,
        )
        self.purge_pending()
        return rec

    def make_ckpt(self, ckpt_uid: str, pair_count: int) -> CkptRecord:
        return CkptRecord(
            ckpt_uid=ckpt_uid,
            release_id=self._release_id,
            step_index=self._step_index,
            pair_count=pair_count,
            weights_decimal_str={dim: str(self._weights[dim]) for dim in ACOUSTIC_DIMS},
            lifecycle_state="LIVE",
        )

    def apply_ckpt(self, ckpt: CkptRecord) -> None:
        """Restore committed Decimal weights from checkpoint and clear dirty pending stage."""
        if ckpt.release_id != self._release_id:
            raise ReleaseDriftError(
                f"Checkpoint release '{ckpt.release_id}' mismatches active '{self._release_id}'"
            )
        self._step_index = ckpt.step_index
        self._weights = {
            dim: _to_decimal(ckpt.weights_decimal_str.get(dim, "0"))
            for dim in ACOUSTIC_DIMS
        }
        self.purge_pending()

    def _dot_dec(self, vec: NormalizedPairVec) -> Decimal:
        prods = [DECIMAL_CTX.multiply(self._weights[dim], vec.z_dec.get(dim, Decimal(0))) for dim in ACOUSTIC_DIMS]
        return _tree_sum(prods)
