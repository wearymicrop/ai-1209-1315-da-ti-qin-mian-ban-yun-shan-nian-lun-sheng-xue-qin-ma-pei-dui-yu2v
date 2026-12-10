"""Wolf-tone resonance anomaly isolation engine with seasoned vintage wood preservation."""

from __future__ import annotations

from decimal import Decimal

from cello_bridge.acoust_norm.contracts import DECIMAL_CTX
from cello_bridge.luthier_fold.contracts import (
    AtelierShardStats,
    LuthierFoldSummary,
    ScoredPairCandidate,
)
from cello_bridge.pair_accum.contracts import PairModelWeights
from cello_bridge.workshop_db.contracts import AcousticRelease, WolfQuarantineEntry

from .contracts import (
    ArbitratedPairItem,
    AtelierWolfVerdict,
    WolfArbitrationOutput,
    WolfPolicyLimits,
)


class WolfToneArbiter:
    """Downweights or isolates wolf-tone anomalous ateliers while preserving seasoned vintage pairs."""

    def __init__(self, limits: WolfPolicyLimits) -> None:
        self._limits = limits

    @classmethod
    def from_release(cls, release: AcousticRelease) -> WolfToneArbiter:
        raw = release.policy_config.get("wolf_policy", {})
        if not isinstance(raw, dict):
            raw = {}
        limits = WolfPolicyLimits(
            release_id=release.release_id,
            downweight_wolf_avg=float(raw.get("downweight_wolf_avg", 0.36)),
            isolate_wolf_avg=float(raw.get("isolate_wolf_avg", 0.62)),
            dampen_ratio=float(raw.get("dampen_ratio", 0.25)),
            vintage_age_min=int(raw.get("vintage_age_min", 40)),
            max_vintage_wolf=float(raw.get("max_vintage_wolf", 0.16)),
        )
        return cls(limits)

    @property
    def limits(self) -> WolfPolicyLimits:
        return self._limits

    def is_vintage_protected(self, cand: ScoredPairCandidate) -> bool:
        """Identify aged, acoustically clean vintage spruce pairs eligible for long-tail retention."""
        return (
            cand.wood_age_yrs >= self._limits.vintage_age_min
            and cand.wolf_tone_idx <= self._limits.max_vintage_wolf
        )

    def arbitrate(
        self,
        fold_summary: LuthierFoldSummary,
        model_weights: PairModelWeights | None = None,
    ) -> WolfArbitrationOutput:
        """Apply atelier wolf-tone screening and deterministic vintage-protected ranking."""
        if fold_summary.release_id != self._limits.release_id:
            raise ValueError(
                f"Fold release '{fold_summary.release_id}' mismatches arbiter '{self._limits.release_id}'"
            )
        if model_weights is not None and model_weights.release_id != self._limits.release_id:
            raise ValueError(
                f"Model weights release '{model_weights.release_id}' mismatches arbiter '{self._limits.release_id}'"
            )

        vintage_by_atelier: dict[str, list[str]] = {}
        for cand in fold_summary.ranked_pairs:
            if self.is_vintage_protected(cand):
                vintage_by_atelier.setdefault(cand.atelier_id, []).append(cand.pair_sku)

        verdicts: dict[str, AtelierWolfVerdict] = {}
        atelier_weights: dict[str, float] = {}
        quarantines: list[WolfQuarantineEntry] = []

        for atelier_id, shard in sorted(fold_summary.atelier_shards.items()):
            v_skus = tuple(sorted(vintage_by_atelier.get(atelier_id, ())))
            verdict = self._rule_atelier(shard, v_skus)
            verdicts[atelier_id] = verdict
            atelier_weights[atelier_id] = verdict.weight_factor
            if verdict.ruling in {"DOWNWEIGHTED", "ISOLATED"}:
                quarantines.append(
                    WolfQuarantineEntry(
                        atelier_id=atelier_id,
                        release_id=self._limits.release_id,
                        flag_reason=verdict.flag_reason,
                        mean_wolf_idx=verdict.mean_wolf_idx,
                        pair_total=shard.pair_count,
                        vintage_kept=v_skus,
                    )
                )

        items: list[ArbitratedPairItem] = []
        vintage_count = 0
        for cand in fold_summary.ranked_pairs:
            verd = verdicts.get(cand.atelier_id)
            base_factor = verd.weight_factor if verd else 1.0
            base_ruling = verd.ruling if verd else "CLEAR"

            if self.is_vintage_protected(cand):
                factor = 1.0
                tag = "VINTAGE_KEPT"
                vintage_count += 1
            elif cand.wolf_tone_idx >= self._limits.isolate_wolf_avg:
                factor = 0.0
                tag = "ISOLATED"
            else:
                factor = base_factor
                tag = base_ruling

            factor_dec = DECIMAL_CTX.create_decimal(repr(factor))
            final_dec = DECIMAL_CTX.multiply(cand.score_dec, factor_dec)
            items.append(
                ArbitratedPairItem(
                    pair_sku=cand.pair_sku,
                    atelier_id=cand.atelier_id,
                    release_id=self._limits.release_id,
                    base_score_float=cand.score_float,
                    final_score_dec=final_dec,
                    final_score_float=float(final_dec),
                    applied_factor=factor,
                    outcome_tag=tag,
                    wood_age_yrs=cand.wood_age_yrs,
                    wolf_tone_idx=cand.wolf_tone_idx,
                )
            )

        ordered = sorted(
            items,
            key=lambda x: (
                1 if x.outcome_tag == "ISOLATED" else 0,
                -x.final_score_dec,
                x.atelier_id,
                x.pair_sku,
            ),
        )
        ranked = [entry._replace(final_rank=idx) for idx, entry in enumerate(ordered, start=1)]
        return WolfArbitrationOutput(
            release_id=self._limits.release_id,
            verdicts=verdicts,
            atelier_weights=atelier_weights,
            ranked_matches=ranked,
            quarantine_entries=quarantines,
            vintage_kept_count=vintage_count,
        )

    def _rule_atelier(self, shard: AtelierShardStats, vintage_skus: tuple[str, ...]) -> AtelierWolfVerdict:
        avg_wolf = shard.mean_wolf_float
        if avg_wolf >= self._limits.isolate_wolf_avg:
            return AtelierWolfVerdict(
                atelier_id=shard.atelier_id,
                release_id=self._limits.release_id,
                ruling="ISOLATED",
                weight_factor=0.0,
                mean_wolf_idx=avg_wolf,
                flag_reason="SEVERE_WOLF_RESONANCE",
                vintage_skus=vintage_skus,
            )
        if avg_wolf >= self._limits.downweight_wolf_avg:
            return AtelierWolfVerdict(
                atelier_id=shard.atelier_id,
                release_id=self._limits.release_id,
                ruling="DOWNWEIGHTED",
                weight_factor=self._limits.dampen_ratio,
                mean_wolf_idx=avg_wolf,
                flag_reason="ELEVATED_WOLF_INDEX",
                vintage_skus=vintage_skus,
            )
        return AtelierWolfVerdict(
            atelier_id=shard.atelier_id,
            release_id=self._limits.release_id,
            ruling="CLEAR",
            weight_factor=1.0,
            mean_wolf_idx=avg_wolf,
            flag_reason="ACOUSTIC_NOMINAL",
            vintage_skus=vintage_skus,
        )
