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
    VintageAdjudication,
    WolfArbitrationOutput,
    WolfPolicyLimits,
)

# Outcome tags that are hard-excluded from selection and pinned to the ranking tail.
ISOLATED_TAG = "ISOLATED"
VINTAGE_KEPT_TAG = "VINTAGE_KEPT"
VINTAGE_SUSPECT_TAG = "VINTAGE_SUSPECT"

_DEC_ONE = Decimal(1)


def ranking_value(base_score_dec: Decimal, factor: Decimal) -> Decimal:
    """Sign-safe discounted ranking value.

    The raw arbitration score ``base * factor`` is the reconciled adjusted score
    and stays unchanged. It is not safe as a *ranking* key when model scores are
    signed: for a negative score, multiplying by ``factor < 1`` moves the value
    toward zero, so a low-score pair could overtake a cleaner (less negative)
    pair after being downweighted.

    The ranking value applies the discount as a monotone penalty that can never
    improve a pair's standing relative to its base score::

        base >= 0 -> factor * base            (ordinary suppression)
        base <  0 -> base - (1-factor)*|base| (push further down, never toward 0)

    For ``factor == 1`` the value is exactly the base score, so full-weight
    pairs keep the canonical model ordering.
    """
    if base_score_dec >= 0:
        return DECIMAL_CTX.multiply(base_score_dec, factor)
    discount = DECIMAL_CTX.multiply(
        DECIMAL_CTX.subtract(_DEC_ONE, factor), base_score_dec.copy_abs()
    )
    return DECIMAL_CTX.subtract(base_score_dec, discount)


def ranking_sort_key(item: ArbitratedPairItem) -> tuple[int, Decimal, str, str]:
    """Canonical deterministic ranking key: isolation pin, safe score desc, ties."""
    return (
        1 if item.outcome_tag == ISOLATED_TAG else 0,
        -item.rank_score_dec,
        item.atelier_id,
        item.pair_sku,
    )


def ranking_order_is_canonical(output: WolfArbitrationOutput) -> bool:
    """Verify ranks are contiguous and the emitted order matches the ruling key."""
    items = output.ranked_matches
    if [item.final_rank for item in items] != list(range(1, len(items) + 1)):
        return False
    keys = [ranking_sort_key(item) for item in items]
    return all(keys[i] <= keys[i + 1] for i in range(len(keys) - 1))


class WolfToneArbiter:
    """Downweights or isolates wolf-tone anomalous ateliers while preserving seasoned vintage pairs."""

    def __init__(self, limits: WolfPolicyLimits) -> None:
        self._limits = limits

    @classmethod
    def from_release(cls, release: AcousticRelease) -> WolfToneArbiter:
        raw = release.policy_config.get("wolf_policy", {})
        if not isinstance(raw, dict):
            raw = {}
        dampen = float(raw.get("dampen_ratio", 0.25))
        limits = WolfPolicyLimits(
            release_id=release.release_id,
            downweight_wolf_avg=float(raw.get("downweight_wolf_avg", 0.36)),
            isolate_wolf_avg=float(raw.get("isolate_wolf_avg", 0.62)),
            dampen_ratio=dampen,
            vintage_age_min=int(raw.get("vintage_age_min", 40)),
            max_vintage_wolf=float(raw.get("max_vintage_wolf", 0.16)),
            suspect_vintage_factor=float(raw.get("suspect_vintage_factor", dampen)),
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

    def is_suspect_vintage(self, cand: ScoredPairCandidate) -> bool:
        """Aged pairs in the ambiguous wolf band: above clean-vintage ceiling, below hard isolation."""
        return (
            cand.wood_age_yrs >= self._limits.vintage_age_min
            and self._limits.max_vintage_wolf < cand.wolf_tone_idx < self._limits.isolate_wolf_avg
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
        pair_weights: dict[tuple[str, str], float] = {}
        adjudications: list[VintageAdjudication] = []
        vintage_count = 0
        suspect_count = 0

        for cand in fold_summary.ranked_pairs:
            verd = verdicts.get(cand.atelier_id)
            base_factor = verd.weight_factor if verd else 1.0
            base_ruling = verd.ruling if verd else "CLEAR"
            atelier_mean = verd.mean_wolf_idx if verd else 0.0

            factor, tag, adjudication = self._rule_pair(
                cand=cand,
                base_factor=base_factor,
                base_ruling=base_ruling,
                atelier_mean=atelier_mean,
            )

            if tag == VINTAGE_KEPT_TAG:
                vintage_count += 1
            if adjudication is not None:
                adjudications.append(adjudication)
                if adjudication.decision.startswith("VINTAGE_SUSPECT"):
                    suspect_count += 1

            factor_dec = DECIMAL_CTX.create_decimal(repr(factor))
            final_dec = DECIMAL_CTX.multiply(cand.score_dec, factor_dec)
            rank_dec = ranking_value(cand.score_dec, factor_dec)
            item = ArbitratedPairItem(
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
                base_score_dec=cand.score_dec,
                rank_score_dec=rank_dec,
            )
            items.append(item)
            # The ruling factor is the one and only weight-update multiplier for this pair.
            pair_weights[(cand.atelier_id, cand.pair_sku)] = factor

        ordered = sorted(items, key=ranking_sort_key)
        ranked = [entry._replace(final_rank=idx) for idx, entry in enumerate(ordered, start=1)]
        output = WolfArbitrationOutput(
            release_id=self._limits.release_id,
            verdicts=verdicts,
            atelier_weights=atelier_weights,
            ranked_matches=ranked,
            quarantine_entries=quarantines,
            vintage_kept_count=vintage_count,
            pair_weights=pair_weights,
            vintage_adjudications=tuple(adjudications),
            suspect_vintage_count=suspect_count,
        )
        return output

    def _rule_pair(
        self,
        cand: ScoredPairCandidate,
        base_factor: float,
        base_ruling: str,
        atelier_mean: float,
    ) -> tuple[float, str, VintageAdjudication | None]:
        """Resolve the per-pair ruling factor, tag, and optional aged-material adjudication."""
        limits = self._limits
        age_qualified = cand.wood_age_yrs >= limits.vintage_age_min

        # 1) Qualified old material: aged AND individually acoustically clean.
        #    Full retention overrides any workshop-level downweight/isolation; the
        #    VINTAGE_KEPT tag and count already record this routine ruling.
        if self.is_vintage_protected(cand):
            return 1.0, VINTAGE_KEPT_TAG, None

        # 2) Severe individual wolf resonance: hard pair-level isolation regardless of age.
        if cand.wolf_tone_idx >= limits.isolate_wolf_avg:
            if age_qualified:
                adj = VintageAdjudication(
                    pair_sku=cand.pair_sku,
                    atelier_id=cand.atelier_id,
                    release_id=limits.release_id,
                    wood_age_yrs=cand.wood_age_yrs,
                    wolf_tone_idx=cand.wolf_tone_idx,
                    atelier_ruling=base_ruling,
                    atelier_mean_wolf=atelier_mean,
                    decision="VINTAGE_SEVERE_ISOLATED",
                    outcome_tag=ISOLATED_TAG,
                    applied_factor=0.0,
                    reason_code="VINTAGE_SEVERE_PAIR_WOLF",
                    basis=(
                        f"age={cand.wood_age_yrs}>={limits.vintage_age_min}",
                        f"wolf={cand.wolf_tone_idx:.4f}>={limits.isolate_wolf_avg:.2f}",
                        f"atelier={base_ruling}:mean_wolf={atelier_mean:.4f}",
                        "ruling=ISOLATED factor=0; age does not exempt severe wolf resonance; "
                        "pair pinned to ranking tail and excluded from weight updates",
                    ),
                )
                return 0.0, ISOLATED_TAG, adj
            return 0.0, ISOLATED_TAG, None

        # 3) Suspicious old material: aged but wolf sits in the ambiguous band.
        #    The system adjudicates a middle path instead of blind admission or
        #    blanket detention: probationary downweighted retention, capped by
        #    the workshop ruling (an isolated workshop detains the pair).
        if self.is_suspect_vintage(cand):
            probation = min(limits.suspect_vintage_factor, base_factor)
            band = (
                f"wolf={cand.wolf_tone_idx:.4f} in "
                f"({limits.max_vintage_wolf:.2f},{limits.isolate_wolf_avg:.2f})"
            )
            if probation <= 0.0:
                adj = VintageAdjudication(
                    pair_sku=cand.pair_sku,
                    atelier_id=cand.atelier_id,
                    release_id=limits.release_id,
                    wood_age_yrs=cand.wood_age_yrs,
                    wolf_tone_idx=cand.wolf_tone_idx,
                    atelier_ruling=base_ruling,
                    atelier_mean_wolf=atelier_mean,
                    decision="VINTAGE_SUSPECT_DETAINED",
                    outcome_tag=ISOLATED_TAG,
                    applied_factor=0.0,
                    reason_code="SUSPECT_VINTAGE_WORKSHOP_ISOLATED",
                    basis=(
                        f"age={cand.wood_age_yrs}>={limits.vintage_age_min}",
                        band,
                        f"atelier={base_ruling}:mean_wolf={atelier_mean:.4f}>="
                        f"{limits.isolate_wolf_avg:.2f}",
                        "ruling=DETAINED factor=0; suspicious old pair in a severely isolated workshop "
                        "stays on the audit ledger but out of ranking selection and weight updates",
                    ),
                )
                return 0.0, ISOLATED_TAG, adj

            adj = VintageAdjudication(
                pair_sku=cand.pair_sku,
                atelier_id=cand.atelier_id,
                release_id=limits.release_id,
                wood_age_yrs=cand.wood_age_yrs,
                wolf_tone_idx=cand.wolf_tone_idx,
                atelier_ruling=base_ruling,
                atelier_mean_wolf=atelier_mean,
                decision="VINTAGE_SUSPECT_PROBATION",
                outcome_tag=VINTAGE_SUSPECT_TAG,
                applied_factor=probation,
                reason_code="SUSPECT_VINTAGE_PROBATION",
                basis=(
                    f"age={cand.wood_age_yrs}>={limits.vintage_age_min}",
                    band,
                    f"atelier={base_ruling}:mean_wolf={atelier_mean:.4f}; "
                    f"probation_cap={limits.suspect_vintage_factor} workshop_factor={base_factor}",
                    f"ruling=PROBATION factor={probation}; retained on the ranking board to avoid missing "
                    "rare old material, with ranking penalty and gradient both dampened to contain wolf leakage",
                ),
            )
            return probation, VINTAGE_SUSPECT_TAG, adj

        # 4) Ordinary pair: inherit the workshop-level ruling factor.
        return base_factor, base_ruling, None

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
