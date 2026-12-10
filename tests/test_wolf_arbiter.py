"""Unit tests for M5 wolf_arbiter anomaly isolation and seasoned vintage wood preservation."""

from __future__ import annotations

import unittest
from decimal import Decimal

from cello_bridge.luthier_fold import (
    AtelierShardStats,
    LuthierFoldSummary,
    ScoredPairCandidate,
)
from cello_bridge.wolf_arbiter import WolfPolicyLimits, WolfToneArbiter


def _make_fold(
    cands: list[ScoredPairCandidate],
    shards: dict[str, AtelierShardStats],
    rel: str = "cremona-r1",
) -> LuthierFoldSummary:
    total = sum((c.score_dec for c in cands), Decimal(0))
    return LuthierFoldSummary(
        release_id=rel,
        valid_count=len(cands),
        masked_count=0,
        total_score_dec=total,
        mean_score_float=float(total / Decimal(max(1, len(cands)))),
        ranked_pairs=cands,
        atelier_shards=shards,
    )


class TestWolfToneArbiter(unittest.TestCase):
    def setUp(self) -> None:
        self.limits = WolfPolicyLimits(
            release_id="cremona-r1",
            downweight_wolf_avg=0.36,
            isolate_wolf_avg=0.62,
            dampen_ratio=0.25,
            vintage_age_min=40,
            max_vintage_wolf=0.16,
        )
        self.arbiter = WolfToneArbiter(self.limits)

    def test_clear_atelier_retains_full_weight(self) -> None:
        c1 = ScoredPairCandidate("CB-1", "ATL-OK", "cremona-r1", Decimal("2.0"), 2.0, Decimal("0"), 25, 0.06, 1)
        s1 = AtelierShardStats("ATL-OK", "cremona-r1", 1, Decimal("2.0"), Decimal("0"), Decimal("0"), Decimal("0.06"), 25)
        out = self.arbiter.arbitrate(_make_fold([c1], {"ATL-OK": s1}))
        self.assertEqual(out.verdicts["ATL-OK"].ruling, "CLEAR")
        self.assertEqual(out.atelier_weights["ATL-OK"], 1.0)
        self.assertEqual(len(out.quarantine_entries), 0)

    def test_elevated_wolf_atelier_is_downweighted(self) -> None:
        c1 = ScoredPairCandidate("CB-W1", "ATL-DAMP", "cremona-r1", Decimal("2.0"), 2.0, Decimal("0"), 18, 0.42, 1)
        s1 = AtelierShardStats("ATL-DAMP", "cremona-r1", 1, Decimal("2.0"), Decimal("0"), Decimal("0"), Decimal("0.42"), 18)
        out = self.arbiter.arbitrate(_make_fold([c1], {"ATL-DAMP": s1}))
        self.assertEqual(out.verdicts["ATL-DAMP"].ruling, "DOWNWEIGHTED")
        self.assertAlmostEqual(out.ranked_matches[0].final_score_float, 0.5, places=12)

    def test_isolated_wolf_atelier_preserves_vintage_aged_spruce_pair(self) -> None:
        wolf_bad = ScoredPairCandidate("CB-WOLF", "ATL-KILN", "cremona-r1", Decimal("1.0"), 1.0, Decimal("0"), 6, 0.85, 2)
        vintage = ScoredPairCandidate("CB-VINT", "ATL-KILN", "cremona-r1", Decimal("3.0"), 3.0, Decimal("0"), 55, 0.09, 1)
        # Atelier average wolf = 0.70 -> ISOLATED
        s1 = AtelierShardStats("ATL-KILN", "cremona-r1", 2, Decimal("1.0"), Decimal("2.0"), Decimal("4.0"), Decimal("1.40"), 55)
        out = self.arbiter.arbitrate(_make_fold([vintage, wolf_bad], {"ATL-KILN": s1}))

        self.assertEqual(out.verdicts["ATL-KILN"].ruling, "ISOLATED")
        self.assertEqual(out.vintage_kept_count, 1)
        self.assertEqual(out.ranked_matches[0].pair_sku, "CB-VINT")
        self.assertEqual(out.ranked_matches[0].outcome_tag, "VINTAGE_KEPT")
        self.assertEqual(out.ranked_matches[0].applied_factor, 1.0)
        self.assertEqual(out.ranked_matches[1].outcome_tag, "ISOLATED")
        self.assertEqual(out.ranked_matches[1].final_score_dec, Decimal("0"))

    def test_aged_spruce_with_severe_wolf_is_not_vintage_protected(self) -> None:
        bad_old = ScoredPairCandidate("CB-OLD-BAD", "ATL-KILN", "cremona-r1", Decimal("2.0"), 2.0, Decimal("0"), 60, 0.65, 1)
        self.assertFalse(self.arbiter.is_vintage_protected(bad_old))

    def test_young_clean_pair_not_marked_vintage(self) -> None:
        young = ScoredPairCandidate("CB-YOUNG", "ATL-OK", "cremona-r1", Decimal("2.0"), 2.0, Decimal("0"), 15, 0.04, 1)
        self.assertFalse(self.arbiter.is_vintage_protected(young))

    def test_quarantine_entry_logs_vintage_kept_skus(self) -> None:
        vintage = ScoredPairCandidate("CB-V99", "ATL-KILN", "cremona-r1", Decimal("2.5"), 2.5, Decimal("0"), 50, 0.08, 1)
        s1 = AtelierShardStats("ATL-KILN", "cremona-r1", 1, Decimal("2.5"), Decimal("0"), Decimal("0"), Decimal("0.70"), 50)
        out = self.arbiter.arbitrate(_make_fold([vintage], {"ATL-KILN": s1}))
        self.assertEqual(len(out.quarantine_entries), 1)
        self.assertEqual(out.quarantine_entries[0].vintage_kept, ("CB-V99",))

    def test_rejects_mismatched_release_summary(self) -> None:
        with self.assertRaises(ValueError):
            self.arbiter.arbitrate(_make_fold([], {}, rel="cremona-r2"))


if __name__ == "__main__":
    unittest.main()
