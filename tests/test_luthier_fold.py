"""Unit tests for M3 luthier_fold Decimal pairwise tree fusion and deterministic tiebreaks."""

from __future__ import annotations

import unittest
from decimal import Decimal

from cello_bridge.acoust_norm import NormalizedPairTray, NormalizedPairVec
from cello_bridge.luthier_fold import LuthierDecimalFolder


def _pvec(
    sku: str,
    atelier: str,
    quad: tuple[str, str, str, str],
    wolf: float = 0.06,
    age: int = 28,
    valid: bool = True,
) -> NormalizedPairVec:
    dims = ("grain_pitch_mm", "sound_vel_kms", "bridge_arch_mm", "damping_q_inv")
    zd = {d: Decimal(v) for d, v in zip(dims, quad)}
    return NormalizedPairVec(
        pair_sku=sku,
        atelier_id=atelier,
        release_id="cremona-r1",
        z_dec=zd,
        z_float={d: float(v) for d, v in zd.items()},
        wood_age_yrs=age,
        wolf_tone_idx=wolf,
        resonance_ref=Decimal("0.85"),
        valid_slot=valid,
    )


class TestLuthierDecimalFolder(unittest.TestCase):
    def setUp(self) -> None:
        self.weights = {
            "grain_pitch_mm": "-0.25",
            "sound_vel_kms": "0.50",
            "bridge_arch_mm": "0.25",
            "damping_q_inv": "-0.50",
        }
        self.folder = LuthierDecimalFolder("cremona-r1", self.weights)

    def test_high_precision_decimal_dot_product(self) -> None:
        vec = _pvec("CB-1", "ATL-A", ("-2", "4", "2", "-1"))
        scored = self.folder.score_pair(vec)
        self.assertIsNotNone(scored)
        assert scored is not None
        # (-0.25)(-2) + 0.5(4) + 0.25(2) + (-0.5)(-1) = 0.5 + 2.0 + 0.5 + 0.5 = 3.5
        self.assertEqual(scored.score_dec, Decimal("3.50"))

    def test_deterministic_tiebreak_by_atelier_then_pair_sku(self) -> None:
        vecs = [
            _pvec("CB-B", "ATL-2", ("0", "2", "0", "0")),
            _pvec("CB-A", "ATL-2", ("0", "2", "0", "0")),
            _pvec("CB-Z", "ATL-1", ("0", "2", "0", "0")),
        ]
        r_fwd = self.folder.fold_tray(NormalizedPairTray("cremona-r1", "f", vecs))
        r_rev = self.folder.fold_tray(NormalizedPairTray("cremona-r1", "r", list(reversed(vecs))))
        expected = ["CB-Z", "CB-A", "CB-B"]
        self.assertEqual([c.pair_sku for c in r_fwd.ranked_pairs], expected)
        self.assertEqual([c.pair_sku for c in r_rev.ranked_pairs], expected)

    def test_masked_slots_contribute_zero_to_total_and_count(self) -> None:
        ok = _pvec("CB-OK", "ATL-A", ("0", "2", "0", "0"), valid=True)
        pad = _pvec("", "ATL-A", ("99", "99", "99", "99"), valid=False)
        r_clean = self.folder.fold_tray(NormalizedPairTray("cremona-r1", "c", [ok]))
        r_pad = self.folder.fold_tray(NormalizedPairTray("cremona-r1", "p", [ok, pad]))
        self.assertEqual(r_clean.valid_count, 1)
        self.assertEqual(r_pad.valid_count, 1)
        self.assertEqual(r_pad.masked_count, 1)
        self.assertEqual(r_clean.total_score_dec, r_pad.total_score_dec)

    def test_pairwise_tree_fusion_invariant_under_splitting_and_reordering(self) -> None:
        vecs = [_pvec(f"CB-{i}", f"ATL-{i % 2}", (str(-i), str(i + 1), "1", str(-0.5 * i))) for i in range(6)]
        full = self.folder.fold_tray(NormalizedPairTray("cremona-r1", "full", vecs))
        singles = [NormalizedPairTray("cremona-r1", f"s{i}", [v]) for i, v in enumerate(vecs)]
        m_fwd = self.folder.fold_trays(singles)
        m_rev = self.folder.fold_trays(list(reversed(singles)))
        self.assertEqual(full.total_score_dec, m_fwd.total_score_dec)
        self.assertEqual(full.total_score_dec, m_rev.total_score_dec)
        self.assertEqual([c.pair_sku for c in full.ranked_pairs], [c.pair_sku for c in m_rev.ranked_pairs])

    def test_atelier_shard_fusion_preserves_mean_wolf_and_score_std(self) -> None:
        v1 = _pvec("P1", "ATL-X", ("0", "2", "0", "0"), wolf=0.10, age=20)
        v2 = _pvec("P2", "ATL-X", ("0", "6", "0", "0"), wolf=0.50, age=52)
        res = self.folder.fold_trays([
            NormalizedPairTray("cremona-r1", "t1", [v1]),
            NormalizedPairTray("cremona-r1", "t2", [v2]),
        ])
        sh = res.atelier_shards["ATL-X"]
        self.assertEqual(sh.pair_count, 2)
        self.assertAlmostEqual(sh.mean_wolf_float, 0.30, places=12)
        self.assertEqual(sh.max_wood_age, 52)
        # Scores are 1.0 and 3.0 -> std = 1.0
        self.assertAlmostEqual(self.folder.atelier_score_std(sh), 1.0, places=12)

    def test_empty_tray_list_returns_zero_summary(self) -> None:
        empty = self.folder.fold_trays([])
        self.assertEqual(empty.valid_count, 0)
        self.assertEqual(empty.total_score_dec, Decimal(0))

    def test_rejects_mismatched_release_tray(self) -> None:
        with self.assertRaises(ValueError):
            self.folder.fold_tray(NormalizedPairTray("cremona-r2", "bad", []))


if __name__ == "__main__":
    unittest.main()
