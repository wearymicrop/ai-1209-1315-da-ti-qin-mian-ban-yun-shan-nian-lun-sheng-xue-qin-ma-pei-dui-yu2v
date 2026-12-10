"""Unit tests for M4 pair_accum Decimal pairwise gradient accumulation and release isolation."""

from __future__ import annotations

import unittest
from decimal import Decimal

from cello_bridge.acoust_norm import NormalizedPairTray, NormalizedPairVec
from cello_bridge.pair_accum import PairWeightAccumulator, ReleaseDriftError
from cello_bridge.workshop_db import CkptRecord


def _vec(
    sku: str,
    quad: tuple[str, str, str, str],
    ref: str,
    rel: str = "cremona-r1",
    valid: bool = True,
) -> NormalizedPairVec:
    dims = ("grain_pitch_mm", "sound_vel_kms", "bridge_arch_mm", "damping_q_inv")
    zd = {d: Decimal(v) for d, v in zip(dims, quad)}
    return NormalizedPairVec(
        pair_sku=sku,
        atelier_id="ATL-CR",
        release_id=rel,
        z_dec=zd,
        z_float={d: float(v) for d, v in zd.items()},
        wood_age_yrs=30,
        wolf_tone_idx=0.06,
        resonance_ref=Decimal(ref),
        valid_slot=valid,
    )


class TestPairWeightAccumulator(unittest.TestCase):
    def setUp(self) -> None:
        self.init_w = {
            "grain_pitch_mm": "-0.24",
            "sound_vel_kms": "0.45",
            "bridge_arch_mm": "0.21",
            "damping_q_inv": "-0.32",
        }

    def test_single_pair_reversed_and_full_batch_yield_identical_decimal_weights(self) -> None:
        vecs = [
            _vec("CB-1", ("-1.2", "1.5", "0.4", "-0.9"), "0.92"),
            _vec("CB-2", ("0.8", "-0.6", "-0.3", "1.1"), "0.64"),
            _vec("CB-3", ("-0.5", "0.9", "1.2", "-0.4"), "0.86"),
            _vec("CB-4", ("1.4", "-1.1", "-0.8", "0.7"), "0.58"),
        ]
        acc_full = PairWeightAccumulator("cremona-r1", self.init_w, step_alpha=0.06, norm_cap=2.0)
        acc_full.stage_tray(NormalizedPairTray("cremona-r1", "full", vecs))
        rec_full = acc_full.commit_step()

        acc_rev = PairWeightAccumulator("cremona-r1", self.init_w, step_alpha=0.06, norm_cap=2.0)
        for i, v in enumerate(reversed(vecs)):
            acc_rev.stage_tray(NormalizedPairTray("cremona-r1", f"t{i}", [v]))
        rec_rev = acc_rev.commit_step()

        self.assertEqual(rec_full.pairs_applied, rec_rev.pairs_applied)
        self.assertEqual(rec_full.weights_str, rec_rev.weights_str)

    def test_release_drift_raises_and_switch_release_purges_pending(self) -> None:
        acc = PairWeightAccumulator("cremona-r1", self.init_w)
        acc.stage_tray(NormalizedPairTray("cremona-r1", "t1", [_vec("CB-1", ("-1", "1", "0", "-1"), "0.9")]))
        self.assertEqual(acc.pending_pair_count, 1)

        with self.assertRaises(ReleaseDriftError):
            acc.stage_tray(NormalizedPairTray("cremona-r2", "t2", [_vec("CB-2", ("1", "1", "1", "1"), "0.8", rel="cremona-r2")]))

        acc.switch_release("cremona-r2", self.init_w)
        self.assertEqual(acc.release_id, "cremona-r2")
        self.assertEqual(acc.pending_pair_count, 0)

    def test_blank_pads_do_not_dilute_mean_gradient(self) -> None:
        ok = _vec("CB-1", ("-1", "2", "1", "-1"), "0.9", valid=True)
        pad = _vec("", ("99", "99", "99", "99"), "99", valid=False)

        a1 = PairWeightAccumulator("cremona-r1", self.init_w)
        a1.stage_tray(NormalizedPairTray("cremona-r1", "a", [ok]))
        r1 = a1.commit_step()

        a2 = PairWeightAccumulator("cremona-r1", self.init_w)
        a2.stage_tray(NormalizedPairTray("cremona-r1", "b", [ok, pad]))
        r2 = a2.commit_step()

        self.assertEqual(r2.pads_ignored, 1)
        self.assertEqual(r1.weights_str, r2.weights_str)

    def test_l2_norm_clipping_caps_step_length(self) -> None:
        huge = _vec("CB-HUGE", ("30", "30", "30", "-30"), "0.1")
        acc = PairWeightAccumulator("cremona-r1", self.init_w, step_alpha=0.1, norm_cap=0.5)
        acc.stage_tray(NormalizedPairTray("cremona-r1", "h", [huge]))
        rec = acc.commit_step()
        self.assertTrue(rec.was_clipped)
        self.assertGreater(rec.grad_l2_norm, 0.5)
        step_sq = sum((rec.weights_float[d] - float(self.init_w[d])) ** 2 for d in self.init_w)
        self.assertAlmostEqual(step_sq ** 0.5, 0.05, places=12)

    def test_zero_atelier_weight_ignores_isolated_atelier(self) -> None:
        acc = PairWeightAccumulator("cremona-r1", self.init_w)
        n = acc.stage_tray(
            NormalizedPairTray("cremona-r1", "iso", [_vec("CB-1", ("1", "1", "1", "1"), "0.5")]),
            atelier_weights={"ATL-CR": 0.0},
        )
        self.assertEqual(n, 0)
        rec = acc.commit_step()
        self.assertEqual(rec.pairs_applied, 0)

    def test_apply_ckpt_restores_weights_and_clears_dirty_stage(self) -> None:
        acc = PairWeightAccumulator("cremona-r1", self.init_w)
        acc.stage_tray(NormalizedPairTray("cremona-r1", "t1", [_vec("CB-1", ("-1", "1", "0", "-1"), "0.9")]))
        acc.commit_step()
        ckpt = acc.make_ckpt("ck-1", pair_count=1)

        acc.stage_tray(NormalizedPairTray("cremona-r1", "dirty", [_vec("CB-9", ("9", "9", "9", "9"), "0.1")]))
        self.assertEqual(acc.pending_pair_count, 1)
        acc.apply_ckpt(ckpt)
        self.assertEqual(acc.pending_pair_count, 0)
        self.assertEqual(acc.step_index, ckpt.step_index)

    def test_apply_ckpt_rejects_mismatched_release(self) -> None:
        acc = PairWeightAccumulator("cremona-r1", self.init_w)
        bad = CkptRecord("ck-x", "cremona-r2", 1, 2, self.init_w, "LIVE")
        with self.assertRaises(ReleaseDriftError):
            acc.apply_ckpt(bad)


if __name__ == "__main__":
    unittest.main()
