"""Unit tests for M7 tone_audit five-mode rearrangement parity, reconciliation, and benchmark."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from cello_bridge.acoust_norm import AcousticAnchorNormalizer
from cello_bridge.luthier_fold import LuthierDecimalFolder
from cello_bridge.spruce_intake import SprucePairIntake
from cello_bridge.tone_audit import ToneEquivalenceAuditor
from cello_bridge.wolf_arbiter import WolfToneArbiter
from cello_bridge.workshop_db import AcousticRelease


def _load_cello_fixture() -> tuple[AcousticRelease, list[dict[str, object]]]:
    data_root = Path(__file__).resolve().parents[1] / "data"
    pol = json.loads((data_root / "cello_policy.json").read_text(encoding="utf-8"))
    cfg = pol["releases"]["cremona-r1"]
    rel = AcousticRelease(
        release_id="cremona-r1",
        release_rev=1,
        horizon_unix=int(cfg["horizon_unix"]),
        base_weights={k: str(v) for k, v in cfg["base_weights"].items()},
        policy_config=cfg,
        is_current=True,
    )
    pairs = json.loads((data_root / "cello_batches.json").read_text(encoding="utf-8"))["pairs"]
    return rel, pairs


class TestToneEquivalenceAuditor(unittest.TestCase):
    def setUp(self) -> None:
        self.rel, self.pairs = _load_cello_fixture()
        self.auditor = ToneEquivalenceAuditor(self.rel, tol=1e-12)

    def test_five_way_rearrangement_audit_aligns_all_modes(self) -> None:
        rep = self.auditor.run_five_way_audit(self.pairs, tray_width=3, seed=1315)
        self.assertTrue(rep.all_aligned)
        self.assertTrue(rep.order_invariant)
        self.assertEqual(len(rep.traces), 5)
        self.assertLessEqual(rep.peak_score_gap, 1e-12)
        self.assertLessEqual(rep.peak_weight_gap, 1e-12)

    def test_five_way_audit_stable_across_multiple_shuffle_seeds(self) -> None:
        r1 = self.auditor.run_five_way_audit(self.pairs, tray_width=2, seed=11)
        r2 = self.auditor.run_five_way_audit(self.pairs, tray_width=4, seed=2027)
        self.assertTrue(r1.all_aligned)
        self.assertTrue(r2.all_aligned)
        self.assertEqual(r1.traces[0].sku_order, r2.traces[0].sku_order)

    def test_extreme_precision_probe_handles_offset_and_exponents(self) -> None:
        probe = self.auditor.check_extreme_precision()
        self.assertTrue(probe["all_aligned"])
        self.assertTrue(probe["all_finite"])
        self.assertTrue(probe["zero_variance_guarded"])
        self.assertAlmostEqual(probe["offset_variance"], 2.0, places=12)

    def test_audit_arbitration_conserves_pairs_and_factors(self) -> None:
        intake = SprucePairIntake.from_release(self.rel)
        norm = AcousticAnchorNormalizer.from_release(self.rel)
        folder = LuthierDecimalFolder(self.rel.release_id, self.rel.base_weights)
        arbiter = WolfToneArbiter.from_release(self.rel)

        tray = intake.load_tray(self.pairs)
        normed = norm.transform_tray(tray)
        folded = folder.fold_tray(normed)
        arb = arbiter.arbitrate(folded)
        summary = self.auditor.audit_arbitration(folded, arb)

        self.assertTrue(summary.factor_consistent)
        self.assertEqual(summary.folded_pairs, summary.arbitrated_pairs)
        self.assertGreaterEqual(summary.vintage_kept, 2)
        self.assertGreaterEqual(summary.isolated_pairs, 1)

    def test_measure_benchmark_reports_positive_throughput_and_peak_kb(self) -> None:
        res = self.auditor.measure_benchmark(total_pairs=120, tray_count=6)
        self.assertEqual(res.pairs_processed, 120)
        self.assertGreater(res.pairs_per_sec, 0.0)
        self.assertGreaterEqual(res.p95_tray_ms, 0.0)
        self.assertGreater(res.peak_mem_kb, 0.0)

    def test_empty_pair_list_audit_succeeds(self) -> None:
        rep = self.auditor.run_five_way_audit([], tray_width=2)
        self.assertTrue(rep.all_aligned)
        self.assertEqual(rep.traces[0].valid_pairs, 0)


if __name__ == "__main__":
    unittest.main()
