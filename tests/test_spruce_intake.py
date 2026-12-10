"""Unit tests for M1 spruce_intake blank-pad masking, horizon filtering, and retraction gating."""

from __future__ import annotations

import unittest

from cello_bridge.spruce_intake import HorizonGate, SprucePairIntake
from cello_bridge.workshop_db import AcousticRelease


def _pair_dict(
    sku: str,
    atelier: str = "ATL-CREMONA",
    unix_ts: int = 1765320000,
    blank: bool = False,
) -> dict[str, object]:
    return {
        "pair_sku": sku,
        "atelier_id": atelier,
        "spruce_origin": "val_di_fiemme",
        "measured_unix": unix_ts,
        "grain_pitch_mm": 1.25,
        "sound_vel_kms": 5.60,
        "bridge_arch_mm": 112.0,
        "damping_q_inv": 0.0068,
        "wood_age_yrs": 32,
        "wolf_tone_idx": 0.07,
        "resonance_ref": 0.89,
        "blank_pad": blank,
    }


class TestSprucePairIntake(unittest.TestCase):
    def setUp(self) -> None:
        self.rel = AcousticRelease("cremona-r1", 1, 1765400000, {}, {}, True)
        self.intake = SprucePairIntake.from_release(self.rel)

    def test_masks_blank_pad_and_missing_sku_slots(self) -> None:
        rows = [_pair_dict("CB-01"), _pair_dict("", blank=False), _pair_dict("CB-PAD", blank=True)]
        tray = self.intake.load_tray(rows)
        self.assertEqual(tray.tally.valid_pairs, 1)
        self.assertEqual(tray.tally.blank_pads, 2)
        skipped = [p for p in tray.pairs if not p.valid_slot]
        self.assertTrue(all(p.skip_tag == "BLANK_PAD" for p in skipped))

    def test_filters_future_horizon_samples(self) -> None:
        rows = [_pair_dict("CB-OK", unix_ts=1765400000), _pair_dict("CB-FUT", unix_ts=1765400001)]
        tray = self.intake.load_tray(rows)
        self.assertEqual(tray.tally.valid_pairs, 1)
        self.assertEqual(tray.tally.future_blocked, 1)
        self.assertEqual([p.pair_sku for p in tray.pairs if p.valid_slot], ["CB-OK"])

    def test_retracted_atelier_or_sku_masked_out(self) -> None:
        intake = SprucePairIntake(
            HorizonGate("cremona-r1", 1765400000, retracted_scopes=frozenset({"ATL-BAD", "CB-DROP"}))
        )
        rows = [
            _pair_dict("CB-KEEP", atelier="ATL-GOOD"),
            _pair_dict("CB-DROP", atelier="ATL-GOOD"),
            _pair_dict("CB-ANY", atelier="ATL-BAD"),
        ]
        tray = intake.load_tray(rows)
        self.assertEqual(tray.tally.valid_pairs, 1)
        self.assertEqual(tray.tally.retracted_hits, 2)

    def test_dedup_and_sha_invariant_under_permutation(self) -> None:
        p1 = _pair_dict("CB-DUP", unix_ts=1765320001)
        p2 = _pair_dict("CB-DUP", unix_ts=1765320001)
        p3 = _pair_dict("CB-UNIQ", unix_ts=1765320005)
        t_fwd = self.intake.load_tray([p1, p2, p3])
        t_rev = self.intake.load_tray([p3, p2, p1])
        self.assertEqual(t_fwd.tally.duplicate_pairs, 1)
        self.assertEqual(self.intake.tray_sha256(t_fwd), self.intake.tray_sha256(t_rev))

    def test_slice_trays_conserves_valid_count(self) -> None:
        rows = [_pair_dict(f"CB-{i:02d}") for i in range(7)]
        trays = self.intake.slice_trays(rows, tray_width=3)
        self.assertEqual(len(trays), 3)
        self.assertEqual(sum(t.tally.valid_pairs for t in trays), 7)

    def test_non_finite_readings_cleaned_to_none(self) -> None:
        bad = _pair_dict("CB-NAN")
        bad["grain_pitch_mm"] = float("nan")
        bad["sound_vel_kms"] = float("inf")
        tray = self.intake.load_tray([bad])
        p = tray.pairs[0]
        self.assertTrue(p.valid_slot)
        self.assertIsNone(p.grain_pitch_mm)
        self.assertIsNone(p.sound_vel_kms)

    def test_invalid_tray_width_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.intake.slice_trays([_pair_dict("CB-1")], tray_width=0)


if __name__ == "__main__":
    unittest.main()
