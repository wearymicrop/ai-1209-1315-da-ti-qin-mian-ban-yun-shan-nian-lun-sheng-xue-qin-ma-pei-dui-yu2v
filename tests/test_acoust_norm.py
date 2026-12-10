"""Unit tests for M2 acoust_norm 50-digit Decimal anchor scaling and variance fusion."""

from __future__ import annotations

import math
import unittest
from decimal import Decimal

from cello_bridge.acoust_norm import AcousticAnchorNormalizer
from cello_bridge.spruce_intake import SprucePairIntake
from cello_bridge.workshop_db import AcousticRelease


class TestAcousticAnchorNormalizer(unittest.TestCase):
    def setUp(self) -> None:
        self.rel = AcousticRelease(
            "cremona-r1",
            1,
            1765400000,
            {},
            {
                "sentinel_codes": [-555.0, -444.0],
                "default_centers": {"grain_pitch_mm": 1.35, "sound_vel_kms": 5.5, "bridge_arch_mm": 112.0, "damping_q_inv": 0.007},
            },
            True,
        )
        self.intake = SprucePairIntake.from_release(self.rel)
        self.norm = AcousticAnchorNormalizer.from_release(self.rel)

    def test_huge_offset_preserves_exact_decimal_variance(self) -> None:
        rows = [
            {
                "pair_sku": f"OFF-{i}",
                "atelier_id": "ATL-A",
                "measured_unix": 1765320000 + i,
                "grain_pitch_mm": 1e9 + float(i + 1),
                "sound_vel_kms": 5.4 + 0.1 * i,
                "bridge_arch_mm": 111.0 + i,
                "damping_q_inv": 0.006 + 0.001 * i,
                "wood_age_yrs": 25,
                "wolf_tone_idx": 0.05,
                "resonance_ref": 0.85,
            }
            for i in range(4)
        ]
        tray = self.intake.load_tray(rows)
        anchors = self.norm.fit_tray_anchors(tray)
        self.assertEqual(anchors["grain_pitch_mm"].variance_dec, Decimal("1.25"))
        scaled = self.norm.transform_tray(tray, anchors)
        z_sum = sum(v.z_float["grain_pitch_mm"] for v in scaled.vectors)
        self.assertAlmostEqual(z_sum, 0.0, places=12)

    def test_extreme_scales_1e120_and_1e_minus_120_remain_finite_and_identical(self) -> None:
        rows = [
            {
                "pair_sku": f"EXT-{i}",
                "atelier_id": "ATL-E",
                "measured_unix": 1765320000 + i,
                "grain_pitch_mm": 1e120 * float(i + 1),
                "sound_vel_kms": 1e-120 * float(i + 1),
                "bridge_arch_mm": 111.0 + i,
                "damping_q_inv": 0.006 + 0.001 * i,
                "wood_age_yrs": 30,
                "wolf_tone_idx": 0.05,
                "resonance_ref": 0.8,
            }
            for i in range(3)
        ]
        tray = self.intake.load_tray(rows)
        anchors = self.norm.fit_tray_anchors(tray)
        scaled = self.norm.transform_tray(tray, anchors)
        self.assertFalse(anchors["grain_pitch_mm"].zero_spread)
        self.assertFalse(anchors["sound_vel_kms"].zero_spread)
        for v in scaled.vectors:
            self.assertTrue(all(math.isfinite(x) for x in v.z_float.values()))
            self.assertAlmostEqual(v.z_float["grain_pitch_mm"], v.z_float["sound_vel_kms"], places=12)

    def test_zero_variance_dimension_guarded_with_exact_zero(self) -> None:
        rows = [
            {
                "pair_sku": f"Z-{i}",
                "atelier_id": "ATL-Z",
                "measured_unix": 1765320000 + i,
                "grain_pitch_mm": 1.30,
                "sound_vel_kms": 5.50,
                "bridge_arch_mm": 112.0,
                "damping_q_inv": 0.007,
                "wood_age_yrs": 20,
                "wolf_tone_idx": 0.05,
                "resonance_ref": 0.8,
            }
            for i in range(4)
        ]
        tray = self.intake.load_tray(rows)
        anchors = self.norm.fit_tray_anchors(tray)
        self.assertTrue(anchors["damping_q_inv"].zero_spread)
        scaled = self.norm.transform_tray(tray, anchors)
        self.assertTrue(all(v.z_dec["damping_q_inv"] == Decimal(0) for v in scaled.vectors))

    def test_sentinel_codes_excluded_from_moments_and_filled_zero(self) -> None:
        rows = [
            {"pair_sku": "P1", "atelier_id": "A1", "measured_unix": 1765320001, "grain_pitch_mm": 1.0, "sound_vel_kms": 5.4, "bridge_arch_mm": 111.0, "damping_q_inv": 0.006, "wood_age_yrs": 25, "wolf_tone_idx": 0.05, "resonance_ref": 0.8},
            {"pair_sku": "P2", "atelier_id": "A1", "measured_unix": 1765320002, "grain_pitch_mm": 3.0, "sound_vel_kms": 5.8, "bridge_arch_mm": 113.0, "damping_q_inv": 0.008, "wood_age_yrs": 25, "wolf_tone_idx": 0.05, "resonance_ref": 0.8},
            {"pair_sku": "P3", "atelier_id": "A1", "measured_unix": 1765320003, "grain_pitch_mm": -555.0, "sound_vel_kms": 5.6, "bridge_arch_mm": 112.0, "damping_q_inv": 0.007, "wood_age_yrs": 25, "wolf_tone_idx": 0.05, "resonance_ref": 0.8},
        ]
        tray = self.intake.load_tray(rows)
        anchors = self.norm.fit_tray_anchors(tray)
        self.assertEqual(anchors["grain_pitch_mm"].obs_count, 2)
        self.assertEqual(anchors["grain_pitch_mm"].mean_dec, Decimal("2.0"))
        scaled = self.norm.transform_tray(tray, anchors)
        p3 = next(v for v in scaled.vectors if v.pair_sku == "P3")
        self.assertIn("grain_pitch_mm", p3.sentinel_filled)
        self.assertEqual(p3.z_dec["grain_pitch_mm"], Decimal(0))

    def test_blank_pad_slots_contribute_zero_weight_to_anchors(self) -> None:
        rows = [
            {"pair_sku": "P1", "atelier_id": "A1", "measured_unix": 1765320001, "grain_pitch_mm": 1.0, "sound_vel_kms": 5.4, "bridge_arch_mm": 111.0, "damping_q_inv": 0.006, "wood_age_yrs": 25, "wolf_tone_idx": 0.05, "resonance_ref": 0.8},
            {"pair_sku": "P2", "atelier_id": "A1", "measured_unix": 1765320002, "grain_pitch_mm": 3.0, "sound_vel_kms": 5.8, "bridge_arch_mm": 113.0, "damping_q_inv": 0.008, "wood_age_yrs": 25, "wolf_tone_idx": 0.05, "resonance_ref": 0.8},
            {"pair_sku": "", "atelier_id": "A1", "measured_unix": 1765320003, "grain_pitch_mm": 9999.0, "sound_vel_kms": 9999.0, "bridge_arch_mm": 999.0, "damping_q_inv": 99.0, "wood_age_yrs": 0, "wolf_tone_idx": 0.0, "resonance_ref": 0.0, "blank_pad": True},
        ]
        tray = self.intake.load_tray(rows)
        anchors = self.norm.fit_tray_anchors(tray)
        self.assertEqual(anchors["grain_pitch_mm"].obs_count, 2)
        scaled = self.norm.transform_tray(tray, anchors)
        masked = [v for v in scaled.vectors if not v.valid_slot]
        self.assertEqual(len(masked), 1)
        self.assertTrue(all(x == Decimal(0) for x in masked[0].z_dec.values()))

    def test_multi_tray_anchor_fusion_invariant_to_partition_and_reverse(self) -> None:
        rows = [
            {"pair_sku": f"F-{i}", "atelier_id": "A1", "measured_unix": 1765320000 + i, "grain_pitch_mm": 1.1 + i * 0.08, "sound_vel_kms": 5.3 + i * 0.09, "bridge_arch_mm": 111.0 + i * 0.3, "damping_q_inv": 0.0062 + i * 0.0003, "wood_age_yrs": 25, "wolf_tone_idx": 0.06, "resonance_ref": 0.84}
            for i in range(6)
        ]
        full = self.intake.load_tray(rows)
        trays = self.intake.slice_trays(rows, tray_width=2)
        a_full = self.norm.fit_multi_tray_anchors([full])
        a_micro = self.norm.fit_multi_tray_anchors(trays)
        a_rev = self.norm.fit_multi_tray_anchors(list(reversed(trays)))
        for dim in ("grain_pitch_mm", "sound_vel_kms", "bridge_arch_mm", "damping_q_inv"):
            self.assertAlmostEqual(float(a_full[dim].mean_dec), float(a_micro[dim].mean_dec), places=14)
            self.assertAlmostEqual(float(a_full[dim].variance_dec), float(a_rev[dim].variance_dec), places=14)

    def test_mismatched_release_raises_value_error(self) -> None:
        other = AcousticRelease("cremona-r2", 1, 1765400000, {}, {}, True)
        tray = SprucePairIntake.from_release(other).load_tray([])
        with self.assertRaises(ValueError):
            self.norm.transform_tray(tray)


if __name__ == "__main__":
    unittest.main()
