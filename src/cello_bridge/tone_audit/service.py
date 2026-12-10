"""Acoustic score reconciliation, five-mode rearrangement parity, and O(N) benchmark suite."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Any, Sequence

from cello_bridge.acoust_norm.service import AcousticAnchorNormalizer
from cello_bridge.luthier_fold.contracts import LuthierFoldSummary
from cello_bridge.luthier_fold.service import LuthierDecimalFolder
from cello_bridge.pair_accum.service import PairWeightAccumulator
from cello_bridge.spruce_intake.service import SprucePairIntake
from cello_bridge.wolf_arbiter.contracts import WolfArbitrationOutput
from cello_bridge.wolf_arbiter.service import WolfToneArbiter, ranking_order_is_canonical
from cello_bridge.workshop_db.contracts import AcousticRelease

from .contracts import (
    AcousticBenchResult,
    ModeParityTrace,
    PermutationAuditReport,
    ToneReconcileSummary,
)


class ToneEquivalenceAuditor:
    """Verifies pairing score conservation, five-mode permutation invariance, and O(N) scaling."""

    def __init__(self, release: AcousticRelease, tol: float = 1e-12) -> None:
        self._release = release
        self._tol = float(tol)

    def audit_arbitration(
        self,
        folded: LuthierFoldSummary,
        arbitrated: WolfArbitrationOutput,
    ) -> ToneReconcileSummary:
        """Reconcile pair counts and applied wolf-arbiter multipliers before and after screening."""
        pre_keys = {(c.atelier_id, c.pair_sku) for c in folded.ranked_pairs}
        post_keys = {(c.atelier_id, c.pair_sku) for c in arbitrated.ranked_matches}
        iso_cnt = sum(1 for item in arbitrated.ranked_matches if item.outcome_tag == "ISOLATED")
        top_sku = arbitrated.ranked_matches[0].pair_sku if arbitrated.ranked_matches else ""

        consistent = pre_keys == post_keys and all(
            math.isclose(
                item.final_score_float,
                item.base_score_float * item.applied_factor,
                rel_tol=1e-9,
                abs_tol=1e-12,
            )
            for item in arbitrated.ranked_matches
        )
        ranking_safe = ranking_order_is_canonical(arbitrated) and all(
            0.0 <= item.applied_factor <= 1.0 for item in arbitrated.ranked_matches
        )
        return ToneReconcileSummary(
            release_id=self._release.release_id,
            folded_pairs=len(pre_keys),
            arbitrated_pairs=len(post_keys),
            isolated_pairs=iso_cnt,
            vintage_kept=arbitrated.vintage_kept_count,
            top_pair_sku=top_sku,
            factor_consistent=consistent,
            ranking_safe=ranking_safe,
            vintage_suspect=arbitrated.suspect_vintage_count,
        )

    def run_five_way_audit(
        self,
        raw_pairs: Sequence[dict[str, Any]],
        tray_width: int = 3,
        seed: int = 1315,
    ) -> PermutationAuditReport:
        """Compare single-pair, micro-batch, full-batch, rearranged, and pad-injected executions."""
        src = list(raw_pairs)
        rng = random.Random(seed)
        rearranged = list(src)
        rng.shuffle(rearranged)

        pad_injected = list(src) + [
            {
                "pair_sku": "",
                "atelier_id": "ATL-PAD",
                "spruce_origin": "blank",
                "measured_unix": self._release.horizon_unix - 10,
                "grain_pitch_mm": 999.0,
                "sound_vel_kms": -999.0,
                "bridge_arch_mm": 0.0,
                "damping_q_inv": 10.0,
                "wood_age_yrs": 99,
                "wolf_tone_idx": 1.0,
                "resonance_ref": 99.0,
                "blank_pad": True,
            },
            {
                "pair_sku": "PAD-SKU-0",
                "atelier_id": "",
                "spruce_origin": "blank",
                "measured_unix": self._release.horizon_unix - 5,
                "grain_pitch_mm": -555.0,
                "sound_vel_kms": -555.0,
                "bridge_arch_mm": -555.0,
                "damping_q_inv": -555.0,
                "wood_age_yrs": 0,
                "wolf_tone_idx": 0.0,
                "resonance_ref": 0.0,
                "blank_pad": True,
            },
        ]

        specs = (
            ("single_pair", src, 1),
            ("micro_batch", src, max(1, tray_width)),
            ("full_batch", src, max(1, len(src))),
            ("rearranged", rearranged, max(1, tray_width)),
            ("pad_injected", pad_injected, max(1, tray_width)),
        )
        traces = [self._execute_trace(lbl, data, width) for lbl, data, width in specs]
        anchor = traces[0]
        order_ok = True
        max_s_gap = 0.0
        max_w_gap = 0.0

        for tr in traces[1:]:
            if tr.sku_order != anchor.sku_order or tr.valid_pairs != anchor.valid_pairs:
                order_ok = False
            sg = abs(tr.mean_score - anchor.mean_score)
            if sg > max_s_gap:
                max_s_gap = sg
            for dim, ref_w in anchor.weights_after.items():
                wg = abs(tr.weights_after.get(dim, 0.0) - ref_w)
                if wg > max_w_gap:
                    max_w_gap = wg

        aligned = order_ok and max_s_gap <= self._tol and max_w_gap <= self._tol
        return PermutationAuditReport(
            release_id=self._release.release_id,
            all_aligned=aligned,
            order_invariant=order_ok,
            peak_score_gap=max_s_gap,
            peak_weight_gap=max_w_gap,
            tolerance=self._tol,
            traces=traces,
        )

    def check_extreme_precision(self) -> dict[str, Any]:
        """Verify 50-digit Decimal stability under 1e9+delta offset, 1e120/1e-120 scale, and flat axis."""
        samples = [
            {
                "pair_sku": f"CB-EXT-{idx}",
                "atelier_id": "ATL-EXTREME",
                "spruce_origin": "test_spruce",
                "measured_unix": self._release.horizon_unix - 200 + idx,
                "grain_pitch_mm": 1e9 + float(idx + 1),
                "sound_vel_kms": 1e120 * float(idx + 1),
                "bridge_arch_mm": 1e-120 * float(idx + 1),
                "damping_q_inv": 0.007,  # constant zero-variance dimension
                "wood_age_yrs": 30 + idx,
                "wolf_tone_idx": 0.05,
                "resonance_ref": 0.80 + 0.03 * idx,
                "blank_pad": False,
            }
            for idx in range(5)
        ]
        rep = self.run_five_way_audit(samples, tray_width=2, seed=2026)
        intake = SprucePairIntake.from_release(self._release)
        norm = AcousticAnchorNormalizer.from_release(self._release)
        tray = intake.load_tray(samples, tray_name="ext-check")
        anchors = norm.fit_tray_anchors(tray)
        scaled = norm.transform_tray(tray, anchors)

        finite_all = all(
            all(math.isfinite(val) for val in vec.z_float.values())
            for vec in scaled.vectors
            if vec.valid_slot
        )
        zero_guard = anchors["damping_q_inv"].zero_spread and all(
            vec.z_float["damping_q_inv"] == 0.0 for vec in scaled.vectors if vec.valid_slot
        )
        return {
            "release_id": self._release.release_id,
            "all_aligned": rep.all_aligned,
            "peak_score_gap": rep.peak_score_gap,
            "all_finite": finite_all,
            "zero_variance_guarded": zero_guard,
            "offset_variance": float(anchors["grain_pitch_mm"].variance_dec),
        }

    def measure_benchmark(self, total_pairs: int = 400, tray_count: int = 8) -> AcousticBenchResult:
        """Run O(N) synthetic throughput, P95 tray latency, and tracemalloc peak memory benchmark."""
        k_trays = max(1, tray_count)
        n_pairs = max(k_trays, total_pairs)
        synth = [
            {
                "pair_sku": f"CB-B-{i:05d}",
                "atelier_id": f"ATL-{i % 4}",
                "spruce_origin": "val_di_fiemme",
                "measured_unix": self._release.horizon_unix - (i % 800) - 1,
                "grain_pitch_mm": 1.10 + (i % 9) * 0.06,
                "sound_vel_kms": 5.20 + (i % 11) * 0.07,
                "bridge_arch_mm": 110.5 + (i % 7) * 0.4,
                "damping_q_inv": 0.0060 + (i % 6) * 0.0004,
                "wood_age_yrs": 18 + (i % 35),
                "wolf_tone_idx": 0.05 + (i % 4) * 0.03,
                "resonance_ref": 0.75 + (i % 6) * 0.04,
                "blank_pad": False,
            }
            for i in range(n_pairs)
        ]
        width = max(1, (n_pairs + k_trays - 1) // k_trays)
        intake = SprucePairIntake.from_release(self._release)
        norm = AcousticAnchorNormalizer.from_release(self._release)
        folder = LuthierDecimalFolder(self._release.release_id, self._release.base_weights)
        accum = PairWeightAccumulator.from_release(self._release)

        tracemalloc.start()
        t_begin = time.perf_counter()
        trays = intake.slice_trays(synth, tray_width=width, prefix="bench")
        anchors = norm.fit_multi_tray_anchors(trays)
        tray_ms: list[float] = []
        for tr in trays:
            ts0 = time.perf_counter()
            normed = norm.transform_tray(tr, anchors)
            folder.fold_tray(normed)
            accum.stage_tray(normed)
            tray_ms.append((time.perf_counter() - ts0) * 1000.0)
        accum.commit_step()
        elapsed_ms = (time.perf_counter() - t_begin) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tray_ms.sort()
        p95_i = min(len(tray_ms) - 1, int(math.ceil(0.95 * len(tray_ms))) - 1)
        rate = n_pairs / max(elapsed_ms / 1000.0, 1e-6)
        return AcousticBenchResult(
            release_id=self._release.release_id,
            pairs_processed=n_pairs,
            trays_run=len(trays),
            duration_ms=round(elapsed_ms, 3),
            pairs_per_sec=round(rate, 1),
            p95_tray_ms=round(tray_ms[p95_i], 3),
            peak_mem_kb=round(peak_bytes / 1024.0, 2),
        )

    def _execute_trace(
        self,
        label: str,
        raw_pairs: Sequence[dict[str, Any]],
        tray_width: int,
    ) -> ModeParityTrace:
        intake = SprucePairIntake.from_release(self._release)
        norm = AcousticAnchorNormalizer.from_release(self._release)
        folder = LuthierDecimalFolder(self._release.release_id, self._release.base_weights)
        arbiter = WolfToneArbiter.from_release(self._release)
        accum = PairWeightAccumulator.from_release(self._release)

        trays = intake.slice_trays(raw_pairs, tray_width=tray_width, prefix=label)
        anchors = norm.fit_multi_tray_anchors(trays)
        normed_list = [norm.transform_tray(t, anchors) for t in trays]
        folded = folder.fold_trays(normed_list)
        arb = arbiter.arbitrate(folded, accum.current_weights())
        # The ruling's per-pair factors drive gradient staging exactly as they
        # drive ranking, so isolated pairs exit updates and kept vintage pairs
        # stay at full weight in every batching/permutation mode.
        accum.stage_trays(
            normed_list,
            atelier_weights=arb.atelier_weights,
            pair_weights=arb.pair_weights,
        )
        receipt = accum.commit_step()

        return ModeParityTrace(
            label=label,
            valid_pairs=folded.valid_count,
            sku_order=tuple(item.pair_sku for item in arb.ranked_matches),
            mean_score=folded.mean_score_float,
            weights_after=receipt.weights_float,
        )
