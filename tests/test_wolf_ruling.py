"""Regression tests for the wolf ruling revision described by the pairing mandate.

Covers:
* pair-level isolated pairs leave weight updates while qualified vintage pairs
  participate at full factor (workshop-level drag removed);
* sign-safe ranking so downweighting a low (possibly negative-score) pair can
  never make it overtake a clean pair;
* deterministic adjudication of suspicious aged material with explicit basis;
* shuffled/micro-batch/full-batch parity through the canonical match entry and
  rollback-rerun alignment;
* latency / peak-memory guardrails on the standard benchmark.
"""

from __future__ import annotations

import io
import json
import math
import unittest
from contextlib import redirect_stdout
from decimal import Decimal
from pathlib import Path

from cello_bridge.acoust_norm import AcousticAnchorNormalizer
from cello_bridge.acoust_norm.contracts import NormalizedPairTray, NormalizedPairVec
from cello_bridge.cli import main as cello_cli_main
from cello_bridge.http_api import CelloHttpFacade
from cello_bridge.luthier_fold import (
    AtelierShardStats,
    LuthierFoldSummary,
    LuthierDecimalFolder,
    ScoredPairCandidate,
)
from cello_bridge.pair_accum import PairWeightAccumulator
from cello_bridge.pipeline import CelloBridgeCoordinator
from cello_bridge.spruce_intake import SprucePairIntake
from cello_bridge.tone_audit import ToneEquivalenceAuditor
from cello_bridge.wolf_arbiter import (
    WolfPolicyLimits,
    WolfToneArbiter,
    ranking_order_is_canonical,
    ranking_value,
)
from cello_bridge.workshop_db import AcousticRelease

DATA_ROOT = Path(__file__).resolve().parents[1] / "data"


def load_r1() -> tuple[AcousticRelease, list[dict]]:
    pol = json.loads((DATA_ROOT / "cello_policy.json").read_text(encoding="utf-8"))
    cfg = pol["releases"]["cremona-r1"]
    rel = AcousticRelease(
        release_id="cremona-r1",
        release_rev=1,
        horizon_unix=int(cfg["horizon_unix"]),
        base_weights={k: str(v) for k, v in cfg["base_weights"].items()},
        policy_config=cfg,
        is_current=True,
    )
    pairs = json.loads((DATA_ROOT / "cello_batches.json").read_text(encoding="utf-8"))["pairs"]
    return rel, pairs


def make_candidate(
    sku: str,
    atelier: str,
    score: str,
    wolf: float,
    age: int,
) -> ScoredPairCandidate:
    dec = Decimal(score)
    return ScoredPairCandidate(
        pair_sku=sku,
        atelier_id=atelier,
        release_id="cremona-r1",
        score_dec=dec,
        score_float=float(dec),
        error_dec=Decimal("0"),
        wood_age_yrs=age,
        wolf_tone_idx=wolf,
        rank_no=1,
    )


def make_shard(atelier: str, members: list[ScoredPairCandidate]) -> AtelierShardStats:
    wolves = sum(Decimal(str(c.wolf_tone_idx)) for c in members)
    anchor = min(c.score_dec for c in members)
    return AtelierShardStats(
        atelier_id=atelier,
        release_id="cremona-r1",
        pair_count=len(members),
        score_anchor=anchor,
        centered_score_sum=Decimal(0),
        centered_score_sq=Decimal(0),
        wolf_sum=wolves,
        max_wood_age=max(c.wood_age_yrs for c in members),
    )


def fold_of(cands: list[ScoredPairCandidate], shards: dict[str, AtelierShardStats]) -> LuthierFoldSummary:
    total = sum((c.score_dec for c in cands), Decimal(0))
    return LuthierFoldSummary(
        release_id="cremona-r1",
        valid_count=len(cands),
        masked_count=0,
        total_score_dec=total,
        mean_score_float=float(total / Decimal(max(1, len(cands)))),
        ranked_pairs=cands,
        atelier_shards=shards,
    )


def raw_pair(
    sku: str,
    atelier: str,
    age: int,
    wolf: float,
    *,
    gp: float = 1.30,
    sv: float = 5.50,
    ba: float = 112.0,
    dq: float = 0.007,
    ref: float = 0.88,
    ts: int = 1765320000,
) -> dict:
    return {
        "pair_sku": sku,
        "atelier_id": atelier,
        "spruce_origin": "ruling_probe",
        "measured_unix": ts,
        "grain_pitch_mm": gp,
        "sound_vel_kms": sv,
        "bridge_arch_mm": ba,
        "damping_q_inv": dq,
        "wood_age_yrs": age,
        "wolf_tone_idx": wolf,
        "resonance_ref": ref,
        "blank_pad": False,
    }


class TestSignSafeRanking(unittest.TestCase):
    """The 'downweighted low pair must not overtake a clean pair' invariant."""

    def setUp(self) -> None:
        self.arbiter = WolfToneArbiter(WolfPolicyLimits(release_id="cremona-r1"))

    def test_negative_score_discount_does_not_lift_toward_zero(self) -> None:
        # base -1.5 * 0.25 naively becomes -0.375, above the clean -0.5.
        self.assertEqual(ranking_value(Decimal("-1.5"), Decimal("0.25")), Decimal("-2.625"))
        # Positive scores keep ordinary multiplicative suppression.
        self.assertEqual(ranking_value(Decimal("2.0"), Decimal("0.25")), Decimal("0.5"))
        # Factor 1 is exactly the base score for every sign.
        for base in ("-3.413577", "-0.5", "0", "0.1", "2.0"):
            self.assertEqual(ranking_value(Decimal(base), Decimal("1")), Decimal(base))

    def test_downweighted_negative_low_pair_ranks_below_clean_pair(self) -> None:
        clean = make_candidate("CB-CLEAN", "ATL-CLEAN", "-0.5", 0.05, 20)
        low = make_candidate("CB-LOW", "ATL-DAMP", "-1.5", 0.42, 22)
        shards = {
            "ATL-CLEAN": make_shard("ATL-CLEAN", [clean]),
            "ATL-DAMP": make_shard("ATL-DAMP", [low]),  # mean wolf 0.42 -> DOWNWEIGHTED
        }
        out = self.arbiter.arbitrate(fold_of([clean, low], shards))
        order = [m.pair_sku for m in out.ranked_matches]
        self.assertEqual(order, ["CB-CLEAN", "CB-LOW"])
        # The reconciled adjusted score still follows base * factor ...
        low_item = next(m for m in out.ranked_matches if m.pair_sku == "CB-LOW")
        self.assertAlmostEqual(low_item.final_score_float, -0.375, places=12)
        # ... while the authoritative rank uses the sign-safe key.
        self.assertTrue(ranking_order_is_canonical(out))
        audit = ToneEquivalenceAuditor(load_r1()[0]).audit_arbitration(
            fold_of([clean, low], shards), out
        )
        self.assertTrue(audit.factor_consistent)
        self.assertTrue(audit.ranking_safe)

    def test_positive_score_downweight_still_suppresses_high_wolf_pair(self) -> None:
        high_wolf = make_candidate("CB-HIGH-WOLF", "ATL-DAMP", "2.0", 0.42, 22)
        clean_low = make_candidate("CB-CLEAN-LOW", "ATL-CLEAN", "0.1", 0.05, 20)
        shards = {
            "ATL-CLEAN": make_shard("ATL-CLEAN", [clean_low]),
            "ATL-DAMP": make_shard("ATL-DAMP", [high_wolf]),
        }
        out = self.arbiter.arbitrate(fold_of([high_wolf, clean_low], shards))
        self.assertEqual([m.pair_sku for m in out.ranked_matches], ["CB-HIGH-WOLF", "CB-CLEAN-LOW"])
        top = out.ranked_matches[0]
        self.assertEqual(top.outcome_tag, "DOWNWEIGHTED")
        self.assertAlmostEqual(top.final_score_float, 0.5, places=12)

    def test_isolated_pair_always_pinned_to_tail(self) -> None:
        strong = make_candidate("CB-STRONG", "ATL-OK", "5.0", 0.05, 20)
        wolf = make_candidate("CB-WOLF", "ATL-OK", "-9.0", 0.85, 5)
        shard = make_shard("ATL-OK", [strong, wolf])  # mean 0.45 -> DOWNWEIGHTED workshop
        out = self.arbiter.arbitrate(fold_of([strong, wolf], {"ATL-OK": shard}))
        self.assertEqual(out.ranked_matches[-1].pair_sku, "CB-WOLF")
        self.assertEqual(out.ranked_matches[-1].outcome_tag, "ISOLATED")
        self.assertEqual(out.pair_weights[("ATL-OK", "CB-WOLF")], 0.0)


class TestPairLevelWeightRuling(unittest.TestCase):
    """Isolated pairs exit updates; qualified vintage keeps full gradient weight."""

    def setUp(self) -> None:
        self.init_w = {
            "grain_pitch_mm": "-0.24",
            "sound_vel_kms": "0.45",
            "bridge_arch_mm": "0.21",
            "damping_q_inv": "-0.32",
        }
        self.rel, self.fixture = load_r1()

    def _vec(self, sku: str, atelier: str, quad: tuple[str, str, str, str], ref: str):
        dims = ("grain_pitch_mm", "sound_vel_kms", "bridge_arch_mm", "damping_q_inv")
        zd = {d: Decimal(v) for d, v in zip(dims, quad)}
        return NormalizedPairVec(
            pair_sku=sku,
            atelier_id=atelier,
            release_id="cremona-r1",
            z_dec=zd,
            z_float={d: float(v) for d, v in zd.items()},
            wood_age_yrs=30,
            wolf_tone_idx=0.06,
            resonance_ref=Decimal(ref),
            valid_slot=True,
        )

    def test_pair_weights_override_workshop_factor_and_zero_excludes(self) -> None:
        # Same downweighted workshop: vintage pair ruled full (1.0), wolf pair isolated (0.0).
        vintage = self._vec("CB-VINT", "ATL-DAMP", ("1", "1", "1", "1"), "0.9")
        wolf = self._vec("CB-WOLF", "ATL-DAMP", ("2", "-2", "0", "1"), "0.2")
        acc = PairWeightAccumulator("cremona-r1", self.init_w, step_alpha=0.06, norm_cap=2.0)
        n = acc.stage_tray(
            NormalizedPairTray("cremona-r1", "t", [vintage, wolf]),
            atelier_weights={"ATL-DAMP": 0.25},
            pair_weights={("ATL-DAMP", "CB-VINT"): 1.0, ("ATL-DAMP", "CB-WOLF"): 0.0},
        )
        self.assertEqual(n, 1)
        self.assertEqual(acc.pending_pair_count, 1)
        # The vintage gradient is the UNWEIGHTED residual*z (workshop 0.25 must not drag it).
        pred = sum(
            Decimal(self.init_w[d]) * vintage.z_dec[d]
            for d in ("grain_pitch_mm", "sound_vel_kms", "bridge_arch_mm", "damping_q_inv")
        )
        err = pred - Decimal("0.9")
        staged = acc._pending_grads[("ATL-DAMP", "CB-VINT")]
        for d in staged:
            self.assertEqual(staged[d], err * vintage.z_dec[d])
        rec = acc.commit_step()
        self.assertEqual(rec.pairs_applied, 1)
        self.assertEqual(rec.ruling_skipped, 1)

    def test_ruling_pair_weights_make_batch_equal_to_isolated_vectors_absent(self) -> None:
        intake = SprucePairIntake.from_release(self.rel)
        norm = AcousticAnchorNormalizer.from_release(self.rel)
        folder = LuthierDecimalFolder(self.rel.release_id, self.rel.base_weights)
        arbiter = WolfToneArbiter.from_release(self.rel)

        trays = intake.slice_trays(self.fixture, tray_width=3, prefix="ruling-eq")
        anchors = norm.fit_multi_tray_anchors(trays)
        normed = [norm.transform_tray(t, anchors) for t in trays]
        folded = folder.fold_trays(normed)
        arb = arbiter.arbitrate(folded)

        acc_ruled = PairWeightAccumulator.from_release(self.rel)
        acc_ruled.stage_trays(
            normed, atelier_weights=arb.atelier_weights, pair_weights=arb.pair_weights
        )
        rec_ruled = acc_ruled.commit_step()

        # Reference: physically drop the single pair-level isolated SKU from vectors.
        isolated_keys = {
            (m.atelier_id, m.pair_sku) for m in arb.ranked_matches if m.applied_factor == 0.0
        }
        self.assertEqual(isolated_keys, {("ATL-WOLF-KILN", "CB-WF-007")})
        trimmed = []
        for tray in normed:
            kept = [v for v in tray.vectors if (v.atelier_id, v.pair_sku) not in isolated_keys]
            trimmed.append(type(tray)(tray.release_id, tray.tray_name, kept, tray.anchors))
        acc_trimmed = PairWeightAccumulator.from_release(self.rel)
        acc_trimmed.stage_trays(
            trimmed,
            atelier_weights=arb.atelier_weights,
            pair_weights=arb.pair_weights,
        )
        rec_trimmed = acc_trimmed.commit_step()

        self.assertEqual(rec_ruled.pairs_applied, rec_trimmed.pairs_applied)
        self.assertEqual(rec_ruled.weights_str, rec_trimmed.weights_str)
        self.assertGreaterEqual(rec_ruled.ruling_skipped, 1)

    def test_coordinator_fixture_excludes_pair_isolation_and_keeps_vintage_full(self) -> None:
        coord = CelloBridgeCoordinator(db_file=":memory:")
        try:
            r = coord.match_pairs(self.fixture, tray_width=3, request_token="ruling-fixture")
            by_sku = {m["pair_sku"]: m for m in r["ranked_matches"]}
            self.assertEqual(by_sku["CB-WF-007"]["outcome_tag"], "ISOLATED")
            self.assertEqual(by_sku["CB-WF-007"]["applied_factor"], 0.0)
            self.assertEqual(by_sku["CB-WF-008"]["outcome_tag"], "VINTAGE_KEPT")
            self.assertEqual(by_sku["CB-WF-008"]["applied_factor"], 1.0)
            self.assertEqual(r["ruling_skipped"], 1)
            self.assertTrue(r["ranking_safe"])
            self.assertTrue(r["reconcile"]["ranking_safe"])
            # The wolf pair's extreme residual no longer skews weights: the first
            # step stays close to the release base weights.
            for dim, base in self.rel.base_weights.items():
                self.assertLess(abs(r["updated_weights"][dim] - float(base)), 0.01)
            ckpt = coord.catalog_db.head_checkpoint("cremona-r1")
            self.assertIsNotNone(ckpt)
            self.assertEqual(ckpt.weights_decimal_str, coord._accum.current_weights().as_str_dict())
        finally:
            coord.dispose()


class TestSuspiciousVintageAdjudication(unittest.TestCase):
    """The system must rule on suspicious old material and expose the basis."""

    def setUp(self) -> None:
        self.arbiter = WolfToneArbiter(WolfPolicyLimits(release_id="cremona-r1"))

    def _arb_on(self, cands: list[ScoredPairCandidate], shards: dict[str, AtelierShardStats]):
        return self.arbiter.arbitrate(fold_of(cands, shards))

    def test_suspicious_old_pair_gets_probation_and_written_basis(self) -> None:
        suspect = make_candidate("CB-SUS", "ATL-CLEAR", "0.3", 0.25, 52)
        shard = make_shard("ATL-CLEAR", [suspect])  # mean 0.25 < downweight 0.36 -> CLEAR
        out = self._arb_on([suspect], {"ATL-CLEAR": shard})
        item = out.ranked_matches[0]
        self.assertEqual(item.outcome_tag, "VINTAGE_SUSPECT")
        self.assertAlmostEqual(item.applied_factor, 0.25, places=12)
        self.assertEqual(out.pair_weights[("ATL-CLEAR", "CB-SUS")], 0.25)
        self.assertEqual(out.suspect_vintage_count, 1)
        self.assertEqual(len(out.vintage_adjudications), 1)
        adj = out.vintage_adjudications[0]
        self.assertEqual(adj.decision, "VINTAGE_SUSPECT_PROBATION")
        self.assertEqual(adj.reason_code, "SUSPECT_VINTAGE_PROBATION")
        self.assertTrue(adj.basis)
        basis_text = " | ".join(adj.basis)
        self.assertIn("52", basis_text)
        self.assertIn("0.16", basis_text)
        self.assertIn("0.62", basis_text)
        # The pair is still on the board (not detained): conservation holds.
        self.assertEqual(len(out.ranked_matches), 1)
        summary = ToneEquivalenceAuditor(load_r1()[0]).audit_arbitration(
            fold_of([suspect], {"ATL-CLEAR": shard}), out
        )
        self.assertEqual(summary.vintage_suspect, 1)
        self.assertTrue(summary.ranking_safe)

    def test_threshold_boundaries(self) -> None:
        cases = [
            (40, 0.16, "VINTAGE_KEPT", 1.0),   # exactly clean-vintage ceiling
            (40, 0.161, "VINTAGE_SUSPECT", 0.25),
            (39, 0.25, "CLEAR", 1.0),          # too young for vintage adjudication
            (50, 0.62, "ISOLATED", 0.0),      # exactly hard isolation line
            (60, 0.65, "ISOLATED", 0.0),      # old but severe -> no age exemption
        ]
        for age, wolf, tag, factor in cases:
            with self.subTest(age=age, wolf=wolf):
                cand = make_candidate(f"CB-B-{age}-{wolf}", "ATL-X", "0.5", wolf, age)
                shard = make_shard("ATL-X", [cand])
                out = self._arb_on([cand], {"ATL-X": shard})
                item = out.ranked_matches[0]
                self.assertEqual(item.outcome_tag, tag)
                self.assertAlmostEqual(item.applied_factor, factor, places=12)

    def test_suspicious_old_pair_in_isolated_workshop_is_detained(self) -> None:
        suspect = make_candidate("CB-SUS-OLD", "ATL-KILN", "0.4", 0.30, 48)
        # wolf 0.95 + 0.30 -> atelier mean 0.625 >= isolate line -> workshop ISOLATED.
        severe_sibling = make_candidate("CB-WOLF-BAD", "ATL-KILN", "0.2", 0.95, 5)
        shard = make_shard("ATL-KILN", [suspect, severe_sibling])
        self.assertGreaterEqual(shard.mean_wolf_float, 0.62)
        out = self._arb_on([suspect, severe_sibling], {"ATL-KILN": shard})
        sus_item = next(m for m in out.ranked_matches if m.pair_sku == "CB-SUS-OLD")
        self.assertEqual(sus_item.outcome_tag, "ISOLATED")
        self.assertEqual(sus_item.applied_factor, 0.0)
        adj = next(a for a in out.vintage_adjudications if a.pair_sku == "CB-SUS-OLD")
        self.assertEqual(adj.decision, "VINTAGE_SUSPECT_DETAINED")
        self.assertEqual(out.pair_weights[("ATL-KILN", "CB-SUS-OLD")], 0.0)

    def test_r2_release_uses_release_bound_suspect_factor(self) -> None:
        coord = CelloBridgeCoordinator(db_file=":memory:")
        try:
            coord.switch_release("cremona-r2")
            arbiter = WolfToneArbiter.from_release(coord.current_release)
            self.assertEqual(arbiter.limits.vintage_age_min, 38)
            self.assertEqual(arbiter.limits.max_vintage_wolf, 0.14)
            self.assertEqual(arbiter.limits.isolate_wolf_avg, 0.56)
            self.assertAlmostEqual(arbiter.limits.suspect_vintage_factor, 0.20, places=12)
        finally:
            coord.dispose()

    def test_http_match_carries_adjudication_basis_and_is_json_safe(self) -> None:
        coord = CelloBridgeCoordinator(db_file=":memory:")
        try:
            facade = CelloHttpFacade(coord)
            payload = {
                "tray_width": 2,
                "request_token": "sus-http-ruling",
                "pairs": [
                    raw_pair("CB-SUS-WEB", "ATL-SUS-WEB", 55, 0.22),
                    raw_pair("CB-CLEAN-WEB", "ATL-OK-WEB", 26, 0.07),
                ],
            }
            code, body = facade.dispatch(
                "POST", "/cello/v1/match", json.dumps(payload).encode("utf-8")
            )
            self.assertEqual(code, 200, body)
            self.assertGreaterEqual(body["vintage_suspect"], 1)
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.assertTrue(encoded)
            adj = next(a for a in body["vintage_adjudications"] if a["pair_sku"] == "CB-SUS-WEB")
            self.assertEqual(adj["decision"], "VINTAGE_SUSPECT_PROBATION")
            self.assertTrue(adj["basis"])
            tags = {m["pair_sku"]: m["outcome_tag"] for m in body["ranked_matches"]}
            self.assertEqual(tags["CB-SUS-WEB"], "VINTAGE_SUSPECT")
        finally:
            coord.dispose()


class TestBatchParityAndRollbackRerun(unittest.TestCase):
    """Shuffled/micro/full batches and rollback-rerun must align exactly within tolerance."""

    def setUp(self) -> None:
        self.rel, self.pairs = load_r1()

    def _fresh_coord(self) -> CelloBridgeCoordinator:
        return CelloBridgeCoordinator(db_file=":memory:")

    def test_width_and_permutation_modes_align_through_match_entry(self) -> None:
        import random

        rng = random.Random(4242)
        shuffled = list(self.pairs)
        rng.shuffle(shuffled)

        runs = []
        for width, data, token in (
            (1, self.pairs, "parity-w1"),
            (3, self.pairs, "parity-w3"),
            (8, self.pairs, "parity-w8"),
            (3, shuffled, "parity-shuf"),
        ):
            coord = self._fresh_coord()
            try:
                resp = coord.match_pairs(data, tray_width=width, request_token=token)
                weights = coord._accum.current_weights().as_str_dict()
                runs.append((resp, weights))
            finally:
                coord.dispose()

        anchor_resp, anchor_w = runs[1]  # canonical width=3 order
        anchor_order = [m["pair_sku"] for m in anchor_resp["ranked_matches"]]
        for resp, weights in runs:
            self.assertEqual(
                [m["pair_sku"] for m in resp["ranked_matches"]], anchor_order
            )
            for dim, w_str in anchor_w.items():
                self.assertTrue(
                    math.isclose(float(weights[dim]), float(w_str), rel_tol=1e-12, abs_tol=1e-12),
                    f"weight drift on {dim}: {weights[dim]} vs {w_str}",
                )
            # Factor/tag vectors are identical across modes.
            self.assertEqual(
                [(m["outcome_tag"], m["applied_factor"]) for m in resp["ranked_matches"]],
                [(m["outcome_tag"], m["applied_factor"]) for m in anchor_resp["ranked_matches"]],
            )
        # Same width + shuffled canonicalizes to the identical Decimal state.
        self.assertEqual(runs[3][1], anchor_w)

    def test_five_way_audit_aligns_on_suspect_and_negative_score_dataset(self) -> None:
        crafted = [
            raw_pair("CB-CL-NEG", "ATL-CLEAN", 20, 0.05, gp=1.05, sv=5.90, ba=113.0, dq=0.0058, ref=0.95),
            raw_pair("CB-LOW-DW", "ATL-DAMP", 22, 0.42, gp=2.20, sv=4.70, ba=109.0, dq=0.0105, ref=0.30),
            raw_pair("CB-SUS-OLD", "ATL-SUS", 50, 0.28, gp=1.35, sv=5.45, ba=112.0, dq=0.0072, ref=0.90),
            raw_pair("CB-WOLF", "ATL-KILN", 5, 0.85, gp=2.45, sv=4.48, ba=108.5, dq=0.0112, ref=0.19),
            raw_pair("CB-VINT", "ATL-KILN", 55, 0.09, gp=1.15, sv=5.76, ba=112.8, dq=0.0062, ref=0.96),
        ]
        auditor = ToneEquivalenceAuditor(self.rel, tol=1e-12)
        rep = auditor.run_five_way_audit(crafted, tray_width=2, seed=77)
        self.assertTrue(rep.all_aligned, rep)
        self.assertTrue(rep.order_invariant)
        self.assertLessEqual(rep.peak_weight_gap, 1e-12)
        self.assertEqual(rep.traces[0].sku_order, rep.traces[2].sku_order)

    def test_rollback_to_zero_rerun_aligns_weights_and_order(self) -> None:
        coord = self._fresh_coord()
        try:
            r1 = coord.match_pairs(self.pairs, tray_width=3, request_token="rb-zero-1")
            w1 = coord._accum.current_weights().as_str_dict()
            order1 = [m["pair_sku"] for m in r1["ranked_matches"]]
            rb = coord.rollback_step(0, note_text="ruling-rb-zero")
            self.assertEqual(rb["active_step"], 0)
            self.assertEqual(rb["pending_pairs"], 0)

            r2 = coord.match_pairs(self.pairs, tray_width=3, request_token="rb-zero-2")
            w2 = coord._accum.current_weights().as_str_dict()
            order2 = [m["pair_sku"] for m in r2["ranked_matches"]]
            self.assertEqual(w2, w1)
            self.assertEqual(order2, order1)
            self.assertEqual(r2["ckpt_uid"], r1["ckpt_uid"])
            head = coord.catalog_db.head_checkpoint("cremona-r1")
            self.assertEqual(head.step_index, 1)
            self.assertEqual(head.weights_decimal_str, w2)
        finally:
            coord.dispose()

    def test_same_token_rerun_after_rollback_revives_live_checkpoint(self) -> None:
        # The HTTP layer derives a deterministic token from the batch SHA when no
        # request_token is supplied, so rollback-then-repeat reuses the token.
        coord = self._fresh_coord()
        try:
            r1 = coord.match_pairs(self.pairs, tray_width=3, request_token="same-token-rb")
            w1 = coord._accum.current_weights().as_str_dict()
            self.assertEqual(coord.catalog_db.head_checkpoint("cremona-r1").step_index, 1)

            coord.rollback_step(0, note_text="same-token-rb")
            r2 = coord.match_pairs(self.pairs, tray_width=3, request_token="same-token-rb")
            w2 = coord._accum.current_weights().as_str_dict()

            self.assertFalse(r2["duplicate_hit"])
            self.assertEqual(w2, w1)
            head = coord.catalog_db.head_checkpoint("cremona-r1")
            self.assertIsNotNone(head)
            self.assertEqual(head.step_index, 1)
            self.assertEqual(head.lifecycle_state, "LIVE")
            self.assertEqual(head.weights_decimal_str, w2)
        finally:
            coord.dispose()

    def test_rollback_to_one_then_rerun_reproduces_step_two(self) -> None:
        coord = self._fresh_coord()
        try:
            coord.match_pairs(self.pairs, tray_width=3, request_token="rb-one-1")
            r2 = coord.match_pairs(self.pairs, tray_width=3, request_token="rb-one-2")
            w2 = coord._accum.current_weights().as_str_dict()
            rb = coord.rollback_step(1, note_text="ruling-rb-one")
            self.assertEqual(rb["active_step"], 1)

            r3 = coord.match_pairs(self.pairs, tray_width=3, request_token="rb-one-3")
            w3 = coord._accum.current_weights().as_str_dict()
            self.assertEqual(w3, w2)
            self.assertEqual(r3["ckpt_uid"], r2["ckpt_uid"])
        finally:
            coord.dispose()

    def test_http_rollback_rerun_path_returns_200(self) -> None:
        coord = self._fresh_coord()
        try:
            facade = CelloHttpFacade(coord)
            req = lambda tok: json.dumps({"tray_width": 3, "request_token": tok}).encode()
            c1, b1 = facade.dispatch("POST", "/cello/v1/match", req("http-rb-1"))
            self.assertEqual(c1, 200, b1)
            c_rb, b_rb = facade.dispatch(
                "POST", "/cello/v1/rollback", b'{"restored_step": 0, "note_text": "http-rb"}'
            )
            self.assertEqual(c_rb, 200, b_rb)
            c2, b2 = facade.dispatch("POST", "/cello/v1/match", req("http-rb-2"))
            self.assertEqual(c2, 200, b2)
            self.assertFalse(b2["duplicate_hit"])
        finally:
            coord.dispose()


class TestPerformanceGuardrail(unittest.TestCase):
    """Latency and peak memory must stay within the existing standard-benchmark envelope."""

    def test_benchmark_remains_fast_and_bounded(self) -> None:
        rel, _ = load_r1()
        res = ToneEquivalenceAuditor(rel).measure_benchmark(total_pairs=400, tray_count=8)
        self.assertEqual(res.pairs_processed, 400)
        self.assertGreater(res.pairs_per_sec, 0.0)
        # Generous CI-safe bounds well above the observed ~50 ms / ~0.6 MB.
        self.assertLess(res.duration_ms, 5000.0)
        self.assertLess(res.peak_mem_kb, 20_000.0)

    def test_cli_demo_reports_ruling_safety(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cello_cli_main(["--workshop-db", ":memory:", "demo", "--tray-width", "3"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        match = out["match"]
        self.assertTrue(match["ranking_safe"])
        self.assertEqual(match["ruling_skipped"], 1)
        self.assertGreaterEqual(match["vintage_kept"], 2)


if __name__ == "__main__":
    unittest.main()
