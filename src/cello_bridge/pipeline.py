"""End-to-end acoustic pairing coordinator binding workshop_db, intake, norm, fold, accum, arbiter, and audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from cello_bridge.acoust_norm import AcousticAnchorNormalizer
from cello_bridge.luthier_fold import LuthierDecimalFolder
from cello_bridge.pair_accum import PairWeightAccumulator
from cello_bridge.spruce_intake import SprucePairIntake
from cello_bridge.tone_audit import ToneEquivalenceAuditor
from cello_bridge.wolf_arbiter import WolfToneArbiter
from cello_bridge.workshop_db import (
    AcousticRelease,
    SampleRetraction,
    VersionLockError,
    WorkshopCatalogDb,
)


def _locate_data_folder() -> Path:
    return Path(__file__).resolve().parents[2] / "data"


class CelloBridgeCoordinator:
    """Coordinates versioned spruce-bridge pairing, late retractions, and optimistic rollbacks."""

    def __init__(
        self,
        db_file: str | Path = ":memory:",
        policy_json_path: str | Path | None = None,
    ) -> None:
        self._db = WorkshopCatalogDb(db_file)
        self._policy_file = Path(policy_json_path) if policy_json_path else _locate_data_folder() / "cello_policy.json"
        self._retracted_by_release: dict[str, set[str]] = {}
        self._release: AcousticRelease = self._load_releases()
        self._accum = PairWeightAccumulator.from_release(self._release)

    def _load_releases(self) -> AcousticRelease:
        doc = json.loads(self._policy_file.read_text(encoding="utf-8"))
        active_id = str(doc["active_release"])
        selected: AcousticRelease | None = None
        for rel_id, cfg in sorted(doc["releases"].items()):
            rec = self._db.get_release(rel_id)
            if rec is None:
                rec = self._db.publish_release(
                    release_id=rel_id,
                    horizon_unix=int(cfg["horizon_unix"]),
                    base_weights=cfg["base_weights"],
                    policy_config=cfg,
                    set_current=(rel_id == active_id),
                )
            if rel_id == active_id:
                selected = rec
        if selected is None:
            raise RuntimeError(f"Release '{active_id}' not defined in {self._policy_file}")
        return selected

    @property
    def catalog_db(self) -> WorkshopCatalogDb:
        return self._db

    @property
    def current_release(self) -> AcousticRelease:
        return self._release

    def dispose(self) -> None:
        self._db.dispose()

    def load_default_pairs(self, json_path: str | Path | None = None) -> list[dict[str, Any]]:
        target = Path(json_path) if json_path else _locate_data_folder() / "cello_batches.json"
        return list(json.loads(target.read_text(encoding="utf-8")).get("pairs", []))

    def switch_release(self, release_id: str) -> dict[str, Any]:
        """Switch active acoustic pairing release and purge stale uncommitted gradients."""
        rel = self._db.get_release(release_id)
        if rel is None:
            raise KeyError(f"Unknown release_id: {release_id}")
        self._release = rel
        head = self._db.head_checkpoint(release_id)
        self._accum.switch_release(
            next_release_id=rel.release_id,
            next_weights=head.weights_decimal_str if head else rel.base_weights,
            step_alpha=float(rel.policy_config.get("step_alpha", 0.06)),
            norm_cap=float(rel.policy_config.get("norm_cap", 1.4)),
            step_index=head.step_index if head else 0,
        )
        return {
            "release_id": rel.release_id,
            "step_index": self._accum.step_index,
            "weights": self._accum.current_weights().as_float_dict(),
        }

    def match_pairs(
        self,
        raw_pairs: Sequence[dict[str, Any]],
        tray_width: int = 3,
        request_token: str | None = None,
        guard_step: int | None = None,
    ) -> dict[str, Any]:
        """Run full M1..M7 acoustic pairing pipeline and commit checkpoint under optimistic lock."""
        rel = self._release
        retracted = self._retracted_by_release.get(rel.release_id, set())
        intake = SprucePairIntake.from_release(rel, retracted_scopes=retracted)
        norm = AcousticAnchorNormalizer.from_release(rel)
        folder = LuthierDecimalFolder(rel.release_id, self._accum.current_weights().weights_dec)
        arbiter = WolfToneArbiter.from_release(rel)
        auditor = ToneEquivalenceAuditor(rel)

        trays = intake.slice_trays(raw_pairs, tray_width=tray_width, prefix="match")
        master = intake.load_tray(raw_pairs, tray_name="sha-master")
        sha = intake.tray_sha256(master)
        token = request_token or f"{rel.release_id}:{sha[:16]}"

        anchors = norm.fit_multi_tray_anchors(trays)
        normed = [norm.transform_tray(t, anchors) for t in trays]
        folded = folder.fold_trays(normed)
        arbitrated = arbiter.arbitrate(folded, self._accum.current_weights())

        prev_head = self._db.head_checkpoint(rel.release_id)
        self._accum.purge_pending()
        self._accum.stage_trays(
            normed,
            atelier_weights=arbitrated.atelier_weights,
            pair_weights=arbitrated.pair_weights,
        )
        step_rec = self._accum.commit_step()
        ckpt_uid = f"ckpt-{rel.release_id}-s{step_rec.current_step}-{sha[:8]}"
        ckpt = self._accum.make_ckpt(ckpt_uid, pair_count=folded.valid_count)

        try:
            ack = self._db.append_checkpoint(token, ckpt, sha, guard_step=guard_step)
        except VersionLockError:
            if prev_head is not None:
                self._accum.apply_ckpt(prev_head)
            else:
                self._accum.switch_release(rel.release_id, rel.base_weights, step_index=0)
            raise

        if ack.duplicate_hit and prev_head is not None:
            self._accum.apply_ckpt(prev_head)
            final_weights = self._accum.current_weights().as_float_dict()
        else:
            for q_entry in arbitrated.quarantine_entries:
                self._db.store_wolf_quarantine(q_entry)
            if arbitrated.vintage_adjudications:
                self._db.record_trace(
                    rel.release_id,
                    "VINTAGE_ADJUDICATION",
                    {
                        "suspect_count": arbitrated.suspect_vintage_count,
                        "decisions": [adj._asdict() for adj in arbitrated.vintage_adjudications],
                    },
                )
            final_weights = step_rec.weights_float

        reconcile = auditor.audit_arbitration(folded, arbitrated)
        return {
            "release_id": rel.release_id,
            "request_token": ack.request_token,
            "ckpt_uid": ack.ckpt_uid,
            "duplicate_hit": ack.duplicate_hit,
            "valid_pairs": folded.valid_count,
            "masked_pairs": folded.masked_count,
            "mean_score": round(folded.mean_score_float, 8),
            "vintage_kept": arbitrated.vintage_kept_count,
            "vintage_suspect": arbitrated.suspect_vintage_count,
            "suspect_vintage_count": arbitrated.suspect_vintage_count,
            "ranking_safe": reconcile.ranking_safe,
            "ruling_skipped": step_rec.ruling_skipped,
            "vintage_adjudications": [adj._asdict() for adj in arbitrated.vintage_adjudications],
            "updated_weights": {k: round(v, 8) for k, v in final_weights.items()},
            "reconcile": reconcile._asdict(),
            "ranked_matches": [
                {
                    "rank": m.final_rank,
                    "pair_sku": m.pair_sku,
                    "atelier_id": m.atelier_id,
                    "final_score": round(m.final_score_float, 8),
                    "applied_factor": m.applied_factor,
                    "outcome_tag": m.outcome_tag,
                    "wood_age_yrs": m.wood_age_yrs,
                    "wolf_tone_idx": m.wolf_tone_idx,
                }
                for m in arbitrated.ranked_matches
            ],
        }

    def retract_sample(
        self,
        target_scope: str,
        cause_text: str,
        raw_pairs: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        """Retract a late-flagged atelier or pair SKU, invalidate head ckpt, and recompute cleanly."""
        rel = self._release
        head = self._db.head_checkpoint(rel.release_id)
        inv_uid = head.ckpt_uid if head else "none"
        ret_uid = f"ret-{rel.release_id}-{target_scope}"
        self._db.retract_scope(SampleRetraction(ret_uid, rel.release_id, target_scope, inv_uid, cause_text))
        self._retracted_by_release.setdefault(rel.release_id, set()).add(target_scope)

        # Clean reset to release base weights before recomputing without retracted scope
        self._accum.switch_release(rel.release_id, rel.base_weights, step_index=0)
        rebuilt = self.match_pairs(raw_pairs, tray_width=3, request_token=f"rebuild-{ret_uid}")
        return {
            "retract_uid": ret_uid,
            "target_scope": target_scope,
            "invalidated_ckpt_uid": inv_uid,
            "rebuilt": rebuilt,
        }

    def rollback_step(self, restored_step: int, note_text: str = "operator_rollback") -> dict[str, Any]:
        """Rewind checkpoints above restored_step and cleanly synchronize memory accumulator."""
        rel = self._release
        head, entry = self._db.rewind_to_step(rel.release_id, restored_step, note_text)
        if head is not None:
            self._accum.apply_ckpt(head)
        else:
            self._accum.switch_release(rel.release_id, rel.base_weights, step_index=0)
        return {
            "rewind_uid": entry.rewind_uid,
            "prior_step": entry.prior_step,
            "restored_step": entry.restored_step,
            "active_step": self._accum.step_index,
            "pending_pairs": self._accum.pending_pair_count,
            "weights": self._accum.current_weights().as_float_dict(),
        }

    def run_fault_replay(self, raw_pairs: Sequence[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Verify 5-mode rearrangement equivalence, extreme precision, lock conflict, and rollback."""
        pairs = list(raw_pairs) if raw_pairs is not None else self.load_default_pairs()
        auditor = ToneEquivalenceAuditor(self._release)
        parity = auditor.run_five_way_audit(pairs, tray_width=3)
        extreme = auditor.check_extreme_precision()

        base = self.match_pairs(pairs, tray_width=3, request_token="replay-s1")
        s1_step = self._accum.step_index
        s1_weights = self._accum.current_weights().as_str_dict()

        lock_blocked = False
        try:
            self.match_pairs(pairs, tray_width=3, request_token="replay-conflict", guard_step=999)
        except VersionLockError:
            lock_blocked = True
        no_bleed = self._accum.step_index == s1_step and self._accum.current_weights().as_str_dict() == s1_weights

        self.match_pairs(pairs, tray_width=2, request_token="replay-s2")
        rb = self.rollback_step(s1_step, note_text="fault_replay_check")
        rollback_clean = (
            rb["active_step"] == s1_step
            and rb["pending_pairs"] == 0
            and self._accum.current_weights().as_str_dict() == s1_weights
        )
        return {
            "release_id": self._release.release_id,
            "five_way_audit": {
                "all_aligned": parity.all_aligned,
                "order_invariant": parity.order_invariant,
                "peak_score_gap": parity.peak_score_gap,
                "peak_weight_gap": parity.peak_weight_gap,
            },
            "extreme_precision": extreme,
            "version_lock_blocked": lock_blocked,
            "conflict_isolated": no_bleed,
            "rollback_clean": rollback_clean,
            "baseline_ckpt": base["ckpt_uid"],
        }

    def status_summary(self) -> dict[str, Any]:
        rel = self._release
        head = self._db.head_checkpoint(rel.release_id)
        return {
            "release_id": rel.release_id,
            "wal_status": self._db.wal_status(),
            "active_step": self._accum.step_index,
            "head_ckpt": head._asdict() if head else None,
            "quarantined_ateliers": len(self._db.list_wolf_quarantines(rel.release_id)),
            "trace_entries": self._db.trace_count(rel.release_id),
            "retracted_scopes": sorted(self._retracted_by_release.get(rel.release_id, ())),
        }
