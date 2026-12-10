"""Unit tests for M6 workshop_db SQLite WAL persistence, retractions, and optimistic rollbacks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cello_bridge.workshop_db import (
    CkptRecord,
    SampleRetraction,
    VersionLockError,
    WolfQuarantineEntry,
    WorkshopCatalogDb,
)


class TestWorkshopCatalogDb(unittest.TestCase):
    def setUp(self) -> None:
        self.db = WorkshopCatalogDb(":memory:")
        self.rel = self.db.publish_release(
            release_id="cremona-r1",
            horizon_unix=1765400000,
            base_weights={"grain_pitch_mm": -0.24, "sound_vel_kms": 0.45, "bridge_arch_mm": 0.21, "damping_q_inv": -0.32},
            policy_config={"step_alpha": 0.06, "norm_cap": 1.4},
        )

    def tearDown(self) -> None:
        self.db.dispose()

    def test_file_backed_workshop_db_uses_wal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fpath = Path(tmp) / "workshop.sqlite3"
            disk_db = WorkshopCatalogDb(fpath)
            try:
                self.assertEqual(disk_db.wal_status(), "wal")
            finally:
                disk_db.dispose()

    def test_release_publish_optimistic_rev_guard(self) -> None:
        self.assertEqual(self.rel.release_rev, 1)
        nxt = self.db.publish_release(
            "cremona-r1", 1765400500, self.rel.base_weights, self.rel.policy_config, guard_rev=1
        )
        self.assertEqual(nxt.release_rev, 2)
        with self.assertRaises(VersionLockError):
            self.db.publish_release("cremona-r1", 1765400900, {}, {}, guard_rev=1)

    def test_idempotent_checkpoint_append_deduplicates_token(self) -> None:
        ckpt = CkptRecord("ck-1", "cremona-r1", 1, 8, {"sound_vel_kms": "0.46"}, "LIVE")
        a1 = self.db.append_checkpoint("tok-1", ckpt, "sha-1", guard_step=0)
        a2 = self.db.append_checkpoint("tok-1", ckpt, "sha-1", guard_step=0)
        self.assertFalse(a1.duplicate_hit)
        self.assertTrue(a2.duplicate_hit)
        self.assertEqual(a1.ckpt_uid, a2.ckpt_uid)

    def test_checkpoint_optimistic_step_guard_blocks_stale_writer(self) -> None:
        c1 = CkptRecord("ck-a", "cremona-r1", 1, 6, {"sound_vel_kms": "0.46"}, "LIVE")
        self.db.append_checkpoint("tok-a", c1, "sha-a", guard_step=0)
        c2 = CkptRecord("ck-b", "cremona-r1", 2, 6, {"sound_vel_kms": "0.47"}, "LIVE")
        with self.assertRaises(VersionLockError):
            self.db.append_checkpoint("tok-b", c2, "sha-b", guard_step=0)

    def test_late_sample_retraction_invalidates_checkpoint(self) -> None:
        c1 = CkptRecord("ck-ret", "cremona-r1", 1, 7, {"sound_vel_kms": "0.45"}, "LIVE")
        self.db.append_checkpoint("tok-ret", c1, "sha-ret")
        self.db.retract_scope(
            SampleRetraction("ret-1", "cremona-r1", "ATL-WOLF-KILN", "ck-ret", "cracked_soundboard")
        )
        self.assertIsNone(self.db.head_checkpoint("cremona-r1"))

    def test_rewind_to_step_restores_earlier_checkpoint(self) -> None:
        c1 = CkptRecord("ck-s1", "cremona-r1", 1, 5, {"sound_vel_kms": "0.451"}, "LIVE")
        c2 = CkptRecord("ck-s2", "cremona-r1", 2, 5, {"sound_vel_kms": "0.499"}, "LIVE")
        self.db.append_checkpoint("t-s1", c1, "s1")
        self.db.append_checkpoint("t-s2", c2, "s2")
        head, log = self.db.rewind_to_step("cremona-r1", restored_step=1, note_text="wolf_spike")
        self.assertIsNotNone(head)
        assert head is not None
        self.assertEqual(head.ckpt_uid, "ck-s1")
        self.assertEqual(log.prior_step, 2)
        self.assertEqual(log.restored_step, 1)

    def test_wolf_quarantine_persistence_and_trace_count(self) -> None:
        q = WolfQuarantineEntry("ATL-WOLF-KILN", "cremona-r1", "SEVERE_WOLF_RESONANCE", 0.71, 2, ("CB-WF-008",))
        self.db.store_wolf_quarantine(q)
        rows = self.db.list_wolf_quarantines("cremona-r1")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].vintage_kept, ("CB-WF-008",))
        self.assertGreaterEqual(self.db.trace_count("cremona-r1"), 2)


if __name__ == "__main__":
    unittest.main()
