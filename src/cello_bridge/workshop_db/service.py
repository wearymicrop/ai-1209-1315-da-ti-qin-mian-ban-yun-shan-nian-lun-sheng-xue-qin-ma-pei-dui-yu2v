"""SQLite WAL catalog managing cello pairing releases, checkpoints, retractions, and rollbacks."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .contracts import (
    AcousticRelease,
    CkptRecord,
    DedupAck,
    RewindLogEntry,
    SampleRetraction,
    VersionLockError,
    WolfQuarantineEntry,
)

TABLE_DEFINITIONS = (
    "CREATE TABLE IF NOT EXISTS acoust_releases ("
    "release_id TEXT PRIMARY KEY, release_rev INTEGER NOT NULL, horizon_unix INTEGER NOT NULL, "
    "weights_doc TEXT NOT NULL, policy_doc TEXT NOT NULL, is_current INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS acoust_ckpt_log ("
    "ckpt_uid TEXT PRIMARY KEY, release_id TEXT NOT NULL, step_index INTEGER NOT NULL, "
    "pair_count INTEGER NOT NULL, weights_doc TEXT NOT NULL, lifecycle_state TEXT NOT NULL, "
    "FOREIGN KEY(release_id) REFERENCES acoust_releases(release_id))",
    "CREATE TABLE IF NOT EXISTS acoust_dedup_tokens ("
    "request_token TEXT PRIMARY KEY, ckpt_uid TEXT NOT NULL, release_id TEXT NOT NULL, batch_sha TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS acoust_wolf_quarantine ("
    "entry_id INTEGER PRIMARY KEY AUTOINCREMENT, atelier_id TEXT NOT NULL, release_id TEXT NOT NULL, "
    "flag_reason TEXT NOT NULL, mean_wolf_idx REAL NOT NULL, pair_total INTEGER NOT NULL, vintage_doc TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS acoust_sample_retractions ("
    "retract_uid TEXT PRIMARY KEY, release_id TEXT NOT NULL, target_scope TEXT NOT NULL, "
    "invalidated_ckpt_uid TEXT NOT NULL, cause_text TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS acoust_rewind_history ("
    "rewind_uid TEXT PRIMARY KEY, release_id TEXT NOT NULL, prior_step INTEGER NOT NULL, "
    "restored_step INTEGER NOT NULL, note_text TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS acoust_trace_book ("
    "trace_id INTEGER PRIMARY KEY AUTOINCREMENT, release_id TEXT NOT NULL, op_name TEXT NOT NULL, meta_doc TEXT NOT NULL)",
)


class WorkshopCatalogDb:
    """SQLite WAL backing store for luthier acoustic releases, checkpoints, and retractions."""

    def __init__(self, db_file: str | Path = ":memory:") -> None:
        self._file_str = str(db_file)
        if self._file_str != ":memory:":
            Path(self._file_str).parent.mkdir(parents=True, exist_ok=True)
        self._handle = sqlite3.connect(self._file_str, check_same_thread=False)
        self._handle.row_factory = sqlite3.Row
        if self._file_str != ":memory:":
            self._handle.execute("PRAGMA journal_mode=WAL")
        self._handle.execute("PRAGMA synchronous=NORMAL")
        self._handle.execute("PRAGMA foreign_keys=ON")
        with self._handle:
            for stmt in TABLE_DEFINITIONS:
                self._handle.execute(stmt)

    def dispose(self) -> None:
        self._handle.close()

    def wal_status(self) -> str:
        rec = self._handle.execute("PRAGMA journal_mode").fetchone()
        return str(rec[0]).lower() if rec else "unknown"

    def publish_release(
        self,
        release_id: str,
        horizon_unix: int,
        base_weights: dict[str, Any],
        policy_config: dict[str, Any],
        guard_rev: int | None = None,
        set_current: bool = True,
    ) -> AcousticRelease:
        """Store or increment an acoustic pairing release under optimistic revision check."""
        found = self._handle.execute(
            "SELECT release_rev FROM acoust_releases WHERE release_id = ?", (release_id,)
        ).fetchone()
        existing_rev = int(found["release_rev"]) if found else 0
        if guard_rev is not None and existing_rev != guard_rev:
            raise VersionLockError(f"Release '{release_id}' expected rev {guard_rev}, saw {existing_rev}")
        next_rev = existing_rev + 1
        w_str_map = {k: str(v) for k, v in sorted(base_weights.items())}
        with self._handle:
            if set_current:
                self._handle.execute("UPDATE acoust_releases SET is_current = 0")
            self._handle.execute(
                "INSERT INTO acoust_releases (release_id, release_rev, horizon_unix, weights_doc, policy_doc, is_current) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(release_id) DO UPDATE SET "
                "release_rev=excluded.release_rev, horizon_unix=excluded.horizon_unix, "
                "weights_doc=excluded.weights_doc, policy_doc=excluded.policy_doc, is_current=excluded.is_current",
                (release_id, next_rev, horizon_unix, json.dumps(w_str_map), json.dumps(policy_config), 1 if set_current else 0),
            )
            self._write_trace(release_id, "RELEASE_PUBLISHED", {"rev": next_rev, "current": set_current})
        return AcousticRelease(release_id, next_rev, horizon_unix, w_str_map, dict(policy_config), set_current)

    def get_release(self, release_id: str | None = None) -> AcousticRelease | None:
        sql, params = (
            ("SELECT * FROM acoust_releases WHERE release_id = ?", (release_id,))
            if release_id
            else ("SELECT * FROM acoust_releases WHERE is_current = 1 LIMIT 1", ())
        )
        row = self._handle.execute(sql, params).fetchone()
        if row is None:
            return None
        return AcousticRelease(
            row["release_id"],
            int(row["release_rev"]),
            int(row["horizon_unix"]),
            json.loads(row["weights_doc"]),
            json.loads(row["policy_doc"]),
            bool(row["is_current"]),
        )

    def append_checkpoint(
        self,
        request_token: str,
        ckpt: CkptRecord,
        batch_sha: str,
        guard_step: int | None = None,
    ) -> DedupAck:
        """Persist checkpoint idempotently with optional optimistic step guard."""
        dup = self._handle.execute(
            "SELECT * FROM acoust_dedup_tokens WHERE request_token = ?", (request_token,)
        ).fetchone()
        if dup is not None:
            dup_ckpt = self._handle.execute(
                "SELECT lifecycle_state FROM acoust_ckpt_log WHERE ckpt_uid = ?",
                (dup["ckpt_uid"],),
            ).fetchone()
            # A live prior attempt is a true idempotent replay. If its checkpoint
            # was later rewound/retracted, the same-token rerun is a fresh commit
            # and falls through to revive the deterministic checkpoint slot.
            if dup_ckpt is None or dup_ckpt["lifecycle_state"] == "LIVE":
                return DedupAck(dup["request_token"], dup["ckpt_uid"], dup["release_id"], dup["batch_sha"], True)

        top = self._handle.execute(
            "SELECT COALESCE(MAX(step_index), 0) AS max_step FROM acoust_ckpt_log "
            "WHERE release_id = ? AND lifecycle_state = 'LIVE'",
            (ckpt.release_id,),
        ).fetchone()
        live_step = int(top["max_step"]) if top else 0
        if guard_step is not None and live_step != guard_step:
            raise VersionLockError(f"Step guard failed for '{ckpt.release_id}': expected {guard_step}, live {live_step}")

        with self._handle:
            # A rollback marks later checkpoints REWOUND but keeps their rows; a
            # deterministic rerun of the same (release, step, batch) then reuses
            # the same ckpt_uid. Upsert revives that slot with the recomputed
            # checkpoint so rollback-rerun stays aligned instead of hitting a PK
            # collision. Dedup-token early returns above preserve idempotency for
            # identical request tokens.
            self._handle.execute(
                "INSERT INTO acoust_ckpt_log (ckpt_uid, release_id, step_index, pair_count, weights_doc, lifecycle_state) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(ckpt_uid) DO UPDATE SET "
                "release_id=excluded.release_id, step_index=excluded.step_index, "
                "pair_count=excluded.pair_count, weights_doc=excluded.weights_doc, "
                "lifecycle_state=excluded.lifecycle_state",
                (ckpt.ckpt_uid, ckpt.release_id, ckpt.step_index, ckpt.pair_count, json.dumps(ckpt.weights_decimal_str), ckpt.lifecycle_state),
            )
            self._handle.execute(
                "INSERT INTO acoust_dedup_tokens (request_token, ckpt_uid, release_id, batch_sha) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(request_token) DO UPDATE SET "
                "ckpt_uid=excluded.ckpt_uid, release_id=excluded.release_id, batch_sha=excluded.batch_sha",
                (request_token, ckpt.ckpt_uid, ckpt.release_id, batch_sha),
            )
            self._write_trace(ckpt.release_id, "CKPT_APPENDED", {"uid": ckpt.ckpt_uid, "step": ckpt.step_index})
        return DedupAck(request_token, ckpt.ckpt_uid, ckpt.release_id, batch_sha, False)

    def head_checkpoint(self, release_id: str) -> CkptRecord | None:
        row = self._handle.execute(
            "SELECT * FROM acoust_ckpt_log WHERE release_id = ? AND lifecycle_state = 'LIVE' "
            "ORDER BY step_index DESC, ckpt_uid DESC LIMIT 1",
            (release_id,),
        ).fetchone()
        if row is None:
            return None
        return CkptRecord(
            row["ckpt_uid"], row["release_id"], int(row["step_index"]),
            int(row["pair_count"]), json.loads(row["weights_doc"]), row["lifecycle_state"],
        )

    def retract_scope(self, retraction: SampleRetraction) -> SampleRetraction:
        """Record a late sample or atelier retraction and invalidate the affected checkpoint."""
        with self._handle:
            self._handle.execute(
                "INSERT OR REPLACE INTO acoust_sample_retractions "
                "(retract_uid, release_id, target_scope, invalidated_ckpt_uid, cause_text) VALUES (?, ?, ?, ?, ?)",
                (retraction.retract_uid, retraction.release_id, retraction.target_scope, retraction.invalidated_ckpt_uid, retraction.cause_text),
            )
            self._handle.execute(
                "UPDATE acoust_ckpt_log SET lifecycle_state = 'RETRACTED' WHERE ckpt_uid = ? AND release_id = ?",
                (retraction.invalidated_ckpt_uid, retraction.release_id),
            )
            self._write_trace(retraction.release_id, "SAMPLE_RETRACTED", {"scope": retraction.target_scope, "ckpt": retraction.invalidated_ckpt_uid})
        return retraction

    def rewind_to_step(self, release_id: str, restored_step: int, note_text: str) -> tuple[CkptRecord | None, RewindLogEntry]:
        """Rewind LIVE checkpoints beyond restored_step and record an immutable rewind entry."""
        top = self._handle.execute(
            "SELECT COALESCE(MAX(step_index), 0) AS max_step FROM acoust_ckpt_log "
            "WHERE release_id = ? AND lifecycle_state = 'LIVE'",
            (release_id,),
        ).fetchone()
        prior_step = int(top["max_step"]) if top else 0
        uid = f"rw-{release_id}-{prior_step}-{restored_step}"
        with self._handle:
            self._handle.execute(
                "UPDATE acoust_ckpt_log SET lifecycle_state = 'REWOUND' "
                "WHERE release_id = ? AND step_index > ? AND lifecycle_state = 'LIVE'",
                (release_id, restored_step),
            )
            self._handle.execute(
                "INSERT OR REPLACE INTO acoust_rewind_history "
                "(rewind_uid, release_id, prior_step, restored_step, note_text) VALUES (?, ?, ?, ?, ?)",
                (uid, release_id, prior_step, restored_step, note_text),
            )
            self._write_trace(release_id, "CKPT_REWIND", {"from": prior_step, "to": restored_step})
        return self.head_checkpoint(release_id), RewindLogEntry(uid, release_id, prior_step, restored_step, note_text)

    def store_wolf_quarantine(self, entry: WolfQuarantineEntry) -> None:
        with self._handle:
            self._handle.execute(
                "INSERT INTO acoust_wolf_quarantine "
                "(atelier_id, release_id, flag_reason, mean_wolf_idx, pair_total, vintage_doc) VALUES (?, ?, ?, ?, ?, ?)",
                (entry.atelier_id, entry.release_id, entry.flag_reason, entry.mean_wolf_idx, entry.pair_total, json.dumps(list(entry.vintage_kept))),
            )
            self._write_trace(entry.release_id, "WOLF_QUARANTINE", {"atelier": entry.atelier_id, "reason": entry.flag_reason})

    def list_wolf_quarantines(self, release_id: str) -> list[WolfQuarantineEntry]:
        rows = self._handle.execute(
            "SELECT * FROM acoust_wolf_quarantine WHERE release_id = ? ORDER BY entry_id ASC", (release_id,)
        ).fetchall()
        return [
            WolfQuarantineEntry(
                r["atelier_id"], r["release_id"], r["flag_reason"],
                float(r["mean_wolf_idx"]), int(r["pair_total"]), tuple(json.loads(r["vintage_doc"])),
            )
            for r in rows
        ]

    def trace_count(self, release_id: str) -> int:
        row = self._handle.execute(
            "SELECT COUNT(*) AS total FROM acoust_trace_book WHERE release_id = ?", (release_id,)
        ).fetchone()
        return int(row["total"]) if row else 0

    def record_trace(self, release_id: str, op_name: str, meta: dict[str, Any]) -> None:
        """Append an immutable diagnostic trace record (e.g. vintage adjudication basis)."""
        self._write_trace(release_id, op_name, meta)

    def _write_trace(self, release_id: str, op_name: str, meta: dict[str, Any]) -> None:
        self._handle.execute(
            "INSERT INTO acoust_trace_book (release_id, op_name, meta_doc) VALUES (?, ?, ?)",
            (release_id, op_name, json.dumps(meta, sort_keys=True)),
        )
