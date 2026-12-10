"""Integration tests for cello_bridge coordinator, HTTP facade, retractions, rollback, and CLI."""

from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from cello_bridge.cli import main as cello_cli_main
from cello_bridge.http_api import CelloHttpFacade, create_cello_server
from cello_bridge.pipeline import CelloBridgeCoordinator


class TestCelloBridgeApi(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = CelloBridgeCoordinator(db_file=":memory:")
        self.facade = CelloHttpFacade(self.coord)

    def tearDown(self) -> None:
        self.coord.dispose()

    def test_health_and_route_table_dispatch(self) -> None:
        c1, b1 = self.facade.dispatch("GET", "/healthz")
        self.assertEqual(c1, 200)
        self.assertTrue(b1["healthy"])

        c2, b2 = self.facade.dispatch("GET", "/routes")
        self.assertEqual(c2, 200)
        paths = {r["path"] for r in b2["routes"]}
        self.assertIn("/cello/v1/match", paths)
        self.assertIn("/cello/v1/retract", paths)
        self.assertIn("/cello/v1/rollback", paths)

    def test_idempotent_match_and_version_lock_conflict_keeps_state_clean(self) -> None:
        req = json.dumps({"tray_width": 3, "request_token": "tok-m1", "guard_step": 0}).encode("utf-8")
        s1, r1 = self.facade.dispatch("POST", "/cello/v1/match", req)
        s2, r2 = self.facade.dispatch("POST", "/cello/v1/match", req)
        self.assertEqual(s1, 200)
        self.assertEqual(s2, 200)
        self.assertFalse(r1["duplicate_hit"])
        self.assertTrue(r2["duplicate_hit"])
        self.assertEqual(r1["updated_weights"], r2["updated_weights"])

        stale = json.dumps({"tray_width": 3, "request_token": "tok-stale", "guard_step": 0}).encode("utf-8")
        sc, rc = self.facade.dispatch("POST", "/cello/v1/match", stale)
        self.assertEqual(sc, 409)
        self.assertEqual(rc["error"], "version_lock_conflict")
        _, st = self.facade.dispatch("GET", "/cello/v1/status")
        self.assertEqual(st["active_step"], 1)

    def test_late_retraction_and_rollback_and_release_switch(self) -> None:
        self.facade.dispatch("POST", "/cello/v1/match", json.dumps({"request_token": "step-1"}).encode("utf-8"))
        self.facade.dispatch("POST", "/cello/v1/match", json.dumps({"request_token": "step-2"}).encode("utf-8"))

        crb, brb = self.facade.dispatch(
            "POST", "/cello/v1/rollback", json.dumps({"restored_step": 1, "note_text": "api_rb"}).encode("utf-8")
        )
        self.assertEqual(crb, 200)
        self.assertEqual(brb["active_step"], 1)
        self.assertEqual(brb["pending_pairs"], 0)

        cret, bret = self.facade.dispatch(
            "POST", "/cello/v1/retract", json.dumps({"target_scope": "ATL-WOLF-KILN", "cause_text": "kiln_defect"}).encode("utf-8")
        )
        self.assertEqual(cret, 200)
        ateliers = {m["atelier_id"] for m in bret["rebuilt"]["ranked_matches"]}
        self.assertNotIn("ATL-WOLF-KILN", ateliers)

        crel, brel = self.facade.dispatch(
            "POST", "/cello/v1/release", json.dumps({"release_id": "cremona-r2"}).encode("utf-8")
        )
        self.assertEqual(crel, 200)
        self.assertEqual(brel["release_id"], "cremona-r2")

    def test_parity_endpoint_verifies_rearrangement_alignment(self) -> None:
        code, body = self.facade.dispatch("POST", "/cello/v1/parity", b'{"tray_width": 2}')
        self.assertEqual(code, 200)
        self.assertTrue(body["all_aligned"])
        self.assertTrue(body["order_invariant"])

    def test_ephemeral_server_smoke(self) -> None:
        srv = create_cello_server(self.coord, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        th.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertEqual(data["package"], "cello_bridge")
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2)

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        for argv in (["--workshop-db", ":memory:", "demo"], ["--workshop-db", ":memory:", "bench", "--items", "60", "--batches", "4"], ["--workshop-db", ":memory:", "fault-replay"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cello_cli_main(argv)
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["mode"], argv[2])


if __name__ == "__main__":
    unittest.main()
