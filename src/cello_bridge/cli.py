"""CLI runner for cello_bridge pairing demo, O(N) benchmark, fault replay, and HTTP server."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Callable, Sequence

from cello_bridge.http_api import create_cello_server
from cello_bridge.pipeline import CelloBridgeCoordinator
from cello_bridge.tone_audit import ToneEquivalenceAuditor


def _run_demo(coord: CelloBridgeCoordinator, opts: argparse.Namespace) -> dict[str, object]:
    if opts.release:
        coord.switch_release(opts.release)
    pairs = coord.load_default_pairs()
    matched = coord.match_pairs(pairs, tray_width=opts.tray_width, request_token="cli-demo-token")
    return {"mode": "demo", "match": matched, "status": coord.status_summary()}


def _run_bench(coord: CelloBridgeCoordinator, opts: argparse.Namespace) -> dict[str, object]:
    auditor = ToneEquivalenceAuditor(coord.current_release)
    res = auditor.measure_benchmark(total_pairs=opts.items, tray_count=opts.batches)
    return {"mode": "bench", "benchmark": res._asdict()}


def _run_fault_replay(coord: CelloBridgeCoordinator, opts: argparse.Namespace) -> dict[str, object]:
    if opts.release:
        coord.switch_release(opts.release)
    return {"mode": "fault-replay", "report": coord.run_fault_replay()}


_COMMAND_HANDLERS: dict[str, Callable[[CelloBridgeCoordinator, argparse.Namespace], dict[str, object]]] = {
    "demo": _run_demo,
    "bench": _run_bench,
    "fault-replay": _run_fault_replay,
}


def _parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="cello_bridge.cli",
        description="Cello spruce soundboard and maple bridge acoustic pairing CLI",
    )
    ap.add_argument(
        "--workshop-db",
        default=os.environ.get("CELLO_WORKSHOP_DB", ":memory:"),
        help="SQLite WAL file path or :memory:",
    )
    sub = ap.add_subparsers(dest="subcmd", required=True)

    s_demo = sub.add_parser("demo", help="Run sample spruce-bridge acoustic pairing micro-batches")
    s_demo.add_argument("--tray-width", type=int, default=3, help="Micro-batch tray width")
    s_demo.add_argument("--release", default=None, help="Release identifier override")

    s_bench = sub.add_parser("bench", help="Measure O(N) throughput, P95 tray latency, and peak KB")
    s_bench.add_argument("--items", type=int, default=400, help="Total synthetic acoustic pairs")
    s_bench.add_argument("--batches", type=int, default=8, help="Tray count")

    s_fault = sub.add_parser("fault-replay", help="Replay five-mode equivalence, precision, and rollback")
    s_fault.add_argument("--release", default=None, help="Release identifier override")

    s_serve = sub.add_parser("serve", help="Start stdlib ThreadingHTTPServer API")
    s_serve.add_argument("--host", default="0.0.0.0", help="Listen interface")
    s_serve.add_argument("--port", type=int, default=8000, help="Listen TCP port")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    opts = _parse_cli_args(argv)
    db_file = ":memory:" if opts.subcmd == "fault-replay" else opts.workshop_db
    coord = CelloBridgeCoordinator(db_file=db_file)
    try:
        if opts.subcmd == "serve":
            srv = create_cello_server(coord, host=opts.host, port=opts.port)
            startup = {
                "mode": "serve",
                "url": f"http://{opts.host}:{opts.port}",
                "release_id": coord.current_release.release_id,
                "wal_status": coord.catalog_db.wal_status(),
            }
            print(json.dumps(startup, ensure_ascii=False), flush=True)
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                srv.server_close()
            return 0

        handler = _COMMAND_HANDLERS[opts.subcmd]
        result = handler(coord, opts)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    finally:
        coord.dispose()


if __name__ == "__main__":
    sys.exit(main())
