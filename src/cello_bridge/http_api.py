"""Functional HTTP dispatcher and ThreadingHTTPServer wrapper for cello_bridge pairing service."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from cello_bridge.pair_accum import ReleaseDriftError
from cello_bridge.pipeline import CelloBridgeCoordinator
from cello_bridge.tone_audit import ToneEquivalenceAuditor
from cello_bridge.workshop_db import VersionLockError

PUBLIC_ENDPOINTS: tuple[tuple[str, str], ...] = (
    ("GET", "/healthz"),
    ("GET", "/routes"),
    ("GET", "/cello/v1/status"),
    ("POST", "/cello/v1/match"),
    ("POST", "/cello/v1/retract"),
    ("POST", "/cello/v1/rollback"),
    ("POST", "/cello/v1/release"),
    ("POST", "/cello/v1/parity"),
)


def _decode_json_body(raw_bytes: bytes) -> tuple[dict[str, Any] | None, str | None]:
    if not raw_bytes:
        return {}, None
    try:
        loaded = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as err:
        return None, f"json_decode_failed: {err}"
    if not isinstance(loaded, dict):
        return None, "payload_must_be_json_object"
    return loaded, None


def dispatch_cello_request(
    coord: CelloBridgeCoordinator,
    verb: str,
    target_url: str,
    raw_bytes: bytes = b"",
) -> tuple[int, dict[str, Any]]:
    """Pure in-process HTTP request dispatcher returning (status_code, response_dict)."""
    path = urlparse(target_url).path
    method = verb.upper().strip()

    if (method, path) not in PUBLIC_ENDPOINTS:
        return 404, {"error": "unknown_route", "method": method, "path": path}

    body, err_msg = _decode_json_body(raw_bytes)
    if err_msg is not None or body is None:
        return 400, {"error": err_msg or "invalid_payload"}

    try:
        if method == "GET" and path == "/healthz":
            return 200, {"healthy": True, "package": "cello_bridge", "release_id": coord.current_release.release_id}

        if method == "GET" and path == "/routes":
            return 200, {"routes": [{"method": m, "path": p} for m, p in PUBLIC_ENDPOINTS]}

        if method == "GET" and path == "/cello/v1/status":
            return 200, coord.status_summary()

        if method == "POST" and path == "/cello/v1/match":
            pairs = body.get("pairs")
            if pairs is None:
                pairs = coord.load_default_pairs()
            if not isinstance(pairs, list):
                raise ValueError("pairs must be a list")
            width = int(body.get("tray_width", 3))
            tok = body.get("request_token")
            g_step = body.get("guard_step")
            return 200, coord.match_pairs(
                raw_pairs=pairs,
                tray_width=width,
                request_token=str(tok) if tok else None,
                guard_step=int(g_step) if g_step is not None else None,
            )

        if method == "POST" and path == "/cello/v1/retract":
            scope = str(body.get("target_scope") or "").strip()
            if not scope:
                raise ValueError("target_scope is required")
            cause = str(body.get("cause_text") or "late_wolf_report")
            pairs = body.get("pairs") if body.get("pairs") is not None else coord.load_default_pairs()
            return 200, coord.retract_sample(scope, cause, pairs)

        if method == "POST" and path == "/cello/v1/rollback":
            if "restored_step" not in body:
                raise ValueError("restored_step is required")
            note = str(body.get("note_text") or "http_rollback")
            return 200, coord.rollback_step(int(body["restored_step"]), note)

        if method == "POST" and path == "/cello/v1/release":
            rel_id = str(body.get("release_id") or "").strip()
            if not rel_id:
                raise ValueError("release_id is required")
            return 200, coord.switch_release(rel_id)

        if method == "POST" and path == "/cello/v1/parity":
            pairs = body.get("pairs") if body.get("pairs") is not None else coord.load_default_pairs()
            width = int(body.get("tray_width", 3))
            aud = ToneEquivalenceAuditor(coord.current_release)
            rep = aud.run_five_way_audit(pairs, tray_width=width)
            return 200, {
                "release_id": rep.release_id,
                "all_aligned": rep.all_aligned,
                "order_invariant": rep.order_invariant,
                "peak_score_gap": rep.peak_score_gap,
                "peak_weight_gap": rep.peak_weight_gap,
                "modes": [t.label for t in rep.traces],
            }
    except VersionLockError as exc:
        return 409, {"error": "version_lock_conflict", "detail": str(exc)}
    except (ReleaseDriftError, KeyError, ValueError) as exc:
        return 400, {"error": "bad_request", "detail": str(exc)}

    return 500, {"error": "unhandled_route"}


class CelloHttpFacade:
    """Thin object facade offering dispatch(method, path, body_bytes) for tests and HTTP handlers."""

    def __init__(self, coordinator: CelloBridgeCoordinator) -> None:
        self._coord = coordinator

    def dispatch(self, method: str, path: str, body_bytes: bytes = b"") -> tuple[int, dict[str, Any]]:
        return dispatch_cello_request(self._coord, method, path, body_bytes)


def create_cello_server(
    coordinator: CelloBridgeCoordinator,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Build a ThreadingHTTPServer bound to CelloBridgeCoordinator."""
    facade = CelloHttpFacade(coordinator)

    class _CelloHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._reply("GET")

        def do_POST(self) -> None:
            self._reply("POST")

        def _reply(self, verb: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            code, data = facade.dispatch(verb, self.path, body)
            encoded = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format_str: str, *args: Any) -> None:
            return

    srv = ThreadingHTTPServer((host, port), _CelloHandler)
    srv.facade = facade  # type: ignore[attr-defined]
    return srv
