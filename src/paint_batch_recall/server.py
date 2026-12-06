"""Standard-library ThreadingHTTPServer JSON API for paint_batch_recall."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .coating_audit_book.service import CoatingAuditBookService
from .core.hazmat_wal import WalConflictError, load_policy_config
from .flashpoint_ban_repo.contracts import EmbargoWindowOverlapError
from .resin_lex_retriever.contracts import PaintBatchRecord

ROUTES_MANIFEST = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness and WAL pool status"},
    {"method": "GET", "path": "/routes", "summary": "Registered JSON API routes"},
    {"method": "GET", "path": "/api/bans/editions", "summary": "List port embargo editions"},
    {"method": "GET", "path": "/api/audit/records", "summary": "Fetch recent recall audit entries"},
    {"method": "POST", "path": "/api/lex/search", "summary": "Resin lexical BM25 retrieval"},
    {"method": "POST", "path": "/api/dense/search", "summary": "Substrate physicochemical dense retrieval"},
    {"method": "POST", "path": "/api/bans/register", "summary": "Register port embargo edition with [start, end) check"},
    {"method": "POST", "path": "/api/bans/promote", "summary": "Promote embargo edition with CAS lock_version"},
    {"method": "POST", "path": "/api/guard/evaluate", "summary": "Evaluate hazmat rules and generate intercept tickets"},
    {"method": "POST", "path": "/api/recall", "summary": "Run full calibrated recall + hazmat embargo pipeline"},
]


class PaintRecallHttpServer(ThreadingHTTPServer):
    """HTTP server holding shared WAL-backed audit book service and sample catalog."""

    def __init__(
        self,
        server_address: tuple[str, int],
        service: CoatingAuditBookService,
        default_catalog: list[dict[str, Any]],
        default_exposures: list[dict[str, Any]],
    ) -> None:
        self.service = service
        self.default_catalog = default_catalog
        self.default_exposures = default_exposures
        super().__init__(server_address, PaintRequestHandler)


class PaintRequestHandler(BaseHTTPRequestHandler):
    """Handles JSON API requests across all 7 recall & hazmat modules."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        srv: PaintRecallHttpServer = self.server  # type: ignore[assignment]
        if parsed.path == "/healthz":
            self._send_json(HTTPStatus.OK, {"status": "ok", "wal": srv.service.wal.wal_status()})
            return
        if parsed.path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": ROUTES_MANIFEST})
            return
        if parsed.path == "/api/bans/editions":
            editions = [ed.to_dict() for ed in srv.service.ban_repo.list_editions()]
            self._send_json(HTTPStatus.OK, {"editions": editions})
            return
        if parsed.path == "/api/audit/records":
            records = srv.service.list_audit_entries()
            self._send_json(HTTPStatus.OK, {"records": records})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": parsed.path})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        srv: PaintRecallHttpServer = self.server  # type: ignore[assignment]
        try:
            body = self._read_json()
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "INVALID_JSON", "detail": str(exc)})
            return

        try:
            if parsed.path == "/api/lex/search":
                catalog = body.get("catalog", srv.default_catalog)
                res = srv.service.lex_service.retrieve_from_dicts(catalog, body)
                self._send_json(HTTPStatus.OK, res)
                return

            if parsed.path == "/api/dense/search":
                catalog = body.get("catalog", srv.default_catalog)
                res = srv.service.dense_service.retrieve_from_dicts(catalog, body)
                self._send_json(HTTPStatus.OK, res)
                return

            if parsed.path == "/api/bans/register":
                expected = body.get("expected_lock_version")
                saved = srv.service.ban_repo.register_from_dict(body, expected_lock_version=expected)
                srv.service.merger.invalidate_cache()
                self._send_json(HTTPStatus.OK, {"edition": saved.to_dict()})
                return

            if parsed.path == "/api/bans/promote":
                edition = srv.service.ban_repo.promote_edition(
                    edition_id=str(body["edition_id"]),
                    target_status=str(body["target_status"]),
                    expected_lock_version=int(body["expected_lock_version"]),
                )
                srv.service.merger.invalidate_cache()
                self._send_json(HTTPStatus.OK, {"edition": edition.to_dict()})
                return

            if parsed.path == "/api/guard/evaluate":
                catalog = [PaintBatchRecord.from_dict(r) for r in body.get("catalog", srv.default_catalog)]
                ev = srv.service.port_guard.evaluate_batches(
                    request_id=str(body.get("request_id", "REQ-HTTP-GUARD")),
                    port_code=str(body.get("port_code", "CN-NGB-DRY3")),
                    query_time_utc=str(body.get("query_time_utc", "2026-12-10T08:00:00Z")),
                    batches=catalog,
                    berth_class=str(body.get("berth_class", "SEA_HOLD")),
                    buyer_metrics=body.get("buyer_metrics"),
                )
                self._send_json(HTTPStatus.OK, ev.to_dict())
                return

            if parsed.path == "/api/recall":
                catalog = body.get("catalog", srv.default_catalog)
                exposures = body.get("exposure_logs", srv.default_exposures)
                result = srv.service.run_recall_pipeline(
                    catalog_rows=catalog,
                    exposure_rows=exposures,
                    query_payload=body,
                    lex_scale=float(body.get("lex_scale", 1.0)),
                    dense_scale=float(body.get("dense_scale", 1.0)),
                )
                self._send_json(HTTPStatus.OK, result.to_dict())
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": parsed.path})
        except WalConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "STALE_LOCK_VERSION", "detail": str(exc)})
        except EmbargoWindowOverlapError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "EMB_WINDOW_OVERLAP", "detail": str(exc)})
        except (KeyError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "BAD_REQUEST", "detail": str(exc)})


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 18409,
    db_path: str | None = None,
    seed_samples: bool = True,
) -> PaintRecallHttpServer:
    root = Path(__file__).resolve().parents[2]
    sdir = root / "sample_data"
    catalog_data = json.loads((sdir / "shipyard_coating_catalog.json").read_text(encoding="utf-8"))
    rollout_data = json.loads((sdir / "hazmat_ban_rollout.json").read_text(encoding="utf-8"))
    policy = load_policy_config(root / "configs" / "hazmat_policy.json")
    resolved_db = db_path or os.environ.get("PAINT_DB_PATH") or str(Path(tempfile.gettempdir()) / "paint_batch_recall.db")
    service = CoatingAuditBookService(db_path=resolved_db, policy=policy)
    if seed_samples:
        service.seed_embargo_editions(rollout_data["editions"])
    return PaintRecallHttpServer(
        (host, port),
        service=service,
        default_catalog=catalog_data["catalog"],
        default_exposures=catalog_data["exposure_logs"],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="paint_batch_recall HTTP API server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "18409")))
    parser.add_argument("--db-path", default=None)
    args = parser.parse_args(argv)
    server = create_http_server(host=args.host, port=args.port, db_path=args.db_path)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.service.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
