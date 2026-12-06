"""End-to-end integration tests for WAL propagation, CLI commands, and HTTP API."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from paint_batch_recall.cli import run_degraded, run_demo, run_guard_check, run_recall_query
from paint_batch_recall.server import create_http_server


class TestPaintBatchRecallEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmpdir.name) / "e2e.db")
        self.server = create_http_server(host="127.0.0.1", port=0, db_path=self.db_path)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.service.close()
        self.server.server_close()
        self.thread.join(timeout=3.0)
        self.tmpdir.cleanup()

    def _request(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{self.port}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_healthz_and_routes_endpoints(self) -> None:
        status_h, health = self._request("GET", "/healthz")
        self.assertEqual(status_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["wal"]["journal_mode"], "wal")

        status_r, routes = self._request("GET", "/routes")
        self.assertEqual(status_r, 200)
        paths = {r["path"] for r in routes["routes"]}
        self.assertIn("/api/recall", paths)
        self.assertIn("/api/bans/promote", paths)

    def test_http_recall_and_audit_persistence(self) -> None:
        status, payload = self._request(
            "POST",
            "/api/recall",
            {
                "query_id": "Q-HTTP-1",
                "text": "epoxy ballast tank imo pspc",
                "target_port": "CN-NGB-DRY3",
                "target_substrate": "carbon steel",
                "query_time_utc": "2026-12-10T08:00:00Z",
                "relevant_ids": ["PB-EPX-901", "PB-EPX-907"],
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["conserved"])
        blocked_ids = {r["batch_id"] for r in payload["intercepted"]}
        self.assertIn("PB-ZNC-402", blocked_ids)

        st_aud, aud_payload = self._request("GET", "/api/audit/records")
        self.assertEqual(st_aud, 200)
        self.assertGreaterEqual(len(aud_payload["records"]), 1)

    def test_http_wal_propagation_ban_promotion_invalidates_and_reblocks(self) -> None:
        """WAL propagation: flashpoint_ban_repo -> hazmat_port_guard & coating_rrf_merger -> coating_audit_book."""
        st_overlap, ov_body = self._request(
            "POST",
            "/api/bans/register",
            {
                "edition_id": "EMB-OVERLAP-HTTP",
                "port_code": "CN-NGB-DRY3",
                "effective_start": "2026-12-05T00:00:00Z",
                "effective_end": "2026-12-20T00:00:00Z",
                "status": "ACTIVE",
                "rules": [],
            },
        )
        self.assertEqual(st_overlap, 409)
        self.assertEqual(ov_body["error"], "EMB_WINDOW_OVERLAP")

        st_stale, stale_body = self._request(
            "POST",
            "/api/bans/promote",
            {"edition_id": "EMB-2026-12-B", "target_status": "ACTIVE", "expected_lock_version": 99},
        )
        self.assertEqual(st_stale, 409)
        self.assertEqual(stale_body["error"], "STALE_LOCK_VERSION")

        st_ok, promoted = self._request(
            "POST",
            "/api/bans/promote",
            {"edition_id": "EMB-2026-12-B", "target_status": "ACTIVE", "expected_lock_version": 1},
        )
        self.assertEqual(st_ok, 200)
        self.assertEqual(promoted["edition"]["status"], "ACTIVE")

        st_rec, rec = self._request(
            "POST",
            "/api/recall",
            {
                "query_id": "Q-HTTP-AFTER",
                "text": "polyurethane antifouling topside",
                "target_port": "CN-NGB-DRY3",
                "query_time_utc": "2026-12-18T08:00:00Z",
            },
        )
        self.assertEqual(st_rec, 200)
        self.assertEqual(rec["edition_id"], "EMB-2026-12-B")
        blocked = {r["batch_id"] for r in rec["intercepted"]}
        self.assertIn("PB-AFL-330", blocked)
        self.assertIn("PB-PUF-210", blocked)

    def test_http_lex_dense_and_guard_endpoints(self) -> None:
        st1, lex = self._request("POST", "/api/lex/search", {"query_text": "polysiloxane"})
        self.assertEqual(st1, 200)
        self.assertEqual(lex["hits"][0]["batch_id"], "PB-PSX-518")

        st2, dense = self._request("POST", "/api/dense/search", {"target_substrate": "ballast tank", "query_text": "epoxy"})
        self.assertEqual(st2, 200)
        self.assertEqual(dense["status_code"], "OK")

        st3, guard = self._request("POST", "/api/guard/evaluate", {"port_code": "CN-NGB-DRY3", "query_time_utc": "2026-12-10T08:00:00Z"})
        self.assertEqual(st3, 200)
        self.assertIn("PB-ZNC-402", {r["batch_id"] for r in guard["intercepted_records"]})

    def test_cli_demo_and_degraded_modes(self) -> None:
        demo_out = run_demo(db_path=str(Path(self.tmpdir.name) / "cli_demo.db"))
        self.assertTrue(demo_out["scale_invariant"])
        self.assertTrue(demo_out["replay_check"]["conserved"])

        deg_out = run_degraded(db_path=str(Path(self.tmpdir.name) / "cli_deg.db"))
        self.assertIn("EMB_WINDOW_OVERLAP", deg_out["overlap_guard"])
        self.assertIn("STALE_LOCK_VERSION", deg_out["stale_cas_guard"])
        self.assertAlmostEqual(deg_out["extreme_softmax_sum"], 1.0, places=8)
        self.assertTrue(deg_out["welford_finite"])
        self.assertEqual(deg_out["empty_relevant_metrics"]["status_code"], "EMPTY_RELEVANT_SET")

    def test_cli_domain_subcommands_recall_and_guard_check(self) -> None:
        rec = run_recall_query("epoxy ballast tank", "CN-NGB-DRY3", 5)
        self.assertTrue(rec["conserved"])
        self.assertGreaterEqual(len(rec["candidates"]), 1)

        grd = run_guard_check("CN-NGB-DRY3", "2026-12-10T08:00:00Z")
        self.assertEqual(grd["edition_id"], "EMB-2026-12-A")


if __name__ == "__main__":
    unittest.main()
