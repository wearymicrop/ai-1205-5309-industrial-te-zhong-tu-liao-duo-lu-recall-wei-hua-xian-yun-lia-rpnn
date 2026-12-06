"""Unit tests for coating_audit_book conservation, safe metrics, and replay verification."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from paint_batch_recall.coating_audit_book import CoatingAuditBookService
from paint_batch_recall.coating_audit_book.audit_verifier import compute_safe_recall_metrics


def _load_sample_bundle() -> tuple[list[dict], list[dict], dict, list[dict]]:
    root = Path(__file__).resolve().parents[1] / "sample_data"
    cat = json.loads((root / "shipyard_coating_catalog.json").read_text(encoding="utf-8"))
    roll = json.loads((root / "hazmat_ban_rollout.json").read_text(encoding="utf-8"))
    return cat["catalog"], cat["exposure_logs"], cat["queries"][0], roll["editions"]


class TestCoatingAuditBook(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.svc = CoatingAuditBookService(db_path=str(Path(self.tmpdir.name) / "audit.db"))
        self.catalog, self.exposures, self.query, self.editions = _load_sample_bundle()
        self.svc.seed_embargo_editions(self.editions)

    def tearDown(self) -> None:
        self.svc.close()
        self.tmpdir.cleanup()

    def test_full_pipeline_persists_conserved_audit_entry(self) -> None:
        res = self.svc.run_recall_pipeline(self.catalog, self.exposures, self.query)
        self.assertTrue(res.conserved)
        self.assertEqual(res.edition_id, "EMB-2026-12-A")
        self.assertEqual(res.metrics.status_code, "OK")
        self.assertGreater(res.metrics.ndcg_at_k, 0.0)
        entries = self.svc.list_audit_entries()
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["audit_id"], res.audit_id)

    def test_empty_relevant_ids_returns_safe_zero_metrics(self) -> None:
        """empty relevant_ids does not raise ZeroDivisionError."""
        q_empty = dict(self.query)
        q_empty["relevant_ids"] = []
        res = self.svc.run_recall_pipeline(self.catalog, self.exposures, q_empty)
        self.assertEqual(res.metrics.status_code, "EMPTY_RELEVANT_SET")
        self.assertEqual(res.metrics.recall_at_k, 0.0)
        self.assertEqual(res.metrics.ndcg_at_k, 0.0)

    def test_compute_safe_recall_metrics_handles_empty_ranked_list(self) -> None:
        """empty ranked results with non-empty relevant set returns EMPTY_RANKED_RESULTS."""
        m = compute_safe_recall_metrics([], ["PB-EPX-901"], k=5)
        self.assertEqual(m.status_code, "EMPTY_RANKED_RESULTS")
        self.assertEqual(m.recall_at_k, 0.0)

    def test_replay_audit_matches_persisted_edition_and_counts(self) -> None:
        res = self.svc.run_recall_pipeline(self.catalog, self.exposures, self.query)
        replay = self.svc.replay_audit(res.audit_id)
        self.assertTrue(replay["conserved"])
        self.assertEqual(replay["edition_id"], res.edition_id)
        self.assertEqual(replay["candidate_count"], len(res.candidates))
        self.assertEqual(replay["intercepted_count"], len(res.intercepted))

    def test_replay_unknown_audit_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            self.svc.replay_audit("AUD-MISSING")

    def test_promoting_stricter_edition_updates_audit_intercepts(self) -> None:
        r_before = self.svc.run_recall_pipeline(self.catalog, self.exposures, self.query)
        ed_b = self.svc.ban_repo.get_edition("EMB-2026-12-B")
        assert ed_b is not None
        self.svc.ban_repo.promote_edition("EMB-2026-12-B", "ACTIVE", expected_lock_version=ed_b.lock_version)
        q_later = dict(self.query)
        q_later["query_time_utc"] = "2026-12-18T08:00:00Z"
        r_after = self.svc.run_recall_pipeline(self.catalog, self.exposures, q_later)
        self.assertEqual(r_after.edition_id, "EMB-2026-12-B")
        self.assertGreater(len(r_after.intercepted), len(r_before.intercepted))


if __name__ == "__main__":
    unittest.main()
