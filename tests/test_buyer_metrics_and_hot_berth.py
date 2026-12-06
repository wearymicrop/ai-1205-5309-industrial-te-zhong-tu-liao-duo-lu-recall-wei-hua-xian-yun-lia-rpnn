"""Regression tests for composite rule facets, buyer degradation, hot-berth fallback,
cache invalidation on buyer metric change, and audit count reconciliation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from paint_batch_recall.coating_audit_book.service import CoatingAuditBookService
from paint_batch_recall.core import HazmatWalPool, load_policy_config
from paint_batch_recall.flashpoint_ban_repo import (
    EmbargoRuleEntry,
    FlashpointBanRepoService,
    PortEmbargoEdition,
)
from paint_batch_recall.hazmat_port_guard import HazmatPortGuardService
from paint_batch_recall.resin_lex_retriever import (
    LexCandidateHit,
    LexLaneOutput,
    PaintBatchRecord,
)
from paint_batch_recall.spec_pos_debias import SpecPosDebiasService
from paint_batch_recall.substrate_embed_lane import DenseCandidateHit, DenseLaneOutput


def _batch(batch_id, flashpoint, voc, stock, un_class="UN1263-PGIII") -> PaintBatchRecord:
    return PaintBatchRecord(
        batch_id=batch_id,
        product_name=batch_id,
        resin_family="epoxy amine",
        substrate_tags="carbon steel ballast tank",
        spec_code="IMO-PSPC",
        curing_notes="amine",
        flashpoint_c=flashpoint,
        voc_g_per_l=voc,
        dft_microns=250.0,
        max_temp_c=120.0,
        un_class=un_class,
        warehouse_bay="BAY-1",
        stock_liters=stock,
    )


class TestCompositeRuleFacets(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.wal = HazmatWalPool(Path(self.tmpdir.name) / "guard.db")
        self.repo = FlashpointBanRepoService(self.wal)
        self.guard = HazmatPortGuardService(self.wal, self.repo, load_policy_config())

    def tearDown(self) -> None:
        self.wal.close()
        self.tmpdir.cleanup()

    def test_single_min_flashpoint_rule_also_judges_voc_and_un_class(self) -> None:
        """A lone MIN_FLASHPOINT rule must not ignore the VOC/UN dimensions."""
        rule = EmbargoRuleEntry("RULE-FP", 10, "MIN_FLASHPOINT", 25.0, 300.0, ("UN1263-PGI",), "FLASHPOINT_BELOW_PORT_MIN")
        edition = PortEmbargoEdition("ED-C", "PORT-C", "2026-12-01T00:00:00Z", "2026-12-31T00:00:00Z", "ACTIVE", 1, (rule,))
        batches = [
            _batch("OK", 30.0, 200.0, 1000.0),
            _batch("VOC-ONLY", 30.0, 340.0, 1000.0),
            _batch("UN-ONLY", 30.0, 200.0, 1000.0, un_class="UN1263-PGI"),
            _batch("MULTI", 20.0, 340.0, 1000.0, un_class="UN1263-PGI"),
        ]
        ev = self.guard.evaluate_batches("REQ", "PORT-C", "2026-12-10T00:00:00Z", batches, edition_override=edition, persist=False)
        self.assertEqual(ev.allowed_batch_ids, ("OK",))
        by_id = {r.batch_id: r for r in ev.intercepted_records}
        self.assertEqual(by_id["VOC-ONLY"].triggered_conditions, ("VOC",))
        self.assertEqual(by_id["UN-ONLY"].triggered_conditions, ("UN_CLASS",))
        self.assertEqual(by_id["MULTI"].triggered_conditions, ("FLASHPOINT", "VOC", "UN_CLASS"))


class TestBuyerMetricDegradation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.wal = HazmatWalPool(Path(self.tmpdir.name) / "guard.db")
        self.repo = FlashpointBanRepoService(self.wal)
        self.guard = HazmatPortGuardService(self.wal, self.repo, load_policy_config())
        # Edition that blocks nothing; only buyer metrics decide.
        self.empty_edition = PortEmbargoEdition(
            "ED-NONE", "PORT-N", "2026-12-01T00:00:00Z", "2026-12-31T00:00:00Z", "ACTIVE", 1, ()
        )
        self.buyer_metrics = {
            "buyer_id": "BUYER-1",
            "limits": {"min_flashpoint_c": 24.0},
            "tolerance_ratio": 0.05,
            "scarce_stock_min_liters": 500.0,
        }

    def tearDown(self) -> None:
        self.wal.close()
        self.tmpdir.cleanup()

    def test_micro_exceeding_scarce_batch_is_degraded_and_retained(self) -> None:
        batches = [_batch("SCARCE-MICRO", 23.6, 200.0, 2000.0)]
        ev = self.guard.evaluate_batches(
            "REQ", "PORT-N", "2026-12-10T00:00:00Z", batches,
            edition_override=self.empty_edition, persist=False, buyer_metrics=self.buyer_metrics,
        )
        self.assertEqual(ev.allowed_batch_ids, ("SCARCE-MICRO",))
        self.assertEqual(ev.intercepted_records, ())
        self.assertEqual(len(ev.degraded_records), 1)
        voucher = ev.degraded_records[0]
        self.assertEqual(voucher.source, "BUYER_METRIC")
        self.assertEqual(voucher.metric, "min_flashpoint_c")
        self.assertTrue(voucher.retained)

    def test_micro_exceeding_low_stock_batch_is_hard_blocked(self) -> None:
        batches = [_batch("LOW-STOCK", 23.6, 200.0, 100.0)]
        ev = self.guard.evaluate_batches(
            "REQ", "PORT-N", "2026-12-10T00:00:00Z", batches,
            edition_override=self.empty_edition, persist=False, buyer_metrics=self.buyer_metrics,
        )
        self.assertEqual(ev.allowed_batch_ids, ())
        self.assertEqual(ev.degraded_records, ())
        self.assertEqual(ev.intercepted_records[0].source, "BUYER_METRIC")

    def test_large_exceedance_is_hard_blocked_even_with_scarce_stock(self) -> None:
        batches = [_batch("WAY-OFF", 18.0, 200.0, 5000.0)]
        ev = self.guard.evaluate_batches(
            "REQ", "PORT-N", "2026-12-10T00:00:00Z", batches,
            edition_override=self.empty_edition, persist=False, buyer_metrics=self.buyer_metrics,
        )
        self.assertEqual(ev.degraded_records, ())
        self.assertEqual(ev.intercepted_records[0].reason_code, "BUYER_FLASHPOINT_BELOW_METRIC")

    def test_port_embargo_precedes_buyer_metric_breach(self) -> None:
        rule = EmbargoRuleEntry("RULE-FP", 10, "MIN_FLASHPOINT", 25.0, 1e9, (), "FLASHPOINT_BELOW_PORT_MIN")
        edition = PortEmbargoEdition("ED-FP", "PORT-N", "2026-12-01T00:00:00Z", "2026-12-31T00:00:00Z", "ACTIVE", 1, (rule,))
        ev = self.guard.evaluate_batches(
            "REQ", "PORT-N", "2026-12-10T00:00:00Z", [_batch("BOTH", 23.6, 200.0, 2000.0)],
            edition_override=edition, persist=False, buyer_metrics=self.buyer_metrics,
        )
        self.assertEqual(len(ev.intercepted_records), 1)
        self.assertEqual(ev.intercepted_records[0].source, "PORT_EMBARGO")
        self.assertEqual(ev.degraded_records, ())


class TestHotBerthFallback(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.wal = HazmatWalPool(Path(self.tmpdir.name) / "guard.db")
        self.repo = FlashpointBanRepoService(self.wal)
        self.guard = HazmatPortGuardService(self.wal, self.repo, load_policy_config())

    def tearDown(self) -> None:
        self.wal.close()
        self.tmpdir.cleanup()

    def test_hot_berth_fallback_judges_both_flashpoint_and_voc(self) -> None:
        """No active edition: HOT_BERTH must use configured flashpoint *and* VOC limits."""
        batches = [
            _batch("FP-LOW", 26.0, 200.0, 1000.0),
            _batch("VOC-HIGH", 30.0, 400.0, 1000.0),
            _batch("FINE", 30.0, 200.0, 1000.0),
        ]
        ev = self.guard.evaluate_batches(
            "REQ", "NEW-PORT", "2026-12-10T00:00:00Z", batches, persist=False, berth_class="HOT_BERTH"
        )
        self.assertEqual(ev.edition_id, "DEFAULT-FALLBACK")
        self.assertEqual(ev.berth_class, "HOT_BERTH")
        self.assertEqual(ev.allowed_batch_ids, ("FINE",))
        reasons = {r.batch_id: r.reason_code for r in ev.intercepted_records}
        self.assertEqual(reasons["FP-LOW"], "FLASHPOINT_BELOW_PORT_MIN")
        self.assertEqual(reasons["VOC-HIGH"], "BERTH_VOC_EXCEEDED")

    def test_sea_hold_fallback_keeps_flashpoint_only_contract(self) -> None:
        ev = self.guard.evaluate_batches(
            "REQ", "NEW-PORT", "2026-12-10T00:00:00Z", [_batch("VOC-HIGH", 30.0, 400.0, 1000.0)], persist=False
        )
        self.assertEqual(ev.allowed_batch_ids, ("VOC-HIGH",))


class TestBuyerMetricCacheInvalidation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.svc = CoatingAuditBookService(db_path=str(Path(self.tmpdir.name) / "svc.db"))
        self.catalog = [_batch("A", 30.0, 200.0, 1000.0), _batch("B", 23.6, 200.0, 2000.0)]

    def tearDown(self) -> None:
        self.svc.close()
        self.tmpdir.cleanup()

    def _lanes(self):
        lex = LexLaneOutput(
            "Q", ("epoxy",),
            (LexCandidateHit("A", 1, 10.0, ("epoxy",), {}), LexCandidateHit("B", 2, 10.0, ("epoxy",), {})),
            "OK", 2,
        )
        dense = DenseLaneOutput(
            "Q", 24,
            (DenseCandidateHit("B", 1, 0.85, 0.85, 0.2), DenseCandidateHit("A", 2, 0.85, 0.85, 0.2)),
            (), "OK",
        )
        return lex, dense

    def test_changing_buyer_metrics_invalidates_cached_ordering(self) -> None:
        deb = SpecPosDebiasService().estimate_debias([])
        lex, dense = self._lanes()
        base = {"buyer_id": "B1", "limits": {"min_flashpoint_c": 22.0}}
        r1 = self.svc.run_recall_pipeline(
            [r.to_dict() for r in self.catalog], [], {"query_id": "Q", "target_port": "P", "text": "epoxy",
             "query_time_utc": "2026-12-10T08:00:00Z", "buyer_metrics": base}
        )
        r2 = self.svc.run_recall_pipeline(
            [r.to_dict() for r in self.catalog], [], {"query_id": "Q", "target_port": "P", "text": "epoxy",
             "query_time_utc": "2026-12-10T08:00:00Z", "buyer_metrics": {"buyer_id": "B1", "limits": {"min_flashpoint_c": 23.0}}}
        )
        self.assertNotEqual(r1.cache_key, r2.cache_key)
        self.assertFalse(r2.cache_hit)


class TestAuditReconciliation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.svc = CoatingAuditBookService(db_path=str(Path(self.tmpdir.name) / "audit.db"))

    def tearDown(self) -> None:
        self.svc.close()
        self.tmpdir.cleanup()

    def test_counts_reconcile_by_source_and_degradation(self) -> None:
        catalog = [
            _batch("BLOCK", 14.0, 200.0, 1000.0),        # port embargo (below 23)
            _batch("MICRO", 23.6, 200.0, 2000.0),        # buyer micro, scarce -> degraded
            _batch("OK", 30.0, 200.0, 1000.0),
        ]
        payload = {
            "query_id": "Q",
            "target_port": "NEW-PORT",
            "query_time_utc": "2026-12-10T08:00:00Z",
            "text": "epoxy carbon steel",
            "buyer_metrics": {"buyer_id": "B1", "limits": {"min_flashpoint_c": 24.0}, "scarce_stock_min_liters": 500.0},
        }
        res = self.svc.run_recall_pipeline([r.to_dict() for r in catalog],
                                           [{"batch_id": "OK", "display_rank": 1, "clicked": 1, "ordered": 0}],
                                           payload)
        self.assertTrue(res.conserved)
        self.assertTrue(res.reconciled)
        self.assertEqual(res.port_embargo_count, 1)
        self.assertEqual(res.degraded_count, 1)
        self.assertEqual(res.buyer_metric_intercept_count, 0)
        entry = self.svc.list_audit_entries()[0]
        self.assertTrue(entry["reconciled"])
        self.assertEqual(entry["degraded_count"], 1)
        self.assertEqual(entry["port_embargo_count"], 1)
        replay = self.svc.replay_audit(res.audit_id)
        self.assertTrue(replay["reconciled"])
        self.assertEqual(replay["degraded_count"], 1)


if __name__ == "__main__":
    unittest.main()
