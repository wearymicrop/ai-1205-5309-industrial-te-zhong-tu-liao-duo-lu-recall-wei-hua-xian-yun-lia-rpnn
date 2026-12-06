"""Unit tests for hazmat_port_guard priority arbitration and intercept logging."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from paint_batch_recall.core import HazmatWalPool
from paint_batch_recall.flashpoint_ban_repo import (
    EmbargoRuleEntry,
    FlashpointBanRepoService,
    PortEmbargoEdition,
)
from paint_batch_recall.hazmat_port_guard import HazmatPortGuardService
from paint_batch_recall.resin_lex_retriever import PaintBatchRecord


def _batches() -> list[PaintBatchRecord]:
    return [
        PaintBatchRecord(
            batch_id="PB-SAFE",
            product_name="Safe Epoxy",
            resin_family="epoxy",
            substrate_tags="steel",
            spec_code="PSPC",
            curing_notes="amine",
            flashpoint_c=42.0,
            voc_g_per_l=200.0,
            dft_microns=250.0,
            max_temp_c=120.0,
            un_class="NON-HAZMAT",
            warehouse_bay="B1",
            stock_liters=1000.0,
        ),
        PaintBatchRecord(
            batch_id="PB-MULTI-VIOLATION",
            product_name="Hot Solvent Primer",
            resin_family="silicate",
            substrate_tags="steel",
            spec_code="SSPC",
            curing_notes="fast",
            flashpoint_c=12.0,
            voc_g_per_l=490.0,
            dft_microns=25.0,
            max_temp_c=300.0,
            un_class="UN1263-PGI",
            warehouse_bay="B2",
            stock_liters=800.0,
        ),
        PaintBatchRecord(
            batch_id="PB-VOC-ONLY",
            product_name="High VOC Finish",
            resin_family="acrylic",
            substrate_tags="topside",
            spec_code="ISO",
            curing_notes="fast",
            flashpoint_c=31.0,
            voc_g_per_l=410.0,
            dft_microns=60.0,
            max_temp_c=90.0,
            un_class="UN1263-PGIII",
            warehouse_bay="B3",
            stock_liters=700.0,
        ),
    ]


class TestHazmatPortGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.wal = HazmatWalPool(Path(self.tmpdir.name) / "guard.db")
        self.repo = FlashpointBanRepoService(self.wal)
        self.guard = HazmatPortGuardService(self.wal, self.repo)

    def tearDown(self) -> None:
        self.wal.close()
        self.tmpdir.cleanup()

    def test_shuffling_rule_order_preserves_winner_and_conflict_trace(self) -> None:
        """changing input rule list order must produce identical winning rule and verdict."""
        r_un = EmbargoRuleEntry("RULE-UN", 5, "UN_CLASS_BLOCK", 0.0, 999.0, ("UN1263-PGI",), "PORT_UN_CLASS_EMBARGO")
        r_fp = EmbargoRuleEntry("RULE-FP", 10, "MIN_FLASHPOINT", 25.0, 999.0, (), "FLASHPOINT_BELOW_PORT_MIN")
        r_voc = EmbargoRuleEntry("RULE-VOC", 20, "MAX_VOC", 0.0, 380.0, (), "BERTH_VOC_EXCEEDED")

        ed_forward = PortEmbargoEdition("ED-F", "CN-NGB-DRY3", "2026-12-01T00:00:00Z", "2026-12-31T00:00:00Z", "ACTIVE", 1, (r_un, r_fp, r_voc))
        ed_reversed = PortEmbargoEdition("ED-F", "CN-NGB-DRY3", "2026-12-01T00:00:00Z", "2026-12-31T00:00:00Z", "ACTIVE", 1, (r_voc, r_fp, r_un))

        batches = _batches()
        ev1 = self.guard.evaluate_batches("REQ-1", "CN-NGB-DRY3", "2026-12-10T00:00:00Z", batches, edition_override=ed_forward, persist=False)
        ev2 = self.guard.evaluate_batches("REQ-1", "CN-NGB-DRY3", "2026-12-10T00:00:00Z", batches, edition_override=ed_reversed, persist=False)

        self.assertEqual(ev1.allowed_batch_ids, ("PB-SAFE",))
        self.assertEqual(ev1.intercepted_records, ev2.intercepted_records)
        self.assertEqual(ev1.intercepted_records[0].triggered_rule_id, "RULE-UN")
        self.assertEqual(ev1.conflict_traces[0].all_triggered_rules, ("RULE-UN", "RULE-FP", "RULE-VOC"))

    def test_tie_priority_broken_deterministically_by_rule_id(self) -> None:
        """equal priority rules break ties lexicographically by rule_id."""
        r_b = EmbargoRuleEntry("RULE-B", 10, "MAX_VOC", 0.0, 350.0, (), "BERTH_VOC_EXCEEDED")
        r_a = EmbargoRuleEntry("RULE-A", 10, "MIN_FLASHPOINT", 25.0, 999.0, (), "FLASHPOINT_BELOW_PORT_MIN")
        ed1 = PortEmbargoEdition("ED-TIE", "PORT-X", "2026-12-01T00:00:00Z", "2026-12-31T00:00:00Z", "ACTIVE", 1, (r_b, r_a))
        ev = self.guard.evaluate_batches("REQ-TIE", "PORT-X", "2026-12-10T00:00:00Z", _batches(), edition_override=ed1, persist=False)
        multi_rec = next(r for r in ev.intercepted_records if r.batch_id == "PB-MULTI-VIOLATION")
        self.assertEqual(multi_rec.triggered_rule_id, "RULE-A")

    def test_persists_intercept_records_to_wal_table(self) -> None:
        self.repo.register_from_dict(
            {
                "edition_id": "ED-WAL",
                "port_code": "CN-NGB-DRY3",
                "effective_start": "2026-12-01T00:00:00Z",
                "effective_end": "2026-12-31T00:00:00Z",
                "status": "ACTIVE",
                "lock_version": 1,
                "rules": [
                    {
                        "rule_id": "RULE-FP-28",
                        "priority": 10,
                        "rule_kind": "MIN_FLASHPOINT",
                        "min_flashpoint_c": 28.0,
                        "reason_code": "FLASHPOINT_BELOW_PORT_MIN",
                    }
                ],
            }
        )
        ev = self.guard.evaluate_batches("REQ-WAL", "CN-NGB-DRY3", "2026-12-10T00:00:00Z", _batches(), persist=True)
        self.assertEqual(len(ev.intercepted_records), 1)
        stored = self.guard.list_recent_intercepts(port_code="CN-NGB-DRY3")
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0]["batch_id"], "PB-MULTI-VIOLATION")

    def test_fallback_default_sea_flashpoint_when_no_edition_active(self) -> None:
        ev = self.guard.evaluate_batches("REQ-DEF", "UNREGISTERED-PORT", "2026-12-10T00:00:00Z", _batches(), persist=False)
        self.assertEqual(ev.edition_id, "DEFAULT-FALLBACK")
        self.assertIn("PB-SAFE", ev.allowed_batch_ids)
        self.assertEqual(ev.intercepted_records[0].batch_id, "PB-MULTI-VIOLATION")

    def test_conservation_allowed_plus_blocked_equals_input(self) -> None:
        batches = _batches()
        ev = self.guard.evaluate_batches("REQ-CONS", "PORT-Z", "2026-12-10T00:00:00Z", batches, persist=False)
        self.assertEqual(len(ev.allowed_batch_ids) + len(ev.intercepted_records), len(batches))

    def test_voc_only_violation_emits_berth_voc_code(self) -> None:
        r_voc = EmbargoRuleEntry("RULE-VOC", 15, "MAX_VOC", 0.0, 380.0, (), "BERTH_VOC_EXCEEDED")
        ed = PortEmbargoEdition("ED-V", "PORT-V", "2026-12-01T00:00:00Z", "2026-12-31T00:00:00Z", "ACTIVE", 1, (r_voc,))
        ev = self.guard.evaluate_batches("REQ-V", "PORT-V", "2026-12-10T00:00:00Z", _batches(), edition_override=ed, persist=False)
        reasons = {r.batch_id: r.reason_code for r in ev.intercepted_records}
        self.assertEqual(reasons["PB-VOC-ONLY"], "BERTH_VOC_EXCEEDED")


if __name__ == "__main__":
    unittest.main()
