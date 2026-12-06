"""Unit tests for flashpoint_ban_repo WAL storage, half-open windows, and CAS locking."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from paint_batch_recall.core import HazmatWalPool, WalConflictError
from paint_batch_recall.flashpoint_ban_repo import (
    EmbargoWindowOverlapError,
    FlashpointBanRepoService,
)


def _edition_payload(
    edition_id: str,
    start: str,
    end: str,
    status: str = "ACTIVE",
    lock_version: int = 1,
    min_fp: float = 25.0,
) -> dict[str, object]:
    return {
        "edition_id": edition_id,
        "port_code": "CN-NGB-DRY3",
        "effective_start": start,
        "effective_end": end,
        "status": status,
        "lock_version": lock_version,
        "rules": [
            {
                "rule_id": f"RULE-{edition_id}",
                "priority": 10,
                "rule_kind": "MIN_FLASHPOINT",
                "min_flashpoint_c": min_fp,
                "max_voc_g_per_l": 400.0,
                "blocked_un_classes": ["UN1263-PGI"],
                "reason_code": "FLASHPOINT_BELOW_PORT_MIN",
            }
        ],
    }


class TestFlashpointBanRepo(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.wal = HazmatWalPool(Path(self.tmpdir.name) / "bans.db")
        self.repo = FlashpointBanRepoService(self.wal)

    def tearDown(self) -> None:
        self.wal.close()
        self.tmpdir.cleanup()

    def test_adjacent_half_open_windows_allowed(self) -> None:
        """[T0, T1) and [T1, T2) share boundary T1 without overlapping."""
        ed1 = self.repo.register_from_dict(
            _edition_payload("ED-1", "2026-12-01T00:00:00Z", "2026-12-15T00:00:00Z", "ACTIVE")
        )
        ed2 = self.repo.register_from_dict(
            _edition_payload("ED-2", "2026-12-15T00:00:00Z", "2026-12-31T00:00:00Z", "ACTIVE")
        )
        self.assertEqual(ed1.edition_id, "ED-1")
        self.assertEqual(ed2.edition_id, "ED-2")
        at_boundary = self.repo.resolve_active_for_port("CN-NGB-DRY3", "2026-12-15T00:00:00Z")
        self.assertIsNotNone(at_boundary)
        assert at_boundary is not None
        self.assertEqual(at_boundary.edition_id, "ED-2")

    def test_overlapping_half_open_window_rejected(self) -> None:
        """overlapping [start, end) raises EmbargoWindowOverlapError."""
        self.repo.register_from_dict(
            _edition_payload("ED-A", "2026-12-01T00:00:00Z", "2026-12-15T00:00:00Z", "ACTIVE")
        )
        with self.assertRaises(EmbargoWindowOverlapError):
            self.repo.register_from_dict(
                _edition_payload("ED-B", "2026-12-10T00:00:00Z", "2026-12-20T00:00:00Z", "STAGED")
            )

    def test_cas_optimistic_lock_rejects_stale_promotion(self) -> None:
        """stale expected_lock_version raises WalConflictError and leaves DB untouched."""
        ed = self.repo.register_from_dict(
            _edition_payload("ED-CAS", "2026-12-01T00:00:00Z", "2026-12-10T00:00:00Z", "STAGED")
        )
        promoted = self.repo.promote_edition("ED-CAS", "ACTIVE", expected_lock_version=ed.lock_version)
        self.assertEqual(promoted.lock_version, 2)
        self.assertEqual(promoted.status, "ACTIVE")

        with self.assertRaises(WalConflictError):
            self.repo.promote_edition("ED-CAS", "RETIRED", expected_lock_version=1)
        current = self.repo.get_edition("ED-CAS")
        assert current is not None
        self.assertEqual(current.status, "ACTIVE")
        self.assertEqual(current.lock_version, 2)

    def test_stale_update_on_existing_edition_rejected(self) -> None:
        """re-registering with stale expected_lock_version fails CAS check."""
        self.repo.register_from_dict(
            _edition_payload("ED-UPD", "2026-12-01T00:00:00Z", "2026-12-10T00:00:00Z", "DRAFT")
        )
        with self.assertRaises(WalConflictError):
            self.repo.register_from_dict(
                _edition_payload("ED-UPD", "2026-12-01T00:00:00Z", "2026-12-10T00:00:00Z", "DRAFT", min_fp=30.0),
                expected_lock_version=99,
            )

    def test_invalid_inverted_window_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.repo.register_from_dict(
                _edition_payload("ED-INV", "2026-12-15T00:00:00Z", "2026-12-10T00:00:00Z", "DRAFT")
            )

    def test_diagnose_window_overlap_reports_exact_interval(self) -> None:
        self.repo.register_from_dict(
            _edition_payload("ED-BASE", "2026-12-05T00:00:00Z", "2026-12-20T00:00:00Z", "ACTIVE")
        )
        diags = self.repo.diagnose_window_overlap(
            "CN-NGB-DRY3", "ED-NEW", "2026-12-12T00:00:00Z", "2026-12-25T00:00:00Z"
        )
        self.assertEqual(len(diags), 1)
        self.assertTrue(diags[0].overlaps)
        self.assertEqual(diags[0].overlap_start_utc, "2026-12-12T00:00:00Z")
        self.assertEqual(diags[0].overlap_end_utc, "2026-12-20T00:00:00Z")


if __name__ == "__main__":
    unittest.main()
