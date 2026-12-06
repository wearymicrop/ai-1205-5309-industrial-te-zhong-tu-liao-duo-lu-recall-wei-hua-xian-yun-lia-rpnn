"""Half-open embargo window verification and SQLite WAL edition ledger."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Iterable

from ..core.hazmat_wal import HazmatWalPool, WalConflictError, canonical_digest
from .contracts import (
    EmbargoRuleEntry,
    EmbargoWindowOverlapError,
    PortEmbargoEdition,
    WindowOverlapDiagnostic,
)

VALID_STATUSES = {"DRAFT", "STAGED", "ACTIVE", "RETIRED"}


def parse_utc_timestamp(ts_text: str) -> datetime:
    """Parse ISO-8601 UTC timestamp string into timezone-aware UTC datetime."""
    cleaned = ts_text.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def check_half_open_overlap(
    start_a: str,
    end_a: str,
    start_b: str,
    end_b: str,
) -> tuple[bool, str, str]:
    """Check strict overlap of half-open intervals [start_a, end_a) and [start_b, end_b)."""
    a0 = parse_utc_timestamp(start_a)
    a1 = parse_utc_timestamp(end_a)
    b0 = parse_utc_timestamp(start_b)
    b1 = parse_utc_timestamp(end_b)
    if a1 <= a0:
        raise ValueError(f"Invalid half-open window: end <= start ({start_a}, {end_a})")
    if b1 <= b0:
        raise ValueError(f"Invalid half-open window: end <= start ({start_b}, {end_b})")
    ov_start = max(a0, b0)
    ov_end = min(a1, b1)
    if ov_start < ov_end:
        return True, ov_start.isoformat().replace("+00:00", "Z"), ov_end.isoformat().replace("+00:00", "Z")
    return False, "", ""


def compute_edition_digest(
    edition_id: str,
    port_code: str,
    effective_start: str,
    effective_end: str,
    rules: Iterable[EmbargoRuleEntry],
) -> str:
    ordered_rules = sorted((r.to_dict() for r in rules), key=lambda item: (item["priority"], item["rule_id"]))
    return canonical_digest(
        {
            "edition_id": edition_id,
            "port_code": port_code,
            "effective_start": effective_start,
            "effective_end": effective_end,
            "rules": ordered_rules,
        }
    )


class EmbargoWalLedger:
    """Persists port embargo editions in SQLite WAL with CAS optimistic locking."""

    def __init__(self, wal_pool: HazmatWalPool) -> None:
        self.wal = wal_pool

    def _row_to_edition(self, row: object) -> PortEmbargoEdition:
        raw_rules = json.loads(row["rules_json"])  # type: ignore[index]
        rules = tuple(EmbargoRuleEntry.from_dict(item) for item in raw_rules)
        return PortEmbargoEdition(
            edition_id=str(row["edition_id"]),  # type: ignore[index]
            port_code=str(row["port_code"]),  # type: ignore[index]
            effective_start=str(row["effective_start"]),  # type: ignore[index]
            effective_end=str(row["effective_end"]),  # type: ignore[index]
            status=str(row["status"]),  # type: ignore[index]
            lock_version=int(row["lock_version"]),  # type: ignore[index]
            rules=rules,
            edition_digest=str(row["edition_digest"]),  # type: ignore[index]
            updated_at=str(row["updated_at"]),  # type: ignore[index]
        )

    def list_editions(self, port_code: str | None = None) -> list[PortEmbargoEdition]:
        with self.wal.read_conn() as conn:
            if port_code:
                rows = conn.execute(
                    "SELECT * FROM embargo_editions WHERE port_code = ? ORDER BY effective_start, edition_id",
                    (port_code,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM embargo_editions ORDER BY port_code, effective_start, edition_id"
                ).fetchall()
        return [self._row_to_edition(r) for r in rows]

    def get_edition(self, edition_id: str) -> PortEmbargoEdition | None:
        with self.wal.read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM embargo_editions WHERE edition_id = ?",
                (edition_id,),
            ).fetchone()
        return self._row_to_edition(row) if row is not None else None

    def register_edition(
        self,
        edition: PortEmbargoEdition,
        expected_lock_version: int | None = None,
    ) -> PortEmbargoEdition:
        if edition.status not in VALID_STATUSES:
            raise ValueError(f"Unsupported edition status: {edition.status}")
        start_dt = parse_utc_timestamp(edition.effective_start)
        end_dt = parse_utc_timestamp(edition.effective_end)
        if end_dt <= start_dt:
            raise ValueError("Embargo half-open window requires effective_end > effective_start")

        digest = compute_edition_digest(
            edition.edition_id,
            edition.port_code,
            edition.effective_start,
            edition.effective_end,
            edition.rules,
        )
        now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        rules_json = json.dumps([r.to_dict() for r in edition.rules], ensure_ascii=False, sort_keys=True)

        with self.wal.write_tx() as conn:
            siblings = conn.execute(
                "SELECT * FROM embargo_editions WHERE port_code = ? AND edition_id != ? AND status IN ('ACTIVE', 'STAGED')",
                (edition.port_code, edition.edition_id),
            ).fetchall()
            if edition.status in {"ACTIVE", "STAGED"}:
                for sib in siblings:
                    overlaps, ov_s, ov_e = check_half_open_overlap(
                        edition.effective_start,
                        edition.effective_end,
                        str(sib["effective_start"]),
                        str(sib["effective_end"]),
                    )
                    if overlaps:
                        raise EmbargoWindowOverlapError(
                            port_code=edition.port_code,
                            candidate_id=edition.edition_id,
                            conflicting_id=str(sib["edition_id"]),
                            window_desc=f"[{ov_s}, {ov_e})",
                        )

            existing = conn.execute(
                "SELECT lock_version FROM embargo_editions WHERE edition_id = ?",
                (edition.edition_id,),
            ).fetchone()
            if existing is None:
                if expected_lock_version not in (None, 0):
                    raise WalConflictError(edition.edition_id, int(expected_lock_version), 0)
                new_ver = max(1, edition.lock_version)
                conn.execute(
                    """
                    INSERT INTO embargo_editions (
                        edition_id, port_code, effective_start, effective_end,
                        status, lock_version, rules_json, edition_digest, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        edition.edition_id,
                        edition.port_code,
                        edition.effective_start,
                        edition.effective_end,
                        edition.status,
                        new_ver,
                        rules_json,
                        digest,
                        now_iso,
                    ),
                )
            else:
                cur_ver = int(existing["lock_version"])
                req_ver = edition.lock_version if expected_lock_version is None else expected_lock_version
                if req_ver != cur_ver:
                    raise WalConflictError(edition.edition_id, req_ver, cur_ver)
                new_ver = cur_ver + 1
                res = conn.execute(
                    """
                    UPDATE embargo_editions
                       SET port_code = ?,
                           effective_start = ?,
                           effective_end = ?,
                           status = ?,
                           lock_version = ?,
                           rules_json = ?,
                           edition_digest = ?,
                           updated_at = ?
                     WHERE edition_id = ? AND lock_version = ?
                    """,
                    (
                        edition.port_code,
                        edition.effective_start,
                        edition.effective_end,
                        edition.status,
                        new_ver,
                        rules_json,
                        digest,
                        now_iso,
                        edition.edition_id,
                        cur_ver,
                    ),
                )
                if res.rowcount != 1:
                    raise WalConflictError(edition.edition_id, req_ver, cur_ver)

        stored = self.get_edition(edition.edition_id)
        assert stored is not None
        return stored

    def promote_edition(
        self,
        edition_id: str,
        target_status: str,
        expected_lock_version: int,
    ) -> PortEmbargoEdition:
        """Promote an embargo edition with CAS lock_version check."""
        if target_status not in VALID_STATUSES:
            raise ValueError(f"Unsupported edition status: {target_status}")
        now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        with self.wal.write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM embargo_editions WHERE edition_id = ?",
                (edition_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown embargo edition: {edition_id}")
            cur_ver = int(row["lock_version"])
            if expected_lock_version != cur_ver:
                raise WalConflictError(edition_id, expected_lock_version, cur_ver)

            if target_status == "ACTIVE":
                others = conn.execute(
                    "SELECT * FROM embargo_editions WHERE port_code = ? AND edition_id != ? AND status = 'ACTIVE'",
                    (row["port_code"], edition_id),
                ).fetchall()
                for other in others:
                    overlaps, ov_s, ov_e = check_half_open_overlap(
                        str(row["effective_start"]),
                        str(row["effective_end"]),
                        str(other["effective_start"]),
                        str(other["effective_end"]),
                    )
                    if overlaps:
                        conn.execute(
                            "UPDATE embargo_editions SET status = 'RETIRED', lock_version = lock_version + 1, updated_at = ? WHERE edition_id = ?",
                            (now_iso, str(other["edition_id"])),
                        )

            res = conn.execute(
                """
                UPDATE embargo_editions
                   SET status = ?,
                       lock_version = lock_version + 1,
                       updated_at = ?
                 WHERE edition_id = ? AND lock_version = ?
                """,
                (target_status, now_iso, edition_id, expected_lock_version),
            )
            if res.rowcount != 1:
                raise WalConflictError(edition_id, expected_lock_version, cur_ver)

        updated = self.get_edition(edition_id)
        assert updated is not None
        return updated

    def resolve_active_edition(self, port_code: str, at_time_utc: str) -> PortEmbargoEdition | None:
        """Select active embargo edition containing at_time_utc in [effective_start, effective_end)."""
        ts = parse_utc_timestamp(at_time_utc)
        candidates = [ed for ed in self.list_editions(port_code=port_code) if ed.status == "ACTIVE"]
        for ed in candidates:
            s = parse_utc_timestamp(ed.effective_start)
            e = parse_utc_timestamp(ed.effective_end)
            if s <= ts < e:
                return ed
        return None
