"""Service facade for hazmat flashpoint port-embargo repository."""

from __future__ import annotations

from typing import Any

from ..core.hazmat_wal import HazmatWalPool
from .contracts import EmbargoRuleEntry, PortEmbargoEdition, WindowOverlapDiagnostic
from .embargo_ledger import EmbargoWalLedger, check_half_open_overlap


class FlashpointBanRepoService:
    """Manages port embargo editions, half-open window validation, and CAS promotions."""

    def __init__(self, wal_pool: HazmatWalPool) -> None:
        self.ledger = EmbargoWalLedger(wal_pool)

    def register_from_dict(
        self,
        payload: dict[str, Any],
        expected_lock_version: int | None = None,
    ) -> PortEmbargoEdition:
        rules = tuple(EmbargoRuleEntry.from_dict(r) for r in payload.get("rules", []))
        edition = PortEmbargoEdition(
            edition_id=str(payload["edition_id"]),
            port_code=str(payload["port_code"]),
            effective_start=str(payload["effective_start"]),
            effective_end=str(payload["effective_end"]),
            status=str(payload.get("status", "DRAFT")),
            lock_version=int(payload.get("lock_version", 1)),
            rules=rules,
        )
        return self.ledger.register_edition(edition, expected_lock_version=expected_lock_version)

    def promote_edition(
        self,
        edition_id: str,
        target_status: str,
        expected_lock_version: int,
    ) -> PortEmbargoEdition:
        return self.ledger.promote_edition(edition_id, target_status, expected_lock_version)

    def resolve_active_for_port(self, port_code: str, query_time_utc: str) -> PortEmbargoEdition | None:
        return self.ledger.resolve_active_edition(port_code, query_time_utc)

    def list_editions(self, port_code: str | None = None) -> list[PortEmbargoEdition]:
        return self.ledger.list_editions(port_code=port_code)

    def get_edition(self, edition_id: str) -> PortEmbargoEdition | None:
        return self.ledger.get_edition(edition_id)

    def diagnose_window_overlap(
        self,
        port_code: str,
        candidate_edition_id: str,
        effective_start: str,
        effective_end: str,
    ) -> list[WindowOverlapDiagnostic]:
        diagnostics: list[WindowOverlapDiagnostic] = []
        for ed in self.ledger.list_editions(port_code=port_code):
            if ed.edition_id == candidate_edition_id or ed.status not in {"ACTIVE", "STAGED"}:
                continue
            ov, ov_s, ov_e = check_half_open_overlap(
                effective_start,
                effective_end,
                ed.effective_start,
                ed.effective_end,
            )
            diagnostics.append(
                WindowOverlapDiagnostic(
                    port_code=port_code,
                    candidate_edition_id=candidate_edition_id,
                    existing_edition_id=ed.edition_id,
                    overlap_start_utc=ov_s,
                    overlap_end_utc=ov_e,
                    overlaps=ov,
                )
            )
        return diagnostics
