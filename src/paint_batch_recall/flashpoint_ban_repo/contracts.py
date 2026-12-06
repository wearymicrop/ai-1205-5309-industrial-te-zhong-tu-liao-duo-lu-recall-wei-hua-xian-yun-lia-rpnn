"""Contracts for hazmat flashpoint port-embargo editions and half-open UTC windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple


class EmbargoWindowOverlapError(ValueError):
    """Raised when an embargo edition's half-open window overlaps an existing active/staged window."""

    def __init__(self, port_code: str, candidate_id: str, conflicting_id: str, window_desc: str) -> None:
        self.port_code = port_code
        self.candidate_id = candidate_id
        self.conflicting_id = conflicting_id
        self.window_desc = window_desc
        super().__init__(
            f"EMB_WINDOW_OVERLAP: port={port_code} new={candidate_id} conflicts={conflicting_id} {window_desc}"
        )


class EmbargoRuleEntry(NamedTuple):
    """Single hazmat restriction rule within a port embargo edition."""

    rule_id: str
    priority: int
    rule_kind: str
    min_flashpoint_c: float
    max_voc_g_per_l: float
    blocked_un_classes: tuple[str, ...]
    reason_code: str

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> EmbargoRuleEntry:
        return cls(
            rule_id=str(raw["rule_id"]),
            priority=int(raw.get("priority", 100)),
            rule_kind=str(raw.get("rule_kind", "MIN_FLASHPOINT")),
            min_flashpoint_c=float(raw.get("min_flashpoint_c", 0.0)),
            max_voc_g_per_l=float(raw.get("max_voc_g_per_l", 9999.0)),
            blocked_un_classes=tuple(str(x) for x in raw.get("blocked_un_classes", ())),
            reason_code=str(raw.get("reason_code", "FLASHPOINT_BELOW_PORT_MIN")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "priority": self.priority,
            "rule_kind": self.rule_kind,
            "min_flashpoint_c": self.min_flashpoint_c,
            "max_voc_g_per_l": self.max_voc_g_per_l,
            "blocked_un_classes": list(self.blocked_un_classes),
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True, slots=True)
class PortEmbargoEdition:
    """Versioned port-level hazmat flashpoint and UN-class embargo snapshot."""

    edition_id: str
    port_code: str
    effective_start: str
    effective_end: str
    status: str
    lock_version: int
    rules: tuple[EmbargoRuleEntry, ...]
    edition_digest: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "edition_id": self.edition_id,
            "port_code": self.port_code,
            "effective_start": self.effective_start,
            "effective_end": self.effective_end,
            "status": self.status,
            "lock_version": self.lock_version,
            "rules": [r.to_dict() for r in self.rules],
            "edition_digest": self.edition_digest,
            "updated_at": self.updated_at,
        }


class WindowOverlapDiagnostic(NamedTuple):
    """Overlap diagnosis between two half-open [start, end) embargo intervals."""

    port_code: str
    candidate_edition_id: str
    existing_edition_id: str
    overlap_start_utc: str
    overlap_end_utc: str
    overlaps: bool
