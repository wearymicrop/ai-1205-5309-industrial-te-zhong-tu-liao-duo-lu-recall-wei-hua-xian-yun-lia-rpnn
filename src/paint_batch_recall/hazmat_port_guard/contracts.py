"""Contracts for deterministic hazmat port-embargo rule arbitration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple


class RuleConflictTrace(NamedTuple):
    """Records multiple embargo rules triggered on the same batch and the winning rule."""

    batch_id: str
    winning_rule_id: str
    winning_priority: int
    all_triggered_rules: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "winning_rule_id": self.winning_rule_id,
            "winning_priority": self.winning_priority,
            "all_triggered_rules": list(self.all_triggered_rules),
        }


class HazmatInterceptRecord(NamedTuple):
    """Persistent intercept ticket for a paint batch blocked at target port."""

    intercept_id: str
    batch_id: str
    port_code: str
    edition_id: str
    triggered_rule_id: str
    rule_priority: int
    reason_code: str
    flashpoint_c: float
    voc_g_per_l: float
    un_class: str

    def to_dict(self) -> dict[str, Any]:
        return self._asdict()


@dataclass(frozen=True, slots=True)
class PortGuardEvaluation:
    """Result of evaluating candidate paint batches against port hazmat rules."""

    request_id: str
    port_code: str
    edition_id: str
    edition_digest: str
    allowed_batch_ids: tuple[str, ...]
    intercepted_records: tuple[HazmatInterceptRecord, ...]
    conflict_traces: tuple[RuleConflictTrace, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "port_code": self.port_code,
            "edition_id": self.edition_id,
            "edition_digest": self.edition_digest,
            "allowed_batch_ids": list(self.allowed_batch_ids),
            "intercepted_records": [r.to_dict() for r in self.intercepted_records],
            "conflict_traces": [c.to_dict() for c in self.conflict_traces],
        }
