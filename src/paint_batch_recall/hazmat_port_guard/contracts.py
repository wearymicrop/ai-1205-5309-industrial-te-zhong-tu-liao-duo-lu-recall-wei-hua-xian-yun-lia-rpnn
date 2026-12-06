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
    """Persistent intercept ticket for a paint batch blocked at target port.

    ``source`` distinguishes a hard port-embargo intercept (``PORT_EMBARGO``)
    from a soft buyer-metric degradation ticket (``BUYER_METRIC``) so the two
    verdict streams can be reconciled separately in the audit book.
    """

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
    source: str = "PORT_EMBARGO"
    triggered_conditions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = dict(self._asdict())
        payload["triggered_conditions"] = list(self.triggered_conditions)
        return payload


class BuyerDegradedRetention(NamedTuple):
    """Voucher proving a micro-exceeding scarce batch was degraded, not hard-blocked.

    ``source`` is always ``BUYER_METRIC`` so degradation retention stays
    distinguishable from port embargo intercepts in the delivery voucher.
    """

    voucher_id: str
    batch_id: str
    port_code: str
    buyer_id: str
    reason_code: str
    metric: str
    limit_value: float
    actual_value: float
    exceed_ratio: float
    stock_liters: float
    source: str = "BUYER_METRIC"
    retained: bool = True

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
    degraded_records: tuple[BuyerDegradedRetention, ...] = ()
    berth_class: str = "SEA_HOLD"
    buyer_metrics: dict[str, Any] | None = None
    config_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        intercepts_by_source = {"PORT_EMBARGO": 0, "BUYER_METRIC": 0}
        for rec in self.intercepted_records:
            intercepts_by_source[rec.source] = intercepts_by_source.get(rec.source, 0) + 1
        return {
            "request_id": self.request_id,
            "port_code": self.port_code,
            "edition_id": self.edition_id,
            "edition_digest": self.edition_digest,
            "berth_class": self.berth_class,
            "allowed_batch_ids": list(self.allowed_batch_ids),
            "intercepted_records": [r.to_dict() for r in self.intercepted_records],
            "degraded_records": [d.to_dict() for d in self.degraded_records],
            "conflict_traces": [c.to_dict() for c in self.conflict_traces],
            "buyer_metrics": dict(self.buyer_metrics) if self.buyer_metrics else None,
            "intercept_counts_by_source": intercepts_by_source,
        }
