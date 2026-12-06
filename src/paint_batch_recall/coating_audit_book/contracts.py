"""Typed contracts for end-to-end recall evaluation and WAL audit persistence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple


class RecallEvaluationMetrics(NamedTuple):
    """Offline/online recall metrics with explicit empty-relevant-set semantics."""

    recall_at_k: float
    ndcg_at_k: float
    mrr: float
    relevant_count: int
    status_code: str

    def to_dict(self) -> dict[str, Any]:
        return self._asdict()


@dataclass(frozen=True, slots=True)
class AuditEntryRecord:
    """Persisted audit book row binding query output to embargo edition digest."""

    audit_id: str
    query_id: str
    port_code: str
    edition_id: str
    edition_digest: str
    policy_digest: str
    allowed_count: int
    blocked_count: int
    total_candidates: int
    conserved: bool
    metrics: RecallEvaluationMetrics
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "query_id": self.query_id,
            "port_code": self.port_code,
            "edition_id": self.edition_id,
            "edition_digest": self.edition_digest,
            "policy_digest": self.policy_digest,
            "allowed_count": self.allowed_count,
            "blocked_count": self.blocked_count,
            "total_candidates": self.total_candidates,
            "conserved": self.conserved,
            "metrics": self.metrics.to_dict(),
            "created_at": self.created_at,
        }


@dataclass(frozen=True, slots=True)
class RecallWorkflowResult:
    """Full pipeline payload combining calibrated recall, intercepts, metrics, and audit id."""

    audit_id: str
    query_id: str
    port_code: str
    edition_id: str
    edition_digest: str
    cache_key: str
    cache_hit: bool
    conserved: bool
    metrics: RecallEvaluationMetrics
    candidates: tuple[dict[str, Any], ...]
    intercepted: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "query_id": self.query_id,
            "port_code": self.port_code,
            "edition_id": self.edition_id,
            "edition_digest": self.edition_digest,
            "cache_key": self.cache_key,
            "cache_hit": self.cache_hit,
            "conserved": self.conserved,
            "metrics": self.metrics.to_dict(),
            "candidates": list(self.candidates),
            "intercepted": list(self.intercepted),
        }
