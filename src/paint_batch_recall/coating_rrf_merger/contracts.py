"""Contracts for calibrated RRF + IPS multi-lane coating recall fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

from ..hazmat_port_guard.contracts import HazmatInterceptRecord


@dataclass(frozen=True, slots=True)
class FusionRequest:
    """Parameters governing multi-lane score calibration, hazmat gating, and cache key."""

    request_id: str
    query_id: str
    port_code: str
    query_time_utc: str
    top_k: int = 10
    rrf_k: int | None = None


class FusedBatchCandidate(NamedTuple):
    """Calibrated and hazmat-cleared coating candidate in the final recall list."""

    batch_id: str
    final_rank: int
    fused_score: float
    lex_quantile: float
    dense_quantile: float
    rrf_component: float
    ips_weight: float
    raw_lex_score: float
    raw_dense_score: float

    def to_dict(self) -> dict[str, Any]:
        return self._asdict()


@dataclass(frozen=True, slots=True)
class FusionExecutionResult:
    """Combined calibrated recall candidates, hazmat intercepts, and cache fingerprint."""

    request_id: str
    query_id: str
    port_code: str
    edition_id: str
    edition_digest: str
    cache_key: str
    cache_hit: bool
    candidates: tuple[FusedBatchCandidate, ...]
    intercepted: tuple[HazmatInterceptRecord, ...]
    total_candidates: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "query_id": self.query_id,
            "port_code": self.port_code,
            "edition_id": self.edition_id,
            "edition_digest": self.edition_digest,
            "cache_key": self.cache_key,
            "cache_hit": self.cache_hit,
            "candidates": [c.to_dict() for c in self.candidates],
            "intercepted": [i.to_dict() for i in self.intercepted],
            "total_candidates": self.total_candidates,
        }
