"""Contracts for calibrated RRF + IPS multi-lane coating recall fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

from ..hazmat_port_guard.contracts import BuyerDegradedRetention, HazmatInterceptRecord


@dataclass(frozen=True, slots=True)
class FusionRequest:
    """Parameters governing multi-lane score calibration, hazmat gating, and cache key."""

    request_id: str
    query_id: str
    port_code: str
    query_time_utc: str
    top_k: int = 10
    rrf_k: int | None = None
    berth_class: str = "SEA_HOLD"
    buyer_metrics: dict[str, Any] | None = None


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
    degraded: bool = False
    degraded_reason: str = ""
    degraded_voucher_id: str = ""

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
    degraded: tuple[BuyerDegradedRetention, ...] = ()
    berth_class: str = "SEA_HOLD"
    buyer_metric_digest: str = ""
    allowed_count: int = 0
    fused_candidate_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        counts_by_source = {"PORT_EMBARGO": 0, "BUYER_METRIC": 0}
        for rec in self.intercepted:
            counts_by_source[rec.source] = counts_by_source.get(rec.source, 0) + 1
        return {
            "request_id": self.request_id,
            "query_id": self.query_id,
            "port_code": self.port_code,
            "edition_id": self.edition_id,
            "edition_digest": self.edition_digest,
            "cache_key": self.cache_key,
            "cache_hit": self.cache_hit,
            "berth_class": self.berth_class,
            "candidates": [c.to_dict() for c in self.candidates],
            "intercepted": [i.to_dict() for i in self.intercepted],
            "degraded": [d.to_dict() for d in self.degraded],
            "total_candidates": self.total_candidates,
            "allowed_count": self.allowed_count,
            "fused_candidate_count": self.fused_candidate_count,
            "intercept_counts_by_source": counts_by_source,
            "buyer_metric_digest": self.buyer_metric_digest,
        }
