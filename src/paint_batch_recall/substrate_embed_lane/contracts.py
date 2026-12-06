"""Typed contracts for Welford-standardized physicochemical embedding recall."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple


class WelfordStats(NamedTuple):
    """Per-dimension online mean and population variance without catastrophic cancellation."""

    means: tuple[float, ...]
    variances: tuple[float, ...]
    sample_count: int
    constant_dims: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class DenseQueryRequest:
    """Query specification combining target substrate text and physicochemical tolerances."""

    query_id: str
    target_substrate: str
    query_text: str
    required_flashpoint_min_c: float = 23.0
    required_voc_max_g_per_l: float = 400.0
    preferred_dft_microns: float = 200.0
    preferred_max_temp_c: float = 120.0
    top_k: int = 20
    score_multiplier: float = 1.0


class DenseCandidateHit(NamedTuple):
    """Dense dot-product/cosine recall candidate with physicochemical alignment diagnostics."""

    batch_id: str
    rank: int
    dense_score: float
    cosine_similarity: float
    phys_margin_score: float

    def to_dict(self) -> dict[str, Any]:
        return self._asdict()


@dataclass(frozen=True, slots=True)
class DenseLaneOutput:
    """Output of the dense substrate embedding lane."""

    query_id: str
    embedding_dim: int
    hits: tuple[DenseCandidateHit, ...]
    constant_feature_dims: tuple[int, ...]
    status_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "embedding_dim": self.embedding_dim,
            "hits": [h.to_dict() for h in self.hits],
            "constant_feature_dims": list(self.constant_feature_dims),
            "status_code": self.status_code,
        }
