"""Substrate physicochemical embedding and Welford-normalized dense recall lane."""

from __future__ import annotations

from .contracts import (
    DenseCandidateHit,
    DenseLaneOutput,
    DenseQueryRequest,
    WelfordStats,
)
from .service import SubstrateEmbedLaneService

__all__ = [
    "DenseCandidateHit",
    "DenseLaneOutput",
    "DenseQueryRequest",
    "SubstrateEmbedLaneService",
    "WelfordStats",
]
