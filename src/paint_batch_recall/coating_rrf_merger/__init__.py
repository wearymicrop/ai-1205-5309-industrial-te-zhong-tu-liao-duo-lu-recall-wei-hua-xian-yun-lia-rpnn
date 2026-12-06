"""Quantile/RRF heterogeneous score fusion, IPS debiasing, and digest-keyed cache."""

from .contracts import (
    FusedBatchCandidate,
    FusionExecutionResult,
    FusionRequest,
)
from .service import CoatingRrfMergerService

__all__ = [
    "CoatingRrfMergerService",
    "FusedBatchCandidate",
    "FusionExecutionResult",
    "FusionRequest",
]
