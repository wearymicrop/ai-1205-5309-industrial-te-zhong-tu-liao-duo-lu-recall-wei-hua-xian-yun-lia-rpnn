"""Typed contracts for position propensity estimation and IPS debiasing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple


class ExposureLogItem(NamedTuple):
    """Historical shipyard spec display exposure event."""

    batch_id: str
    display_rank: int
    clicked: int
    ordered: int

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExposureLogItem:
        return cls(
            batch_id=str(raw["batch_id"]),
            display_rank=max(1, int(raw.get("display_rank", 1))),
            clicked=1 if int(raw.get("clicked", 0)) > 0 else 0,
            ordered=1 if int(raw.get("ordered", 0)) > 0 else 0,
        )


class PropensityEstimate(NamedTuple):
    """Calibrated propensity and clipped IPS weight for a batch or rank position."""

    batch_id: str
    avg_rank: float
    propensity: float
    ips_weight: float
    positive_clicks: int
    total_impressions: int


@dataclass(frozen=True, slots=True)
class DebiasReport:
    """Summary of IPS debiasing and numerical stability diagnostics."""

    estimates_by_batch: dict[str, PropensityEstimate]
    rank_propensities: dict[int, float]
    softmax_probs: tuple[float, ...]
    logsumexp_value: float
    status_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimates_by_batch": {k: v._asdict() for k, v in self.estimates_by_batch.items()},
            "rank_propensities": {str(k): v for k, v in self.rank_propensities.items()},
            "softmax_probs": list(self.softmax_probs),
            "logsumexp_value": self.logsumexp_value,
            "status_code": self.status_code,
        }
