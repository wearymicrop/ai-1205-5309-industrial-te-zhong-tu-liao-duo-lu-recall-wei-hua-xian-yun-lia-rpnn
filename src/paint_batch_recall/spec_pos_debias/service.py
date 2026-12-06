"""Service facade for exposure position propensity calibration and IPS debiasing."""

from __future__ import annotations

from typing import Any, Sequence

from .contracts import DebiasReport, ExposureLogItem
from .ips_calibrator import PositionIpsCalibrator, stable_logsumexp, stable_softmax


class SpecPosDebiasService:
    """Computes clipped IPS position debiasing weights and numerically stable softmax scores."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        fusion_cfg = (policy or {}).get("fusion", {})
        self.calibrator = PositionIpsCalibrator(
            propensity_floor=float(fusion_cfg.get("ips_propensity_floor", 0.05)),
            max_ips_weight=float(fusion_cfg.get("max_ips_weight", 8.0)),
            temperature=float(fusion_cfg.get("logit_temperature", 1.10)),
        )

    def estimate_debias(
        self,
        logs: Sequence[ExposureLogItem],
        affinity_logits: Sequence[float] | None = None,
    ) -> DebiasReport:
        return self.calibrator.fit_and_debias(logs, affinity_logits=affinity_logits)

    def estimate_from_dicts(
        self,
        log_rows: Sequence[dict[str, Any]],
        affinity_logits: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        items = [ExposureLogItem.from_dict(r) for r in log_rows]
        return self.estimate_debias(items, affinity_logits=affinity_logits).to_dict()

    def calibrate_logits(self, logits: Sequence[float], temperature: float = 1.0) -> dict[str, Any]:
        return {
            "logsumexp": stable_logsumexp(logits),
            "probs": list(stable_softmax(logits, temperature=temperature)),
        }
