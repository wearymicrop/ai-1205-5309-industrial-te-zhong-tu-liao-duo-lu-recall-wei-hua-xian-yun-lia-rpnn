"""Numerically stable LogSumExp/Softmax and clipped IPS propensity calibration."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Sequence

from .contracts import DebiasReport, ExposureLogItem, PropensityEstimate


def stable_logsumexp(logits: Sequence[float]) -> float:
    """Compute max-shifted log(sum(exp(z))) safe for extreme logits in [-500, 500]."""
    if not logits:
        return 0.0
    clean = [float(x) for x in logits if math.isfinite(float(x))]
    if not clean:
        return 0.0
    m = max(clean)
    acc = math.fsum(math.exp(x - m) for x in clean)
    return m + math.log(max(acc, 1e-300))


def stable_softmax(logits: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    """Compute max-shifted softmax probabilities with temperature scaling."""
    if not logits:
        return ()
    temp = max(float(temperature), 1e-6)
    scaled = [float(x) / temp for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    denom = math.fsum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(scaled)
        return tuple(uniform for _ in scaled)
    return tuple(v / denom for v in exps)


class PositionIpsCalibrator:
    """Estimates display-rank propensity and computes clipped IPS weights."""

    def __init__(self, propensity_floor: float = 0.05, max_ips_weight: float = 8.0, temperature: float = 1.1) -> None:
        self.propensity_floor = max(1e-4, min(0.5, float(propensity_floor)))
        self.max_ips_weight = max(1.0, float(max_ips_weight))
        self.temperature = max(0.05, float(temperature))

    def fit_and_debias(
        self,
        logs: Sequence[ExposureLogItem],
        affinity_logits: Sequence[float] | None = None,
    ) -> DebiasReport:
        if not logs:
            probs = stable_softmax(affinity_logits or (), temperature=self.temperature)
            lse = stable_logsumexp(affinity_logits or ())
            return DebiasReport(
                estimates_by_batch={},
                rank_propensities={},
                softmax_probs=probs,
                logsumexp_value=lse,
                status_code="EMPTY_EXPOSURE_LOGS",
            )

        rank_stats: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        batch_stats: dict[str, dict[str, float]] = defaultdict(
            lambda: {"rank_sum": 0.0, "clicks": 0.0, "orders": 0.0, "impr": 0.0}
        )
        total_positives = 0
        for item in logs:
            rank_stats[item.display_rank][0] += item.clicked
            rank_stats[item.display_rank][1] += 1
            total_positives += item.clicked + item.ordered
            entry = batch_stats[item.batch_id]
            entry["rank_sum"] += float(item.display_rank)
            entry["clicks"] += float(item.clicked)
            entry["orders"] += float(item.ordered)
            entry["impr"] += 1.0

        rank_1_clicks, rank_1_impr = rank_stats.get(1, [0, 0])
        base_ctr = (rank_1_clicks / rank_1_impr) if rank_1_impr > 0 and rank_1_clicks > 0 else 0.0

        rank_propensities: dict[int, float] = {}
        for rank in sorted(rank_stats):
            clicks, impr = rank_stats[rank]
            if total_positives == 0 or impr == 0:
                # Safe fallback decay when all historical logs are negative
                prop = 1.0 / (1.0 + 0.35 * (rank - 1))
            elif base_ctr > 0.0:
                raw_ctr = clicks / impr
                empirical = raw_ctr / base_ctr if raw_ctr > 0.0 else (1.0 / (1.0 + 0.45 * (rank - 1)))
                prior = 1.0 / (1.0 + 0.35 * (rank - 1))
                prop = 0.65 * empirical + 0.35 * prior
            else:
                prop = 1.0 / (1.0 + 0.35 * (rank - 1))
            rank_propensities[rank] = max(self.propensity_floor, min(1.0, round(prop, 6)))

        estimates: dict[str, PropensityEstimate] = {}
        for batch_id, st in sorted(batch_stats.items()):
            impr = max(1.0, st["impr"])
            avg_rank = st["rank_sum"] / impr
            nearest_rank = max(1, round(avg_rank))
            prop = rank_propensities.get(nearest_rank, max(self.propensity_floor, 1.0 / (1.0 + 0.35 * (avg_rank - 1.0))))
            pos_signal = st["clicks"] + 0.5 * st["orders"]
            raw_ips = (1.0 / prop) * (1.0 + 0.15 * min(pos_signal, 4.0))
            clipped_ips = min(self.max_ips_weight, max(1.0, raw_ips))
            estimates[batch_id] = PropensityEstimate(
                batch_id=batch_id,
                avg_rank=round(avg_rank, 4),
                propensity=round(prop, 6),
                ips_weight=round(clipped_ips, 6),
                positive_clicks=int(st["clicks"]),
                total_impressions=int(st["impr"]),
            )

        logits_seq = list(affinity_logits) if affinity_logits is not None else [
            est.ips_weight for est in estimates.values()
        ]
        probs = stable_softmax(logits_seq, temperature=self.temperature)
        lse = stable_logsumexp(logits_seq)
        status = "EMPTY_POSITIVE_SIGNALS" if total_positives == 0 else "OK"
        return DebiasReport(
            estimates_by_batch=estimates,
            rank_propensities=rank_propensities,
            softmax_probs=probs,
            logsumexp_value=round(lse, 8),
            status_code=status,
        )
