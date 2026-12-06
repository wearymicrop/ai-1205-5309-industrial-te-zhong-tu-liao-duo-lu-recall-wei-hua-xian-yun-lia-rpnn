"""Scale-invariant quantile/RRF calibration, IPS uplift, and config-digest cache."""

from __future__ import annotations

from typing import Sequence

from ..core.hazmat_wal import canonical_digest
from ..hazmat_port_guard.contracts import PortGuardEvaluation
from ..resin_lex_retriever.contracts import LexLaneOutput
from ..spec_pos_debias.contracts import DebiasReport
from ..substrate_embed_lane.contracts import DenseLaneOutput
from .contracts import FusedBatchCandidate, FusionExecutionResult

CODE_VERSION = "coating-rrf-2026.12"


def compute_empirical_quantiles(scores_by_id: dict[str, float]) -> dict[str, float]:
    """Map heterogeneous raw scores strictly to [0, 1] empirical quantiles.

    Multiplying all scores in one lane by any positive constant yields identical ranks
    and identical quantile values, eliminating raw-scale domination.
    """
    if not scores_by_id:
        return {}
    n = len(scores_by_id)
    if n == 1:
        only_id = next(iter(scores_by_id))
        return {only_id: 1.0}
    ordered = sorted(scores_by_id.items(), key=lambda kv: (kv[1], kv[0]))
    quantiles: dict[str, float] = {}
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(ordered[j + 1][1] - ordered[i][1]) <= 1e-12:
            j += 1
        avg_pos = 0.5 * (i + j)
        q_val = avg_pos / (n - 1)
        for idx in range(i, j + 1):
            quantiles[ordered[idx][0]] = round(q_val, 8)
        i = j + 1
    return quantiles


class CoatingFusionCalibrator:
    """Fuses lexical and dense lanes with quantile calibration, RRF, IPS, and digest cache."""

    def __init__(
        self,
        rrf_k: int = 60,
        lex_weight: float = 0.45,
        dense_weight: float = 0.35,
        ips_weight: float = 0.20,
        quantile_blend: float = 0.50,
    ) -> None:
        self.rrf_k = max(1, int(rrf_k))
        self.lex_weight = float(lex_weight)
        self.dense_weight = float(dense_weight)
        self.ips_weight = float(ips_weight)
        self.quantile_blend = min(1.0, max(0.0, float(quantile_blend)))
        self._cache: dict[str, FusionExecutionResult] = {}

    def build_cache_key(
        self,
        query_id: str,
        port_code: str,
        edition_id: str,
        edition_digest: str,
        rrf_k: int,
        candidate_signature: Sequence[tuple[str, int, int]],
        buyer_metric_digest: str = "",
        berth_class: str = "SEA_HOLD",
    ) -> str:
        """Compute config-sensitive SHA-256 cache key.

        The buyer-metric digest is part of the key so that any change to the
        buyer's thresholds degrades the old ordering to a cache miss and forces
        a full re-fusion, rather than serving a stale ranked list.
        """
        payload = {
            "code_version": CODE_VERSION,
            "query_id": query_id,
            "port_code": port_code,
            "edition_id": edition_id,
            "edition_digest": edition_digest,
            "rrf_k": rrf_k,
            "weights": [self.lex_weight, self.dense_weight, self.ips_weight, self.quantile_blend],
            "berth_class": str(berth_class).upper(),
            "buyer_metric_digest": buyer_metric_digest,
            "candidate_signature": list(candidate_signature),
        }
        return canonical_digest(payload)

    def fuse(
        self,
        request_id: str,
        lex_output: LexLaneOutput,
        dense_output: DenseLaneOutput,
        debias_report: DebiasReport,
        guard_eval: PortGuardEvaluation,
        top_k: int = 10,
        rrf_k_override: int | None = None,
        buyer_metric_digest: str | None = None,
        berth_class: str = "SEA_HOLD",
    ) -> FusionExecutionResult:
        eff_k = max(1, int(rrf_k_override)) if rrf_k_override is not None else self.rrf_k
        lex_rank_map = {h.batch_id: h.rank for h in lex_output.hits}
        dense_rank_map = {h.batch_id: h.rank for h in dense_output.hits}
        lex_raw_map = {h.batch_id: h.bm25_score for h in lex_output.hits}
        dense_raw_map = {h.batch_id: h.dense_score for h in dense_output.hits}

        allowed_set = set(guard_eval.allowed_batch_ids)
        degraded_by_id = {d.batch_id: d for d in guard_eval.degraded_records}
        union_ids = sorted((set(lex_rank_map) | set(dense_rank_map)) & allowed_set)
        signature = tuple(
            (bid, lex_rank_map.get(bid, 9999), dense_rank_map.get(bid, 9999))
            for bid in union_ids
        )
        metric_digest = buyer_metric_digest or guard_eval.config_digest
        cache_key = self.build_cache_key(
            query_id=lex_output.query_id,
            port_code=guard_eval.port_code,
            edition_id=guard_eval.edition_id,
            edition_digest=guard_eval.edition_digest,
            rrf_k=eff_k,
            candidate_signature=signature,
            buyer_metric_digest=metric_digest,
            berth_class=berth_class,
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            return FusionExecutionResult(
                request_id=request_id,
                query_id=cached.query_id,
                port_code=cached.port_code,
                edition_id=cached.edition_id,
                edition_digest=cached.edition_digest,
                cache_key=cache_key,
                cache_hit=True,
                candidates=cached.candidates[: max(1, top_k)],
                intercepted=guard_eval.intercepted_records,
                total_candidates=cached.total_candidates,
                degraded=guard_eval.degraded_records,
                berth_class=guard_eval.berth_class,
                buyer_metric_digest=metric_digest,
                allowed_count=len(allowed_set),
                fused_candidate_count=len(cached.candidates),
            )

        lex_quantiles = compute_empirical_quantiles(lex_raw_map)
        dense_quantiles = compute_empirical_quantiles(dense_raw_map)
        max_rrf = 2.0 / (eff_k + 1.0)

        scored: list[FusedBatchCandidate] = []
        for bid in union_ids:
            lex_q = lex_quantiles.get(bid, 0.0)
            dense_q = dense_quantiles.get(bid, 0.0)
            rrf_lex = (1.0 / (eff_k + lex_rank_map[bid])) if bid in lex_rank_map else 0.0
            rrf_dense = (1.0 / (eff_k + dense_rank_map[bid])) if bid in dense_rank_map else 0.0
            rrf_norm = (rrf_lex + rrf_dense) / max(max_rrf, 1e-12)

            est = debias_report.estimates_by_batch.get(bid)
            ips_w = est.ips_weight if est is not None else 1.0
            ips_uplift = 1.0 + self.ips_weight * min(1.5, max(0.0, (ips_w - 1.0) / 3.0))

            quantile_term = self.lex_weight * lex_q + self.dense_weight * dense_q
            base_score = self.quantile_blend * quantile_term + (1.0 - self.quantile_blend) * rrf_norm
            fused = base_score * ips_uplift
            deg = degraded_by_id.get(bid)

            scored.append(
                FusedBatchCandidate(
                    batch_id=bid,
                    final_rank=0,
                    fused_score=round(fused, 8),
                    lex_quantile=round(lex_q, 6),
                    dense_quantile=round(dense_q, 6),
                    rrf_component=round(rrf_norm, 6),
                    ips_weight=round(ips_w, 6),
                    raw_lex_score=round(lex_raw_map.get(bid, 0.0), 6),
                    raw_dense_score=round(dense_raw_map.get(bid, 0.0), 6),
                    degraded=deg is not None,
                    degraded_reason=(deg.reason_code if deg is not None else ""),
                    degraded_voucher_id=(deg.voucher_id if deg is not None else ""),
                )
            )

        scored.sort(key=lambda item: (-item.fused_score, item.batch_id))
        ranked = tuple(
            FusedBatchCandidate(
                batch_id=c.batch_id,
                final_rank=idx + 1,
                fused_score=c.fused_score,
                lex_quantile=c.lex_quantile,
                dense_quantile=c.dense_quantile,
                rrf_component=c.rrf_component,
                ips_weight=c.ips_weight,
                raw_lex_score=c.raw_lex_score,
                raw_dense_score=c.raw_dense_score,
                degraded=c.degraded,
                degraded_reason=c.degraded_reason,
                degraded_voucher_id=c.degraded_voucher_id,
            )
            for idx, c in enumerate(scored)
        )
        total = len(allowed_set) + len(guard_eval.intercepted_records)
        result = FusionExecutionResult(
            request_id=request_id,
            query_id=lex_output.query_id,
            port_code=guard_eval.port_code,
            edition_id=guard_eval.edition_id,
            edition_digest=guard_eval.edition_digest,
            cache_key=cache_key,
            cache_hit=False,
            candidates=ranked,
            intercepted=guard_eval.intercepted_records,
            total_candidates=total,
            degraded=guard_eval.degraded_records,
            berth_class=guard_eval.berth_class,
            buyer_metric_digest=metric_digest,
            allowed_count=len(allowed_set),
            fused_candidate_count=len(ranked),
        )
        self._cache[cache_key] = result
        return FusionExecutionResult(
            request_id=request_id,
            query_id=result.query_id,
            port_code=result.port_code,
            edition_id=result.edition_id,
            edition_digest=result.edition_digest,
            cache_key=cache_key,
            cache_hit=False,
            candidates=ranked[: max(1, top_k)],
            intercepted=guard_eval.intercepted_records,
            total_candidates=total,
            degraded=guard_eval.degraded_records,
            berth_class=guard_eval.berth_class,
            buyer_metric_digest=metric_digest,
            allowed_count=len(allowed_set),
            fused_candidate_count=len(ranked),
        )
