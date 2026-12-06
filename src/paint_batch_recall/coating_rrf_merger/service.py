"""Service facade for calibrated RRF + IPS multi-lane coating fusion."""

from __future__ import annotations

from typing import Any, Sequence

from ..core.hazmat_wal import HazmatWalPool
from ..flashpoint_ban_repo.service import FlashpointBanRepoService
from ..hazmat_port_guard.service import HazmatPortGuardService
from ..resin_lex_retriever.contracts import LexLaneOutput, PaintBatchRecord
from ..spec_pos_debias.contracts import DebiasReport
from ..substrate_embed_lane.contracts import DenseLaneOutput
from .contracts import FusionExecutionResult, FusionRequest
from .fusion_calibrator import CoatingFusionCalibrator


class CoatingRrfMergerService:
    """Orchestrates hazmat port gating and scale-invariant RRF/quantile + IPS fusion."""

    def __init__(
        self,
        wal_pool: HazmatWalPool,
        ban_repo: FlashpointBanRepoService,
        port_guard: HazmatPortGuardService,
        policy: dict[str, Any] | None = None,
    ) -> None:
        self.wal = wal_pool
        self.ban_repo = ban_repo
        self.port_guard = port_guard
        f_cfg = (policy or {}).get("fusion", {})
        self.calibrator = CoatingFusionCalibrator(
            rrf_k=int(f_cfg.get("rrf_k", 60)),
            lex_weight=float(f_cfg.get("lex_weight", 0.45)),
            dense_weight=float(f_cfg.get("dense_weight", 0.35)),
            ips_weight=float(f_cfg.get("ips_weight", 0.20)),
            quantile_blend=float(f_cfg.get("quantile_blend", 0.50)),
        )

    def merge_and_filter(
        self,
        request: FusionRequest,
        catalog_records: Sequence[PaintBatchRecord],
        lex_output: LexLaneOutput,
        dense_output: DenseLaneOutput,
        debias_report: DebiasReport,
        persist_intercepts: bool = True,
        buyer_metrics: dict[str, Any] | None = None,
    ) -> FusionExecutionResult:
        effective_buyer_metrics = request.buyer_metrics if buyer_metrics is None else buyer_metrics
        guard_eval = self.port_guard.evaluate_batches(
            request_id=request.request_id,
            port_code=request.port_code,
            query_time_utc=request.query_time_utc,
            batches=catalog_records,
            persist=persist_intercepts,
            berth_class=request.berth_class,
            buyer_metrics=effective_buyer_metrics,
        )
        # Guard evaluation already digested the effective buyer thresholds,
        # berth class, and active edition; reuse it so policy-default changes
        # invalidate the cache even without a per-request override.
        metric_digest = guard_eval.config_digest
        return self.calibrator.fuse(
            request_id=request.request_id,
            lex_output=lex_output,
            dense_output=dense_output,
            debias_report=debias_report,
            guard_eval=guard_eval,
            top_k=request.top_k,
            rrf_k_override=request.rrf_k,
            buyer_metric_digest=metric_digest,
            berth_class=request.berth_class,
        )

    def invalidate_cache(self) -> int:
        cleared = len(self.calibrator._cache)
        self.calibrator._cache.clear()
        return cleared
