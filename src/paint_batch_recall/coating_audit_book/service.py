"""End-to-end service orchestrator for marine coating recall and hazmat audit book."""

from __future__ import annotations

import uuid
from typing import Any, Sequence

from ..coating_rrf_merger.contracts import FusionRequest
from ..coating_rrf_merger.service import CoatingRrfMergerService
from ..core.hazmat_wal import HazmatWalPool, canonical_digest, load_policy_config
from ..flashpoint_ban_repo.service import FlashpointBanRepoService
from ..hazmat_port_guard.service import HazmatPortGuardService
from ..resin_lex_retriever.contracts import LexQueryRequest, PaintBatchRecord
from ..resin_lex_retriever.service import ResinLexRetrieverService
from ..spec_pos_debias.contracts import ExposureLogItem
from ..spec_pos_debias.service import SpecPosDebiasService
from ..substrate_embed_lane.contracts import DenseQueryRequest
from ..substrate_embed_lane.service import SubstrateEmbedLaneService
from .audit_verifier import CoatingAuditBookVerifier
from .contracts import RecallWorkflowResult


class CoatingAuditBookService:
    """Coordinates all 7 subpackages into a single auditable WAL-backed pipeline."""

    def __init__(
        self,
        db_path: str,
        policy: dict[str, Any] | None = None,
        pool_size: int = 4,
    ) -> None:
        self.policy = policy if policy is not None else load_policy_config()
        self.policy_digest = canonical_digest(self.policy)
        self.wal = HazmatWalPool(db_path=db_path, pool_size=pool_size)
        self.lex_service = ResinLexRetrieverService(self.policy)
        self.dense_service = SubstrateEmbedLaneService(self.policy)
        self.ban_repo = FlashpointBanRepoService(self.wal)
        self.port_guard = HazmatPortGuardService(self.wal, self.ban_repo, self.policy)
        self.debias_service = SpecPosDebiasService(self.policy)
        self.merger = CoatingRrfMergerService(self.wal, self.ban_repo, self.port_guard, self.policy)
        self.verifier = CoatingAuditBookVerifier(self.wal, self.policy_digest)

    def seed_embargo_editions(self, editions_payload: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        stored: list[dict[str, Any]] = []
        for ed in editions_payload:
            existing = self.ban_repo.get_edition(str(ed["edition_id"]))
            if existing is not None:
                stored.append(existing.to_dict())
            else:
                saved = self.ban_repo.register_from_dict(ed)
                stored.append(saved.to_dict())
        return stored

    def run_recall_pipeline(
        self,
        catalog_rows: Sequence[dict[str, Any]],
        exposure_rows: Sequence[dict[str, Any]],
        query_payload: dict[str, Any],
        lex_scale: float = 1.0,
        dense_scale: float = 1.0,
    ) -> RecallWorkflowResult:
        records = [PaintBatchRecord.from_dict(row) for row in catalog_rows]
        logs = [ExposureLogItem.from_dict(row) for row in exposure_rows]
        query_id = str(query_payload.get("query_id", "Q-COAT-1"))
        port_code = str(query_payload.get("target_port", "CN-NGB-DRY3"))
        query_time = str(query_payload.get("query_time_utc", "2026-12-10T08:00:00Z"))
        top_k = int(query_payload.get("top_k", 10))
        rrf_k = query_payload.get("rrf_k")
        berth_class = str(query_payload.get("berth_class", "SEA_HOLD"))
        buyer_metrics = query_payload.get("buyer_metrics")

        lex_out = self.lex_service.retrieve(
            records,
            LexQueryRequest(
                query_id=query_id,
                query_text=str(query_payload.get("text", "")),
                top_k=max(top_k, len(records)),
                score_multiplier=lex_scale,
            ),
        )
        dense_out = self.dense_service.retrieve(
            records,
            DenseQueryRequest(
                query_id=query_id,
                target_substrate=str(query_payload.get("target_substrate", "")),
                query_text=str(query_payload.get("text", "")),
                required_flashpoint_min_c=float(query_payload.get("required_flashpoint_min_c", 23.0)),
                required_voc_max_g_per_l=float(query_payload.get("required_voc_max_g_per_l", 400.0)),
                preferred_dft_microns=float(query_payload.get("preferred_dft_microns", 200.0)),
                top_k=max(top_k, len(records)),
                score_multiplier=dense_scale,
            ),
        )
        debias_report = self.debias_service.estimate_debias(logs)
        req_id = str(query_payload.get("request_id") or f"REQ-{uuid.uuid4().hex[:10].upper()}")
        fusion = self.merger.merge_and_filter(
            request=FusionRequest(
                request_id=req_id,
                query_id=query_id,
                port_code=port_code,
                query_time_utc=query_time,
                top_k=top_k,
                rrf_k=int(rrf_k) if rrf_k is not None else None,
                berth_class=berth_class,
                buyer_metrics=buyer_metrics if isinstance(buyer_metrics, dict) else None,
            ),
            catalog_records=records,
            lex_output=lex_out,
            dense_output=dense_out,
            debias_report=debias_report,
        )
        relevant_ids = [str(x) for x in query_payload.get("relevant_ids", [])]
        audit_row = self.verifier.record_execution(
            fusion=fusion,
            catalog_count=len(records),
            relevant_ids=relevant_ids,
            top_k=top_k,
        )
        return RecallWorkflowResult(
            audit_id=audit_row.audit_id,
            query_id=fusion.query_id,
            port_code=fusion.port_code,
            edition_id=fusion.edition_id,
            edition_digest=fusion.edition_digest,
            cache_key=fusion.cache_key,
            cache_hit=fusion.cache_hit,
            conserved=audit_row.conserved,
            metrics=audit_row.metrics,
            candidates=tuple(c.to_dict() for c in fusion.candidates),
            intercepted=tuple(i.to_dict() for i in fusion.intercepted),
            degraded=tuple(d.to_dict() for d in fusion.degraded),
            berth_class=fusion.berth_class,
            reconciled=audit_row.reconciled,
            port_embargo_count=audit_row.port_embargo_count,
            buyer_metric_intercept_count=audit_row.buyer_metric_intercept_count,
            degraded_count=audit_row.degraded_count,
        )

    def list_audit_entries(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.verifier.fetch_audit_entries(limit=limit)

    def replay_audit(self, audit_id: str) -> dict[str, Any]:
        return self.verifier.replay_check(audit_id)

    def close(self) -> None:
        self.wal.close()
