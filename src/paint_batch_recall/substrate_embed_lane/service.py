"""Service facade for substrate physicochemical embedding recall."""

from __future__ import annotations

from typing import Any

from ..resin_lex_retriever.contracts import PaintBatchRecord
from .contracts import DenseLaneOutput, DenseQueryRequest, WelfordStats
from .dense_projector import SubstrateDenseProjector, compute_welford_stats, standardize_matrix_welford


class SubstrateEmbedLaneService:
    """Provides Welford-normalized dense vector recall over marine coating batches."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        dense_cfg = (policy or {}).get("dense", {})
        total_dim = int(dense_cfg.get("dim", 24))
        self.semantic_dim = max(8, total_dim - 4)
        self.variance_eps = float(dense_cfg.get("variance_eps", 1e-8))
        self.projector = SubstrateDenseProjector(
            semantic_dim=self.semantic_dim,
            variance_eps=self.variance_eps,
        )

    def normalize_feature_matrix(
        self,
        rows: list[list[float]],
        eps: float | None = None,
    ) -> tuple[list[list[float]], WelfordStats]:
        return standardize_matrix_welford(
            rows,
            eps=self.variance_eps if eps is None else eps,
        )

    def retrieve(self, records: list[PaintBatchRecord], request: DenseQueryRequest) -> DenseLaneOutput:
        hits, const_dims, status = self.projector.score_batches(records, request)
        return DenseLaneOutput(
            query_id=request.query_id,
            embedding_dim=self.semantic_dim + 4,
            hits=tuple(hits),
            constant_feature_dims=const_dims,
            status_code=status,
        )

    def retrieve_from_dicts(
        self,
        catalog_rows: list[dict[str, Any]],
        query_payload: dict[str, Any],
    ) -> dict[str, Any]:
        records = [PaintBatchRecord.from_dict(row) for row in catalog_rows]
        req = DenseQueryRequest(
            query_id=str(query_payload.get("query_id", "Q-DENSE")),
            target_substrate=str(query_payload.get("target_substrate", "")),
            query_text=str(query_payload.get("query_text", query_payload.get("text", ""))),
            required_flashpoint_min_c=float(query_payload.get("required_flashpoint_min_c", 23.0)),
            required_voc_max_g_per_l=float(query_payload.get("required_voc_max_g_per_l", 400.0)),
            preferred_dft_microns=float(query_payload.get("preferred_dft_microns", 200.0)),
            preferred_max_temp_c=float(query_payload.get("preferred_max_temp_c", 120.0)),
            top_k=int(query_payload.get("top_k", 20)),
            score_multiplier=float(query_payload.get("score_multiplier", 1.0)),
        )
        return self.retrieve(records, req).to_dict()
