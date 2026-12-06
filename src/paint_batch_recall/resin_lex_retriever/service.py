"""Service facade for resin & specification lexical retrieval."""

from __future__ import annotations

from typing import Any

from .bm25_indexer import MultiFieldBM25Index
from .contracts import LexLaneOutput, LexQueryRequest, PaintBatchRecord


class ResinLexRetrieverService:
    """Builds and queries multi-field BM25 coating indices."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        bm25_cfg = (policy or {}).get("bm25", {})
        self.k1 = float(bm25_cfg.get("k1", 1.5))
        self.b = float(bm25_cfg.get("b", 0.75))
        self.field_weights = dict(
            bm25_cfg.get(
                "field_weights",
                {"resin_family": 2.4, "substrate_tags": 2.1, "spec_code": 2.8, "curing_notes": 1.2},
            )
        )

    def build_index(self, records: list[PaintBatchRecord]) -> MultiFieldBM25Index:
        return MultiFieldBM25Index(
            records=records,
            k1=self.k1,
            b=self.b,
            field_weights=self.field_weights,
        )

    def retrieve(self, records: list[PaintBatchRecord], request: LexQueryRequest) -> LexLaneOutput:
        index = self.build_index(records)
        tokens, hits, status = index.search(
            query_text=request.query_text,
            top_k=request.top_k,
            score_multiplier=request.score_multiplier,
            min_stock_liters=request.min_stock_liters,
        )
        return LexLaneOutput(
            query_id=request.query_id,
            query_tokens=tuple(tokens),
            hits=tuple(hits),
            status_code=status,
            corpus_size=len(records),
        )

    def retrieve_from_dicts(
        self,
        catalog_rows: list[dict[str, Any]],
        query_payload: dict[str, Any],
    ) -> dict[str, Any]:
        records = [PaintBatchRecord.from_dict(row) for row in catalog_rows]
        req = LexQueryRequest(
            query_id=str(query_payload.get("query_id", "Q-LEX")),
            query_text=str(query_payload.get("query_text", query_payload.get("text", ""))),
            top_k=int(query_payload.get("top_k", 20)),
            score_multiplier=float(query_payload.get("score_multiplier", 1.0)),
            min_stock_liters=float(query_payload.get("min_stock_liters", 0.0)),
        )
        return self.retrieve(records, req).to_dict()
