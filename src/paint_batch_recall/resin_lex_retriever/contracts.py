"""Typed DTO contracts for resin & specification lexical retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple


class PaintBatchRecord(NamedTuple):
    """Immutable catalog record describing an industrial marine coating batch."""

    batch_id: str
    product_name: str
    resin_family: str
    substrate_tags: str
    spec_code: str
    curing_notes: str
    flashpoint_c: float
    voc_g_per_l: float
    dft_microns: float
    max_temp_c: float
    un_class: str
    warehouse_bay: str
    stock_liters: float

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PaintBatchRecord:
        return cls(
            batch_id=str(raw["batch_id"]),
            product_name=str(raw.get("product_name", "")),
            resin_family=str(raw.get("resin_family", "")),
            substrate_tags=str(raw.get("substrate_tags", "")),
            spec_code=str(raw.get("spec_code", "")),
            curing_notes=str(raw.get("curing_notes", "")),
            flashpoint_c=float(raw.get("flashpoint_c", 0.0)),
            voc_g_per_l=float(raw.get("voc_g_per_l", 0.0)),
            dft_microns=float(raw.get("dft_microns", 0.0)),
            max_temp_c=float(raw.get("max_temp_c", 0.0)),
            un_class=str(raw.get("un_class", "NON-HAZMAT")),
            warehouse_bay=str(raw.get("warehouse_bay", "")),
            stock_liters=float(raw.get("stock_liters", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return self._asdict()


@dataclass(frozen=True, slots=True)
class LexQueryRequest:
    """Query parameters for multi-field resin/spec BM25 search."""

    query_id: str
    query_text: str
    top_k: int = 20
    score_multiplier: float = 1.0
    min_stock_liters: float = 0.0


class LexCandidateHit(NamedTuple):
    """Single scored lexical match returned by BM25 indexer."""

    batch_id: str
    rank: int
    bm25_score: float
    matched_terms: tuple[str, ...]
    field_contributions: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "rank": self.rank,
            "bm25_score": self.bm25_score,
            "matched_terms": list(self.matched_terms),
            "field_contributions": dict(self.field_contributions),
        }


@dataclass(frozen=True, slots=True)
class LexLaneOutput:
    """Lexical retrieval lane response with query tokens and diagnostic status."""

    query_id: str
    query_tokens: tuple[str, ...]
    hits: tuple[LexCandidateHit, ...]
    status_code: str
    corpus_size: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "query_tokens": list(self.query_tokens),
            "hits": [h.to_dict() for h in self.hits],
            "status_code": self.status_code,
            "corpus_size": self.corpus_size,
        }
