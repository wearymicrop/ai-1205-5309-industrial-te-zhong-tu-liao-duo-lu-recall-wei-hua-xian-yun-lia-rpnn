"""Multi-field BM25 inverted index for marine resin chemistry and spec codes."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict

from .contracts import LexCandidateHit, PaintBatchRecord

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_/\.][a-z0-9]+)*|[\u4e00-\u9fff]+")

_CHEMISTRY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "环氧": ("epoxy", "epx"),
    "聚氨酯": ("polyurethane", "urethane", "puf"),
    "富锌": ("zinc", "silicate"),
    "聚硅氧烷": ("polysiloxane", "siloxane", "psx"),
    "防污": ("antifouling", "spc", "afs"),
    "压载舱": ("ballast", "wbt", "pspc"),
    "碳钢": ("carbon", "steel"),
}


def tokenize_coating_text(text: str) -> list[str]:
    """Normalize NFKC text, split technical spec tokens, and expand standard aliases."""
    normalized = unicodedata.normalize("NFKC", text or "").lower()
    raw_tokens = _TOKEN_RE.findall(normalized)
    expanded: list[str] = []
    for tok in raw_tokens:
        expanded.append(tok)
        if "-" in tok or "/" in tok or "." in tok:
            for sub in re.split(r"[-_/.]+", tok):
                if sub and sub != tok:
                    expanded.append(sub)
        if tok in _CHEMISTRY_SYNONYMS:
            expanded.extend(_CHEMISTRY_SYNONYMS[tok])
    return expanded


class MultiFieldBM25Index:
    """Deterministic field-weighted BM25F-style scorer over coating batch records."""

    FIELDS = ("resin_family", "substrate_tags", "spec_code", "curing_notes")

    def __init__(
        self,
        records: list[PaintBatchRecord],
        k1: float = 1.5,
        b: float = 0.75,
        field_weights: dict[str, float] | None = None,
    ) -> None:
        self.k1 = max(0.1, float(k1))
        self.b = min(1.0, max(0.0, float(b)))
        defaults = {
            "resin_family": 2.4,
            "substrate_tags": 2.1,
            "spec_code": 2.8,
            "curing_notes": 1.2,
        }
        self.field_weights = {f: float((field_weights or defaults).get(f, defaults[f])) for f in self.FIELDS}
        self._records: dict[str, PaintBatchRecord] = {}
        self._field_tfs: dict[str, dict[str, Counter[str]]] = {}
        self._field_lens: dict[str, dict[str, int]] = {}
        self._avgdl: dict[str, float] = {f: 1.0 for f in self.FIELDS}
        self._df: dict[str, int] = defaultdict(int)
        self._postings: dict[str, set[str]] = defaultdict(set)
        self._build(records)

    def _build(self, records: list[PaintBatchRecord]) -> None:
        len_sums: dict[str, int] = {f: 0 for f in self.FIELDS}
        for rec in records:
            self._records[rec.batch_id] = rec
            tfs_for_doc: dict[str, Counter[str]] = {}
            lens_for_doc: dict[str, int] = {}
            doc_vocab: set[str] = set()
            for field in self.FIELDS:
                tokens = tokenize_coating_text(getattr(rec, field))
                counts = Counter(tokens)
                tfs_for_doc[field] = counts
                lens_for_doc[field] = len(tokens)
                len_sums[field] += len(tokens)
                doc_vocab.update(counts.keys())
            self._field_tfs[rec.batch_id] = tfs_for_doc
            self._field_lens[rec.batch_id] = lens_for_doc
            for term in doc_vocab:
                self._df[term] += 1
                self._postings[term].add(rec.batch_id)
        n_docs = max(1, len(self._records))
        for field in self.FIELDS:
            avg = len_sums[field] / n_docs
            self._avgdl[field] = avg if avg > 0.0 else 1.0

    def idf(self, term: str) -> float:
        n_docs = len(self._records)
        if n_docs == 0:
            return 0.0
        df = self._df.get(term, 0)
        return math.log1p((n_docs - df + 0.5) / (df + 0.5))

    def search(
        self,
        query_text: str,
        top_k: int = 20,
        score_multiplier: float = 1.0,
        min_stock_liters: float = 0.0,
    ) -> tuple[list[str], list[LexCandidateHit], str]:
        tokens = tokenize_coating_text(query_text)
        if not self._records:
            return tokens, [], "EMPTY_CORPUS"
        if not tokens:
            return tokens, [], "EMPTY_QUERY_TOKENS"

        unique_q = list(dict.fromkeys(tokens))
        candidate_ids: set[str] = set()
        for term in unique_q:
            candidate_ids.update(self._postings.get(term, ()))
        if not candidate_ids:
            return tokens, [], "ZERO_LEXICAL_MATCH"

        mult = float(score_multiplier) if score_multiplier > 0.0 else 1.0
        scored: list[tuple[float, str, tuple[str, ...], dict[str, float]]] = []
        for batch_id in sorted(candidate_ids):
            rec = self._records[batch_id]
            if rec.stock_liters < min_stock_liters:
                continue
            field_scores: dict[str, float] = {f: 0.0 for f in self.FIELDS}
            matched: list[str] = []
            for term in unique_q:
                term_idf = self.idf(term)
                term_matched = False
                for field in self.FIELDS:
                    tf = self._field_tfs[batch_id][field].get(term, 0)
                    if tf <= 0:
                        continue
                    term_matched = True
                    dl = self._field_lens[batch_id][field]
                    avgdl = self._avgdl[field]
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                    bm25_component = term_idf * ((tf * (self.k1 + 1.0)) / max(denom, 1e-12))
                    field_scores[field] += self.field_weights[field] * bm25_component
                if term_matched:
                    matched.append(term)
            total = sum(field_scores.values()) * mult
            if total > 0.0:
                scaled_fields = {k: round(v * mult, 8) for k, v in field_scores.items() if v > 0.0}
                scored.append((total, batch_id, tuple(matched), scaled_fields))

        if not scored:
            return tokens, [], "ZERO_ELIGIBLE_STOCK"
        scored.sort(key=lambda item: (-item[0], item[1]))
        limited = scored[: max(1, top_k)]
        hits = [
            LexCandidateHit(
                batch_id=batch_id,
                rank=idx + 1,
                bm25_score=round(score, 8),
                matched_terms=matched,
                field_contributions=f_map,
            )
            for idx, (score, batch_id, matched, f_map) in enumerate(limited)
        ]
        return tokens, hits, "OK"
