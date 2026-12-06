"""Welford online standardization and signed-hash dense projection for coating specs."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Sequence

from ..resin_lex_retriever.contracts import PaintBatchRecord
from .contracts import DenseCandidateHit, DenseQueryRequest, WelfordStats

_WORD_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+")


def compute_welford_stats(rows: Sequence[Sequence[float]]) -> WelfordStats:
    """Compute column-wise mean and variance in one numerically stable pass."""
    if not rows:
        return WelfordStats(means=(), variances=(), sample_count=0, constant_dims=())
    dim = len(rows[0])
    means = [0.0] * dim
    m2 = [0.0] * dim
    count = 0
    for row in rows:
        if len(row) != dim:
            raise ValueError(f"Inconsistent feature row width: expected {dim}, got {len(row)}")
        count += 1
        for j in range(dim):
            val = float(row[j])
            if not math.isfinite(val):
                val = 0.0
            delta = val - means[j]
            means[j] += delta / count
            delta2 = val - means[j]
            m2[j] += delta * delta2
    variances = [max(0.0, m2[j] / count) for j in range(dim)]
    constant_dims = tuple(j for j, v in enumerate(variances) if v <= 1e-18)
    return WelfordStats(
        means=tuple(means),
        variances=tuple(variances),
        sample_count=count,
        constant_dims=constant_dims,
    )


def standardize_matrix_welford(
    rows: Sequence[Sequence[float]],
    eps: float = 1e-8,
    stats: WelfordStats | None = None,
) -> tuple[list[list[float]], WelfordStats]:
    """Standardize feature matrix with eps placed strictly inside sqrt(var + eps)."""
    fitted = stats if stats is not None else compute_welford_stats(rows)
    if not rows:
        return [], fitted
    safe_eps = max(float(eps), 1e-15)
    inv_stds = [1.0 / math.sqrt(var + safe_eps) for var in fitted.variances]
    normalized: list[list[float]] = []
    for row in rows:
        vec = [
            (float(row[j]) - fitted.means[j]) * inv_stds[j]
            if math.isfinite(float(row[j]))
            else 0.0
            for j in range(len(fitted.means))
        ]
        normalized.append(vec)
    return normalized, fitted


def _signed_hash_projection(text: str, dim: int) -> list[float]:
    vec = [0.0] * dim
    tokens = _WORD_RE.findall((text or "").lower())
    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign
    return _l2_normalize(vec)


def _l2_normalize(vec: Sequence[float]) -> list[float]:
    sq_sum = math.fsum(x * x for x in vec)
    if sq_sum <= 1e-18:
        return [0.0 for _ in vec]
    norm = math.sqrt(sq_sum)
    return [x / norm for x in vec]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b))


class SubstrateDenseProjector:
    """Projects coating physicochemical metrics and substrate text into L2-normalized embeddings."""

    def __init__(self, semantic_dim: int = 20, variance_eps: float = 1e-8) -> None:
        self.semantic_dim = max(8, int(semantic_dim))
        self.variance_eps = float(variance_eps)

    def _raw_phys_vector(self, record: PaintBatchRecord) -> list[float]:
        return [
            record.flashpoint_c,
            record.voc_g_per_l,
            record.dft_microns,
            record.max_temp_c,
        ]

    def _query_phys_vector(self, req: DenseQueryRequest) -> list[float]:
        return [
            req.required_flashpoint_min_c,
            req.required_voc_max_g_per_l,
            req.preferred_dft_microns,
            req.preferred_max_temp_c,
        ]

    def score_batches(
        self,
        records: list[PaintBatchRecord],
        request: DenseQueryRequest,
    ) -> tuple[list[DenseCandidateHit], tuple[int, ...], str]:
        if not records:
            return [], (), "EMPTY_CATALOG"
        raw_phys = [self._raw_phys_vector(r) for r in records]
        norm_phys_docs, stats = standardize_matrix_welford(raw_phys, eps=self.variance_eps)
        norm_phys_q_list, _ = standardize_matrix_welford(
            [self._query_phys_vector(request)],
            eps=self.variance_eps,
            stats=stats,
        )
        q_phys_vec = norm_phys_q_list[0]
        q_sem_vec = _signed_hash_projection(
            f"{request.target_substrate} {request.query_text}",
            self.semantic_dim,
        )
        q_full = _l2_normalize(q_sem_vec + [0.35 * x for x in q_phys_vec])

        mult = float(request.score_multiplier) if request.score_multiplier > 0.0 else 1.0
        scored: list[tuple[float, float, float, str]] = []
        for idx, rec in enumerate(records):
            d_sem_vec = _signed_hash_projection(
                f"{rec.substrate_tags} {rec.resin_family} {rec.spec_code}",
                self.semantic_dim,
            )
            d_phys_vec = norm_phys_docs[idx]
            d_full = _l2_normalize(d_sem_vec + [0.35 * x for x in d_phys_vec])
            cos_sim = _dot(q_full, d_full)
            fp_margin = (rec.flashpoint_c - request.required_flashpoint_min_c) / 20.0
            voc_margin = (request.required_voc_max_g_per_l - rec.voc_g_per_l) / 200.0
            phys_margin = max(-1.0, min(1.0, 0.5 * fp_margin + 0.5 * voc_margin))
            raw_score = (0.85 * cos_sim + 0.15 * phys_margin) * mult
            scored.append((raw_score, cos_sim, phys_margin, rec.batch_id))

        scored.sort(key=lambda item: (-item[0], item[3]))
        limited = scored[: max(1, request.top_k)]
        hits = [
            DenseCandidateHit(
                batch_id=batch_id,
                rank=i + 1,
                dense_score=round(raw_score, 8),
                cosine_similarity=round(cos_sim, 8),
                phys_margin_score=round(phys_margin, 8),
            )
            for i, (raw_score, cos_sim, phys_margin, batch_id) in enumerate(limited)
        ]
        return hits, stats.constant_dims, "OK"
