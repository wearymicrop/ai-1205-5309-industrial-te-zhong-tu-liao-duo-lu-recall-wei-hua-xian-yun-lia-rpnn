"""Unit tests for coating_rrf_merger score calibration, IPS uplift, and digest cache."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from paint_batch_recall.coating_rrf_merger import CoatingRrfMergerService, FusionRequest
from paint_batch_recall.core import HazmatWalPool
from paint_batch_recall.flashpoint_ban_repo import FlashpointBanRepoService
from paint_batch_recall.hazmat_port_guard import HazmatPortGuardService
from paint_batch_recall.resin_lex_retriever import (
    LexCandidateHit,
    LexLaneOutput,
    PaintBatchRecord,
)
from paint_batch_recall.spec_pos_debias import ExposureLogItem, SpecPosDebiasService
from paint_batch_recall.substrate_embed_lane import DenseCandidateHit, DenseLaneOutput


def _catalog() -> list[PaintBatchRecord]:
    return [
        PaintBatchRecord("PB-1", "Epoxy A", "epoxy", "steel", "C5M", "amine", 35.0, 220.0, 250.0, 120.0, "UN1263-PGIII", "B1", 1000.0),
        PaintBatchRecord("PB-2", "Epoxy B", "epoxy", "steel", "C5M", "amine", 42.0, 180.0, 280.0, 130.0, "NON-HAZMAT", "B2", 1200.0),
        PaintBatchRecord("PB-3", "Zinc C", "silicate", "steel", "SSPC", "fast", 14.0, 390.0, 25.0, 400.0, "UN1263-PGII", "B3", 800.0),
    ]


class TestCoatingRrfMerger(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.wal = HazmatWalPool(Path(self.tmpdir.name) / "merger.db")
        self.ban_repo = FlashpointBanRepoService(self.wal)
        self.ban_repo.register_from_dict(
            {
                "edition_id": "ED-M1",
                "port_code": "PORT-1",
                "effective_start": "2026-12-01T00:00:00Z",
                "effective_end": "2026-12-20T00:00:00Z",
                "status": "ACTIVE",
                "lock_version": 1,
                "rules": [
                    {
                        "rule_id": "R-FP-23",
                        "priority": 10,
                        "rule_kind": "MIN_FLASHPOINT",
                        "min_flashpoint_c": 23.0,
                        "reason_code": "FLASHPOINT_BELOW_PORT_MIN",
                    }
                ],
            }
        )
        self.guard = HazmatPortGuardService(self.wal, self.ban_repo)
        self.merger = CoatingRrfMergerService(self.wal, self.ban_repo, self.guard)
        self.debias = SpecPosDebiasService()

    def tearDown(self) -> None:
        self.wal.close()
        self.tmpdir.cleanup()

    def _lanes(self, lex_mult: float = 1.0, dense_mult: float = 1.0) -> tuple[LexLaneOutput, DenseLaneOutput]:
        lex = LexLaneOutput(
            query_id="Q1",
            query_tokens=("epoxy", "steel"),
            hits=(
                LexCandidateHit("PB-1", 1, 14.0 * lex_mult, ("epoxy",), {"resin_family": 14.0 * lex_mult}),
                LexCandidateHit("PB-2", 2, 11.0 * lex_mult, ("epoxy",), {"resin_family": 11.0 * lex_mult}),
                LexCandidateHit("PB-3", 3, 5.0 * lex_mult, ("steel",), {"substrate_tags": 5.0 * lex_mult}),
            ),
            status_code="OK",
            corpus_size=3,
        )
        dense = DenseLaneOutput(
            query_id="Q1",
            embedding_dim=24,
            hits=(
                DenseCandidateHit("PB-2", 1, 0.92 * dense_mult, 0.95, 0.4),
                DenseCandidateHit("PB-1", 2, 0.78 * dense_mult, 0.80, 0.2),
                DenseCandidateHit("PB-3", 3, 0.41 * dense_mult, 0.50, -0.3),
            ),
            constant_feature_dims=(),
            status_code="OK",
        )
        return lex, dense

    def test_heterogeneous_score_scaling_does_not_alter_fusion_order(self) -> None:
        """scaling lexical scores by 100x must preserve fused ranking and quantiles."""
        cat = _catalog()
        deb = self.debias.estimate_debias([ExposureLogItem("PB-1", 1, 1, 0), ExposureLogItem("PB-2", 1, 1, 0)])
        lex1, dense1 = self._lanes(lex_mult=1.0, dense_mult=1.0)
        lex100, dense1b = self._lanes(lex_mult=100.0, dense_mult=1.0)

        res1 = self.merger.merge_and_filter(
            FusionRequest("R1", "Q1", "PORT-1", "2026-12-05T00:00:00Z"),
            cat, lex1, dense1, deb, persist_intercepts=False,
        )
        self.merger.invalidate_cache()
        res2 = self.merger.merge_and_filter(
            FusionRequest("R2", "Q1", "PORT-1", "2026-12-05T00:00:00Z"),
            cat, lex100, dense1b, deb, persist_intercepts=False,
        )
        self.assertEqual([c.batch_id for c in res1.candidates], [c.batch_id for c in res2.candidates])
        self.assertEqual([c.fused_score for c in res1.candidates], [c.fused_score for c in res2.candidates])

    def test_ips_uplift_promotes_underexposed_tail_candidate(self) -> None:
        """tail item with higher IPS weight breaks symmetric tie ahead of top-exposed item."""
        cat = _catalog()
        deb = self.debias.estimate_debias(
            [
                ExposureLogItem("PB-1", display_rank=1, clicked=1, ordered=0),
                ExposureLogItem("PB-2", display_rank=8, clicked=1, ordered=1),
            ]
        )
        lex = LexLaneOutput("Q-TIE", ("epoxy",), (LexCandidateHit("PB-1", 1, 10.0, ("epoxy",), {}), LexCandidateHit("PB-2", 2, 10.0, ("epoxy",), {})), "OK", 3)
        dense = DenseLaneOutput("Q-TIE", 24, (DenseCandidateHit("PB-2", 1, 0.85, 0.85, 0.2), DenseCandidateHit("PB-1", 2, 0.85, 0.85, 0.2)), (), "OK")
        res = self.merger.merge_and_filter(
            FusionRequest("R-IPS", "Q-TIE", "PORT-1", "2026-12-05T00:00:00Z"),
            cat, lex, dense, deb, persist_intercepts=False,
        )
        self.assertEqual(res.candidates[0].batch_id, "PB-2")

    def test_hazmat_intercepted_batch_excluded_from_fused_candidates(self) -> None:
        cat = _catalog()
        deb = self.debias.estimate_debias([])
        lex, dense = self._lanes()
        res = self.merger.merge_and_filter(
            FusionRequest("R-FLT", "Q1", "PORT-1", "2026-12-05T00:00:00Z"),
            cat, lex, dense, deb, persist_intercepts=False,
        )
        self.assertNotIn("PB-3", [c.batch_id for c in res.candidates])
        self.assertEqual([i.batch_id for i in res.intercepted], ["PB-3"])

    def test_cache_invalidates_when_embargo_edition_changes(self) -> None:
        """promoting a stricter embargo edition changes edition_digest and cache_key."""
        cat = _catalog()
        deb = self.debias.estimate_debias([])
        lex, dense = self._lanes()
        r1 = self.merger.merge_and_filter(
            FusionRequest("R-C1", "Q1", "PORT-1", "2026-12-05T00:00:00Z"),
            cat, lex, dense, deb, persist_intercepts=False,
        )
        r1_hit = self.merger.merge_and_filter(
            FusionRequest("R-C2", "Q1", "PORT-1", "2026-12-05T00:00:00Z"),
            cat, lex, dense, deb, persist_intercepts=False,
        )
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r1_hit.cache_hit)

        self.ban_repo.register_from_dict(
            {
                "edition_id": "ED-M2",
                "port_code": "PORT-1",
                "effective_start": "2026-12-20T00:00:00Z",
                "effective_end": "2026-12-31T00:00:00Z",
                "status": "ACTIVE",
                "lock_version": 1,
                "rules": [
                    {
                        "rule_id": "R-FP-40",
                        "priority": 5,
                        "rule_kind": "MIN_FLASHPOINT",
                        "min_flashpoint_c": 40.0,
                        "reason_code": "FLASHPOINT_BELOW_PORT_MIN",
                    }
                ],
            }
        )
        r2 = self.merger.merge_and_filter(
            FusionRequest("R-C3", "Q1", "PORT-1", "2026-12-22T00:00:00Z"),
            cat, lex, dense, deb, persist_intercepts=False,
        )
        self.assertFalse(r2.cache_hit)
        self.assertNotEqual(r1.cache_key, r2.cache_key)
        self.assertEqual([c.batch_id for c in r2.candidates], ["PB-2"])

    def test_cache_invalidates_when_rrf_k_changes(self) -> None:
        """changing rrf_k produces a distinct cache key and misses old cache."""
        cat = _catalog()
        deb = self.debias.estimate_debias([])
        lex, dense = self._lanes()
        r1 = self.merger.merge_and_filter(
            FusionRequest("R-K1", "Q1", "PORT-1", "2026-12-05T00:00:00Z", rrf_k=60),
            cat, lex, dense, deb, persist_intercepts=False,
        )
        r2 = self.merger.merge_and_filter(
            FusionRequest("R-K2", "Q1", "PORT-1", "2026-12-05T00:00:00Z", rrf_k=12),
            cat, lex, dense, deb, persist_intercepts=False,
        )
        self.assertFalse(r2.cache_hit)
        self.assertNotEqual(r1.cache_key, r2.cache_key)

    def test_conservation_across_total_candidates(self) -> None:
        cat = _catalog()
        deb = self.debias.estimate_debias([])
        lex, dense = self._lanes()
        res = self.merger.merge_and_filter(
            FusionRequest("R-CON", "Q1", "PORT-1", "2026-12-05T00:00:00Z"),
            cat, lex, dense, deb, persist_intercepts=False,
        )
        self.assertEqual(res.total_candidates, len(res.candidates) + len(res.intercepted))


if __name__ == "__main__":
    unittest.main()
