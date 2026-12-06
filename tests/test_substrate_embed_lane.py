"""Unit tests for substrate_embed_lane Welford standardization and dense recall."""

from __future__ import annotations

import math
import unittest

from paint_batch_recall.resin_lex_retriever import PaintBatchRecord
from paint_batch_recall.substrate_embed_lane import (
    DenseQueryRequest,
    SubstrateEmbedLaneService,
)


def _records() -> list[PaintBatchRecord]:
    return [
        PaintBatchRecord(
            batch_id="PB-A",
            product_name="Ballast Epoxy",
            resin_family="epoxy amine",
            substrate_tags="carbon steel ballast tank",
            spec_code="IMO-PSPC",
            curing_notes="solvent free",
            flashpoint_c=65.0,
            voc_g_per_l=20.0,
            dft_microns=300.0,
            max_temp_c=110.0,
            un_class="NON-HAZMAT",
            warehouse_bay="B1",
            stock_liters=2000.0,
        ),
        PaintBatchRecord(
            batch_id="PB-B",
            product_name="Zinc Primer",
            resin_family="ethyl silicate zinc",
            substrate_tags="carbon steel weldable",
            spec_code="SSPC-20",
            curing_notes="moisture",
            flashpoint_c=14.0,
            voc_g_per_l=390.0,
            dft_microns=25.0,
            max_temp_c=400.0,
            un_class="UN1263-PGII",
            warehouse_bay="B2",
            stock_liters=1200.0,
        ),
        PaintBatchRecord(
            batch_id="PB-C",
            product_name="Topcoat PU",
            resin_family="polyurethane",
            substrate_tags="aluminum topside",
            spec_code="ISO-C4",
            curing_notes="gloss",
            flashpoint_c=27.0,
            voc_g_per_l=340.0,
            dft_microns=60.0,
            max_temp_c=120.0,
            un_class="UN1263-PGIII",
            warehouse_bay="B3",
            stock_liters=1500.0,
        ),
    ]


class TestSubstrateEmbedLane(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SubstrateEmbedLaneService()

    def test_welford_large_offset_and_constant_column_stability(self) -> None:
        """1e5 offset + constant column must not suffer catastrophic cancellation or div-by-zero."""
        rows = [
            [100000.0, 42.0, 100000.001],
            [100000.002, 42.0, 100000.003],
            [100000.004, 42.0, 100000.005],
        ]
        normed, stats = self.svc.normalize_feature_matrix(rows, eps=1e-8)
        self.assertIn(1, stats.constant_dims)
        self.assertGreater(stats.variances[0], 0.0)
        for row in normed:
            self.assertEqual(row[1], 0.0)
            self.assertTrue(all(math.isfinite(val) for val in row))

    def test_welford_non_finite_values_sanitized(self) -> None:
        rows = [[float("nan"), 10.0], [2.0, float("inf")], [4.0, 20.0]]
        normed, _ = self.svc.normalize_feature_matrix(rows)
        for row in normed:
            self.assertTrue(all(math.isfinite(val) for val in row))

    def test_dense_retrieval_ranks_matching_substrate_and_phys_specs(self) -> None:
        out = self.svc.retrieve(
            _records(),
            DenseQueryRequest(
                query_id="DQ-1",
                target_substrate="carbon steel ballast tank",
                query_text="solvent free high flashpoint epoxy",
                required_flashpoint_min_c=30.0,
                required_voc_max_g_per_l=250.0,
                preferred_dft_microns=300.0,
            ),
        )
        self.assertEqual(out.status_code, "OK")
        self.assertEqual(out.hits[0].batch_id, "PB-A")

    def test_empty_catalog_handled_gracefully(self) -> None:
        out = self.svc.retrieve(
            [],
            DenseQueryRequest(query_id="DQ-EMPTY", target_substrate="steel", query_text="epoxy"),
        )
        self.assertEqual(out.status_code, "EMPTY_CATALOG")
        self.assertEqual(out.hits, ())

    def test_constant_phys_columns_reported_in_output(self) -> None:
        uniform = [
            PaintBatchRecord(
                batch_id=f"PB-{i}",
                product_name="Uniform",
                resin_family="epoxy",
                substrate_tags="steel",
                spec_code="C5M",
                curing_notes="amine",
                flashpoint_c=30.0,
                voc_g_per_l=200.0,
                dft_microns=150.0,
                max_temp_c=100.0,
                un_class="NON-HAZMAT",
                warehouse_bay="B1",
                stock_liters=500.0,
            )
            for i in range(3)
        ]
        out = self.svc.retrieve(
            uniform,
            DenseQueryRequest(query_id="DQ-CONST", target_substrate="steel", query_text="epoxy"),
        )
        self.assertEqual(out.constant_feature_dims, (0, 1, 2, 3))
        self.assertTrue(all(math.isfinite(h.dense_score) for h in out.hits))

    def test_retrieve_from_dicts_respects_top_k(self) -> None:
        raw = [r.to_dict() for r in _records()]
        res = self.svc.retrieve_from_dicts(raw, {"query_text": "aluminum topside", "top_k": 2})
        self.assertEqual(len(res["hits"]), 2)
        self.assertEqual(res["embedding_dim"], 24)


if __name__ == "__main__":
    unittest.main()
