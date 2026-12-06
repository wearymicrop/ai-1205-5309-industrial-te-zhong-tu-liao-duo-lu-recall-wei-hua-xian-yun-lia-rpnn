"""Unit tests for resin_lex_retriever BM25 multi-field retrieval."""

from __future__ import annotations

import unittest

from paint_batch_recall.resin_lex_retriever import (
    LexQueryRequest,
    PaintBatchRecord,
    ResinLexRetrieverService,
)


def _sample_records() -> list[PaintBatchRecord]:
    return [
        PaintBatchRecord(
            batch_id="PB-EPX-1",
            product_name="Epoxy Ballast Coat",
            resin_family="epoxy polyamide",
            substrate_tags="carbon steel ballast tank imo pspc",
            spec_code="ISO12944-C5M PSPC-WBT",
            curing_notes="amine adduct low-temp cure",
            flashpoint_c=31.0,
            voc_g_per_l=240.0,
            dft_microns=250.0,
            max_temp_c=120.0,
            un_class="UN1263-PGIII",
            warehouse_bay="BAY-1",
            stock_liters=3000.0,
        ),
        PaintBatchRecord(
            batch_id="PB-ZNC-2",
            product_name="Zinc Shop Primer",
            resin_family="ethyl silicate zinc rich",
            substrate_tags="carbon steel hull plate shop primer",
            spec_code="SSPC-Paint20",
            curing_notes="moisture cure",
            flashpoint_c=14.0,
            voc_g_per_l=390.0,
            dft_microns=25.0,
            max_temp_c=400.0,
            un_class="UN1263-PGII",
            warehouse_bay="BAY-2",
            stock_liters=800.0,
        ),
        PaintBatchRecord(
            batch_id="PB-PSX-3",
            product_name="Silox Finish",
            resin_family="epoxy polysiloxane",
            substrate_tags="superstructure topside weather",
            spec_code="NORSOK-M501",
            curing_notes="moisture hybrid",
            flashpoint_c=38.0,
            voc_g_per_l=180.0,
            dft_microns=125.0,
            max_temp_c=160.0,
            un_class="UN1263-PGIII",
            warehouse_bay="BAY-3",
            stock_liters=150.0,
        ),
    ]


class TestResinLexRetriever(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ResinLexRetrieverService()
        self.records = _sample_records()

    def test_spec_code_field_weight_prioritizes_exact_match(self) -> None:
        out = self.svc.retrieve(
            self.records,
            LexQueryRequest(query_id="Q1", query_text="PSPC-WBT epoxy"),
        )
        self.assertEqual(out.status_code, "OK")
        self.assertGreaterEqual(len(out.hits), 1)
        self.assertEqual(out.hits[0].batch_id, "PB-EPX-1")

    def test_chinese_synonym_and_nfkc_normalization(self) -> None:
        out = self.svc.retrieve(
            self.records,
            LexQueryRequest(query_id="Q2", query_text="压载舱　环氧"),
        )
        self.assertEqual(out.status_code, "OK")
        self.assertEqual(out.hits[0].batch_id, "PB-EPX-1")

    def test_min_stock_liters_filters_low_inventory_batches(self) -> None:
        out = self.svc.retrieve(
            self.records,
            LexQueryRequest(query_id="Q3", query_text="epoxy", min_stock_liters=500.0),
        )
        ids = [h.batch_id for h in out.hits]
        self.assertEqual(ids, ["PB-EPX-1"])

    def test_empty_corpus_returns_explicit_status(self) -> None:
        out = self.svc.retrieve([], LexQueryRequest(query_id="Q4", query_text="epoxy"))
        self.assertEqual(out.status_code, "EMPTY_CORPUS")
        self.assertEqual(out.hits, ())

    def test_empty_or_unmatched_query_returns_zero_match_status(self) -> None:
        empty_q = self.svc.retrieve(self.records, LexQueryRequest(query_id="Q5", query_text="   "))
        self.assertEqual(empty_q.status_code, "EMPTY_QUERY_TOKENS")
        unmatched = self.svc.retrieve(self.records, LexQueryRequest(query_id="Q6", query_text="fluorosilicone"))
        self.assertEqual(unmatched.status_code, "ZERO_LEXICAL_MATCH")

    def test_score_multiplier_scales_bm25_preserving_order(self) -> None:
        base = self.svc.retrieve(self.records, LexQueryRequest(query_id="Q7", query_text="carbon steel"))
        scaled = self.svc.retrieve(
            self.records,
            LexQueryRequest(query_id="Q7", query_text="carbon steel", score_multiplier=25.0),
        )
        self.assertEqual([h.batch_id for h in base.hits], [h.batch_id for h in scaled.hits])
        self.assertAlmostEqual(scaled.hits[0].bm25_score, base.hits[0].bm25_score * 25.0, places=4)


if __name__ == "__main__":
    unittest.main()
