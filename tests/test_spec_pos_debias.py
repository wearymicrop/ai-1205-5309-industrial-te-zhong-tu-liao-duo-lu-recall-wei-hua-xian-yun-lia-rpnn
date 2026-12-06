"""Unit tests for spec_pos_debias numerical stability and IPS weighting."""

from __future__ import annotations

import math
import unittest
from decimal import Decimal, getcontext

from paint_batch_recall.spec_pos_debias import ExposureLogItem, SpecPosDebiasService
from paint_batch_recall.spec_pos_debias.ips_calibrator import stable_logsumexp, stable_softmax


class TestSpecPosDebias(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SpecPosDebiasService()

    def test_extreme_logits_logsumexp_matches_decimal_oracle(self) -> None:
        """+/-500 logits avoid inf/nan and match high-precision Decimal within 1e-6."""
        logits = [-500.0, -120.0, 0.0, 240.0, 500.0]
        lse = stable_logsumexp(logits)
        probs = stable_softmax(logits)
        self.assertTrue(math.isfinite(lse))
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)

        getcontext().prec = 50
        max_z = Decimal("500")
        dec_sum = sum((Decimal(str(x)) - max_z).exp() for x in logits)
        oracle_lse = float(max_z + dec_sum.ln())
        self.assertLess(abs(lse - oracle_lse), 1e-6)

    def test_extreme_negative_logits_do_not_underflow_to_nan(self) -> None:
        """all -500 logits normalize cleanly to uniform without 0/0 NaN."""
        probs = stable_softmax([-500.0, -500.0, -500.0])
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertAlmostEqual(probs[0], 1.0 / 3.0, places=9)

    def test_empty_exposure_logs_returns_explicit_status(self) -> None:
        """empty exposure logs return EMPTY_EXPOSURE_LOGS without ZeroDivisionError."""
        report = self.svc.estimate_debias([], affinity_logits=[1.0, 2.0])
        self.assertEqual(report.status_code, "EMPTY_EXPOSURE_LOGS")
        self.assertEqual(report.estimates_by_batch, {})
        self.assertAlmostEqual(sum(report.softmax_probs), 1.0, places=8)

    def test_all_negative_logs_do_not_divide_by_zero(self) -> None:
        """all-zero clicks/orders emit EMPTY_POSITIVE_SIGNALS with clipped prior IPS."""
        logs = [
            ExposureLogItem("PB-1", display_rank=1, clicked=0, ordered=0),
            ExposureLogItem("PB-2", display_rank=4, clicked=0, ordered=0),
        ]
        report = self.svc.estimate_debias(logs)
        self.assertEqual(report.status_code, "EMPTY_POSITIVE_SIGNALS")
        self.assertGreater(report.estimates_by_batch["PB-2"].ips_weight, report.estimates_by_batch["PB-1"].ips_weight)

    def test_tail_position_receives_higher_ips_weight_than_rank_one(self) -> None:
        logs = [
            ExposureLogItem("PB-TOP", display_rank=1, clicked=1, ordered=0),
            ExposureLogItem("PB-TOP", display_rank=1, clicked=1, ordered=0),
            ExposureLogItem("PB-TAIL", display_rank=6, clicked=1, ordered=1),
        ]
        report = self.svc.estimate_debias(logs)
        self.assertEqual(report.status_code, "OK")
        self.assertGreater(
            report.estimates_by_batch["PB-TAIL"].ips_weight,
            report.estimates_by_batch["PB-TOP"].ips_weight,
        )

    def test_ips_weights_respect_configured_clipping_ceiling(self) -> None:
        logs = [ExposureLogItem("PB-DEEP", display_rank=50, clicked=1, ordered=1)]
        report = self.svc.estimate_debias(logs)
        self.assertLessEqual(report.estimates_by_batch["PB-DEEP"].ips_weight, 8.0)


if __name__ == "__main__":
    unittest.main()
