"""Tests for the one-command demo (bonus day).

The demo's whole point is cross-layer reconciliation, so the tests
pin the verified synthetic-sample numbers from Days 2-6 and prove a
tampered layer is caught instead of smoothed over.
"""

import unittest
from unittest import mock

from customerpulse import demo
from customerpulse.data import load_transactions


class DemoSampleTest(unittest.TestCase):
    """Verified against the labelled synthetic sample (Days 2-6)."""

    @classmethod
    def setUpClass(cls):
        cls.df, cls.report = load_transactions()
        assert cls.report.is_sample
        cls.result = demo.run_demo(cls.df, cls.report)

    def test_sample_is_labelled_and_cleaning_matches_day_2(self):
        self.assertTrue(self.result["is_sample"])
        self.assertEqual(self.result["cleaning"]["rows_in"], 20)
        self.assertEqual(self.result["cleaning"]["rows_out"], 17)

    def test_every_layer_reconciles_to_the_day_3_total(self):
        layers = self.result["revenue_by_layer"]
        for name in ("dashboard_kpis", "sql_monthly_trend",
                     "eda_monthly", "forecast_series"):
            self.assertEqual(layers[name], 324.24, name)
        self.assertEqual(layers["rfm_identified_customers"], 310.68)
        self.assertEqual(layers["kmeans_segment_profiles"], 310.68)
        self.assertEqual(layers["unidentified_customers"], 13.56)
        self.assertTrue(self.result["reconciled"])
        self.assertTrue(all(self.result["checks"].values()))

    def test_model_refusals_are_reported_not_hidden(self):
        self.assertEqual(self.result["churn"]["status"],
                         "insufficient_data")
        self.assertEqual(self.result["segmentation"]["silhouette"],
                         0.0182)
        backtest = self.result["forecast"]["backtest"]
        self.assertEqual(backtest["status"], "scored")
        self.assertIsNone(backtest["best_method"])  # 1 holdout month

    def test_all_sql_questions_ran(self):
        self.assertEqual(len(self.result["sql_queries_run"]), 8)

    def test_format_states_sample_and_verdict(self):
        text = demo.format_demo(self.result)
        self.assertIn("SYNTHETIC SAMPLE", text)
        self.assertIn("RECONCILED", text)
        self.assertNotIn("NOT RECONCILED", text)


class DemoMismatchTest(unittest.TestCase):
    def test_a_drifting_layer_fails_reconciliation(self):
        df, report = load_transactions()
        real_kpis = demo.compute_kpis

        def inflated(frame):
            kpis = real_kpis(frame)
            kpis["revenue"] = round(kpis["revenue"] + 100.0, 2)
            return kpis

        with mock.patch.object(demo, "compute_kpis", inflated):
            result = demo.run_demo(df, report)
        self.assertFalse(result["reconciled"])
        self.assertFalse(
            result["checks"]["dashboard_vs_sql_revenue"])
        self.assertIn("NOT RECONCILED", demo.format_demo(result))


if __name__ == "__main__":
    unittest.main()
