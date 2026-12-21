"""Tests for EDA / cohort / RFM. Run: python -m pytest
(or python -m unittest discover -s tests)."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from customerpulse.data import clean_transactions, load_transactions
from customerpulse.eda import (
    cohort_retention,
    monthly_revenue,
    rfm_table,
    run_eda,
    segment_summary,
)


def raw(rows):
    return pd.DataFrame(rows, columns=[
        "Invoice", "StockCode", "Description", "Quantity",
        "InvoiceDate", "Price", "Customer ID", "Country",
    ])


class MonthlyRevenueTest(unittest.TestCase):
    def test_monthly_totals_exclude_cancellations(self):
        df, _ = clean_transactions(raw([
            ["100001", "A1", "MUG", 2, "2011-01-05 10:00", 5.0, 1, "France"],
            ["100002", "A1", "MUG", 1, "2011-01-20 10:00", 10.0, 2, "France"],
            ["C100003", "A1", "MUG", -1, "2011-01-21 10:00", 10.0, 2, "France"],
            ["100004", "A1", "MUG", 3, "2011-02-02 10:00", 5.0, 1, "France"],
        ]))
        monthly = monthly_revenue(df)
        self.assertEqual(list(monthly["revenue"]), [20.0, 15.0])
        self.assertEqual(list(monthly["orders"]), [2, 1])
        self.assertEqual(list(monthly["avg_order_value"]), [10.0, 15.0])


class CohortRetentionTest(unittest.TestCase):
    def test_cohort_rates_by_period(self):
        df, _ = clean_transactions(raw([
            # Cohort 2011-01: customers 1 and 2; only 1 returns in Feb.
            ["100001", "A1", "MUG", 1, "2011-01-05 10:00", 5.0, 1, "France"],
            ["100002", "A1", "MUG", 1, "2011-01-06 10:00", 5.0, 2, "France"],
            ["100003", "A1", "MUG", 1, "2011-02-05 10:00", 5.0, 1, "France"],
            # Cohort 2011-02: customer 3.
            ["100004", "A1", "MUG", 1, "2011-02-07 10:00", 5.0, 3, "France"],
            # Cancelled / anonymous lines never create or extend a cohort.
            ["C100005", "A1", "MUG", -1, "2011-03-01 10:00", 5.0, 2, "France"],
            ["100006", "A1", "MUG", 1, "2011-03-02 10:00", 5.0, None, "France"],
        ]))
        cohorts = cohort_retention(df)
        jan = cohorts[cohorts["cohort_month"] == "2011-01-01"]
        self.assertEqual(list(jan["period_index"]), [0, 1])
        self.assertEqual(list(jan["cohort_size"]), [2, 2])
        self.assertEqual(list(jan["retention_rate"]), [1.0, 0.5])
        feb = cohorts[cohorts["cohort_month"] == "2011-02-01"]
        self.assertEqual(list(feb["retention_rate"]), [1.0])


class RfmTest(unittest.TestCase):
    def setUp(self):
        rows = []
        # Customer 1: frequent, recent, high spend. Customer 5: one old
        # small order. Customers 2-4 in between.
        plan = [
            (1, ["2011-03-28", "2011-03-29", "2011-03-30", "2011-03-31"], 50.0),
            (2, ["2011-03-01", "2011-03-15"], 20.0),
            (3, ["2011-02-01", "2011-02-20"], 10.0),
            (4, ["2011-01-10"], 8.0),
            (5, ["2010-12-01"], 5.0),
        ]
        invoice = 100000
        for customer, dates, price in plan:
            for date in dates:
                invoice += 1
                rows.append([str(invoice), "A1", "MUG", 1,
                             f"{date} 10:00", price, customer, "France"])
        # A cancellation must not count as frequency or monetary.
        rows.append(["C999999", "A1", "MUG", -1, "2011-03-31 11:00",
                     50.0, 1, "France"])
        self.df, _ = clean_transactions(raw(rows))

    def test_rfm_values_and_snapshot(self):
        rfm = rfm_table(self.df)
        top = rfm.iloc[0]
        self.assertEqual(top["customer_id"], "1")
        self.assertEqual(top["frequency"], 4)
        self.assertEqual(top["monetary"], 200.0)
        # Snapshot is the day after the last purchase (2011-04-01).
        self.assertEqual(top["recency_days"], 1)
        oldest = rfm[rfm["customer_id"] == "5"].iloc[0]
        self.assertGreater(oldest["recency_days"], 100)

    def test_scores_and_segments(self):
        rfm = rfm_table(self.df)
        self.assertTrue(rfm[["r_score", "f_score", "m_score"]]
                        .isin([1, 2, 3, 4, 5]).all().all())
        by_customer = rfm.set_index("customer_id")
        self.assertEqual(by_customer.loc["1", "segment"], "Champions")
        self.assertEqual(by_customer.loc["5", "segment"], "Hibernating")
        self.assertEqual(len(by_customer.loc["1", "rfm_score"]), 3)

    def test_segment_summary_reconciles(self):
        rfm = rfm_table(self.df)
        segments = segment_summary(rfm)
        self.assertEqual(segments["customers"].sum(), 5)
        self.assertAlmostEqual(segments["revenue"].sum(),
                               rfm["monetary"].sum())
        self.assertAlmostEqual(segments["revenue_share_pct"].sum(), 100.0,
                               places=1)


class SampleRunTest(unittest.TestCase):
    def test_sample_eda_and_charts(self):
        df, report = load_transactions()
        self.assertTrue(report.is_sample)
        with tempfile.TemporaryDirectory() as tmp:
            result = run_eda(df, Path(tmp), is_sample=True)
            # Monthly revenue reconciles with the Day 3 SQL total.
            self.assertAlmostEqual(
                result["monthly_revenue"]["revenue"].sum(), 324.24)
            self.assertEqual(len(result["rfm"]), 5)
            for chart in result["charts"]:
                path = Path(chart)
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 1000)

    def test_sample_cohorts_start_at_full_retention(self):
        df, _ = load_transactions()
        cohorts = cohort_retention(df)
        first_period = cohorts[cohorts["period_index"] == 0]
        self.assertTrue((first_period["retention_rate"] == 1.0).all())
        self.assertEqual(first_period["cohort_size"].sum(), 5)


if __name__ == "__main__":
    unittest.main()
