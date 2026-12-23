"""Tests for the forecast baseline. Run: python -m pytest
(or python -m unittest discover -s tests).

Fixtures are deterministic synthetic series built in this file,
labelled as such: they verify the method, they are not results.
"""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from customerpulse.data import clean_transactions, load_transactions
from customerpulse.forecast import (
    backtest,
    default_holdout,
    forecast_next,
    monthly_series,
    run_forecast,
)


def raw(rows):
    return pd.DataFrame(rows, columns=[
        "Invoice", "StockCode", "Description", "Quantity",
        "InvoiceDate", "Price", "Customer ID", "Country",
    ])


def series_of(values, start="2011-01-01"):
    return pd.DataFrame({
        "month": pd.date_range(start, periods=len(values), freq="MS"),
        "revenue": [float(v) for v in values],
    })


class MonthlySeriesTest(unittest.TestCase):
    def test_gap_month_becomes_zero_not_missing(self):
        df, _ = clean_transactions(raw([
            ["100001", "A1", "MUG", 1, "2011-01-05 10:00", 10.0, 1,
             "France"],
            ["100002", "A1", "MUG", 1, "2011-03-05 10:00", 30.0, 1,
             "France"],
            ["C100003", "A1", "MUG", -1, "2011-02-05 10:00", 10.0, 1,
             "France"],
        ]))
        series = monthly_series(df)
        self.assertEqual(
            list(series["month"].dt.strftime("%Y-%m")),
            ["2011-01", "2011-02", "2011-03"],
        )
        # February had only a cancellation: revenue 0, still present.
        self.assertEqual(list(series["revenue"]), [10.0, 0.0, 30.0])

    def test_sample_series_reconciles_to_day3_total(self):
        df, report = load_transactions()
        self.assertTrue(report.is_sample)
        series = monthly_series(df)
        self.assertEqual(round(series["revenue"].sum(), 2), 324.24)
        self.assertEqual(list(series["revenue"]),
                         [167.98, 33.92, 15.30, 107.04])


class BacktestTest(unittest.TestCase):
    def test_holdout_is_time_ordered_and_scored(self):
        # Train 10/20/30, hold out 40: naive says 30 (MAE 10),
        # mean_3m says 20 (MAE 20), trend extrapolates to 40 (MAE 0).
        result = backtest(series_of([10, 20, 30, 40]))
        self.assertEqual(result["status"], "scored")
        self.assertEqual(result["holdout_months"], 1)
        self.assertEqual(result["train_end_month"], "2011-03")
        self.assertEqual(result["holdout_start_month"], "2011-04")
        self.assertEqual(result["actual"], [40.0])
        self.assertEqual(result["scores"]["naive_last"]["mae"], 10.0)
        self.assertEqual(result["scores"]["mean_3m"]["mae"], 20.0)
        self.assertEqual(result["scores"]["linear_trend"]["mae"], 0.0)
        # One held-out month ranks methods but crowns no winner.
        self.assertIsNone(result["best_method"])
        self.assertNotIn("seasonal_naive", result["scores"])

    def test_too_short_refuses_scores(self):
        result = backtest(series_of([10, 20, 30]))
        self.assertEqual(result["status"], "insufficient_history")
        self.assertEqual(result["scores"], {})
        self.assertIsNone(result["best_method"])

    def test_default_holdout_bands(self):
        self.assertEqual(default_holdout(3), 0)
        self.assertEqual(default_holdout(4), 1)
        self.assertEqual(default_holdout(11), 1)
        self.assertEqual(default_holdout(12), 3)

    def test_seasonal_naive_and_winner_with_a_year(self):
        # Perfectly repeating year: seasonal naive must be exact and
        # win the 3-month holdout.
        year = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
        result = backtest(series_of(year + year[:3]))
        self.assertEqual(result["holdout_months"], 3)
        self.assertEqual(result["scores"]["seasonal_naive"]["mae"], 0.0)
        self.assertEqual(result["best_method"], "seasonal_naive")


class ForecastNextTest(unittest.TestCase):
    def test_methods_and_future_months(self):
        future = forecast_next(series_of([10, 20, 30, 40]), horizon=2)
        self.assertEqual(
            list(future["month"].dt.strftime("%Y-%m")),
            ["2011-05", "2011-06"],
        )
        self.assertEqual(list(future["naive_last"]), [40.0, 40.0])
        self.assertEqual(list(future["mean_3m"]), [30.0, 30.0])
        self.assertEqual(list(future["linear_trend"]), [50.0, 60.0])
        self.assertNotIn("seasonal_naive", future.columns)

    def test_falling_trend_floors_at_zero(self):
        future = forecast_next(series_of([100, 60, 20]), horizon=2)
        self.assertEqual(list(future["linear_trend"]), [0.0, 0.0])

    def test_run_forecast_writes_chart(self):
        df, report = load_transactions()
        with tempfile.TemporaryDirectory() as tmp:
            result = run_forecast(df, Path(tmp),
                                  is_sample=report.is_sample)
            self.assertTrue(Path(result["charts"][0]).exists())
            self.assertEqual(result["backtest"]["status"], "scored")
            self.assertEqual(len(result["forecast"]), 3)


if __name__ == "__main__":
    unittest.main()
