"""Tests for the dashboard data layer. Run: python -m pytest
(or python -m unittest discover -s tests).

The Streamlit view (app.py) is a thin shell over these functions;
testing them tests the numbers the dashboard shows.
"""

import unittest

from customerpulse.dashboard import (
    compute_kpis,
    filter_transactions,
    revenue_by_country,
    top_products,
)
from customerpulse.data import load_transactions


class DashboardSampleTest(unittest.TestCase):
    """Verified against the labelled synthetic sample (Days 2-4)."""

    @classmethod
    def setUpClass(cls):
        cls.df, cls.report = load_transactions()
        assert cls.report.is_sample

    def test_kpis_reconcile_with_earlier_days(self):
        kpis = compute_kpis(self.df)
        self.assertEqual(kpis["revenue"], 324.24)       # Day 3 total
        self.assertEqual(kpis["orders"], 13)
        self.assertEqual(kpis["customers"], 5)
        self.assertEqual(kpis["avg_order_value"], 24.94)
        self.assertEqual(kpis["repeat_customers"], 5)   # all repeat
        self.assertEqual(kpis["repeat_rate_pct"], 100.0)
        self.assertEqual(kpis["cancelled_lines"], 2)
        self.assertEqual(kpis["cancelled_value"], 28.05)
        self.assertEqual(kpis["lines_missing_customer"], 1)

    def test_country_filter(self):
        uk = filter_transactions(self.df, countries=["United Kingdom"])
        self.assertEqual(compute_kpis(uk)["revenue"], 138.18)  # Day 3
        empty = filter_transactions(self.df, countries=[])
        self.assertTrue(empty.empty)
        kpis = compute_kpis(empty)
        self.assertEqual(kpis["revenue"], 0.0)
        self.assertIsNone(kpis["avg_order_value"])
        self.assertIsNone(kpis["repeat_rate_pct"])

    def test_date_filter_is_inclusive(self):
        jan = filter_transactions(self.df, start="2011-01-01",
                                  end="2011-01-31")
        self.assertEqual(compute_kpis(jan)["revenue"], 33.92)  # Day 4

    def test_top_products_and_country_shares(self):
        products = top_products(self.df)
        self.assertEqual(products.iloc[0]["stock_code"], "85123A")
        self.assertEqual(products.iloc[0]["revenue"], 122.40)
        self.assertEqual(products.iloc[0]["revenue_share_pct"], 37.75)
        countries = revenue_by_country(self.df)
        self.assertEqual(countries.iloc[0]["country"], "United Kingdom")
        self.assertEqual(countries.iloc[0]["revenue_share_pct"], 42.62)
        self.assertAlmostEqual(
            countries["revenue_share_pct"].sum(), 100.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
