"""Tests for the SQL business questions. Run: python -m pytest
(or python -m unittest discover -s tests).

Expected values are hand-checked against the labelled synthetic sample:
15 non-cancelled lines, total revenue 324.24, of which 310.68 belongs to
identified customers (one 13.56 line has no customer id).
"""

import unittest

from customerpulse.data import load_transactions
from customerpulse.sql_analysis import parse_queries, run_queries, SQL_PATH

EXPECTED_QUERIES = [
    "monthly_revenue_trend",
    "top_products_by_revenue",
    "revenue_by_country",
    "returns_overview",
    "repeat_vs_onetime_customers",
    "top_customers",
    "new_vs_returning_revenue_by_month",
    "basket_profile",
]


class SqlAnalysisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df, report = load_transactions()  # synthetic sample fallback
        assert report.is_sample
        cls.results = run_queries(df)

    def test_all_named_queries_present_in_order(self):
        names = [name for name, _ in parse_queries(
            SQL_PATH.read_text(encoding="utf-8"))]
        self.assertEqual(names, EXPECTED_QUERIES)
        self.assertEqual(list(self.results), EXPECTED_QUERIES)

    def test_monthly_revenue_excludes_cancellations(self):
        monthly = self.results["monthly_revenue_trend"]
        self.assertEqual(list(monthly["month"]),
                         ["2010-12", "2011-01", "2011-02", "2011-03"])
        self.assertAlmostEqual(monthly["revenue"].sum(), 324.24, places=2)
        self.assertEqual(int(monthly["orders"].sum()), 13)

    def test_product_and_country_shares_sum_to_100(self):
        for name in ("top_products_by_revenue", "revenue_by_country"):
            frame = self.results[name]
            self.assertAlmostEqual(frame["revenue"].sum(), 324.24, places=2)
            self.assertAlmostEqual(frame["revenue_share_pct"].sum(), 100.0,
                                   delta=0.05)

    def test_top_product_and_country(self):
        products = self.results["top_products_by_revenue"]
        self.assertEqual(products.loc[0, "stock_code"], "85123A")
        self.assertAlmostEqual(products.loc[0, "revenue"], 122.40, places=2)
        countries = self.results["revenue_by_country"]
        self.assertEqual(countries.loc[0, "country"], "United Kingdom")
        self.assertAlmostEqual(countries.loc[0, "revenue"], 138.18, places=2)

    def test_returns_overview_counts_cancelled_lines(self):
        returns = self.results["returns_overview"]
        self.assertEqual(int(returns["cancelled_lines"].sum()), 2)
        self.assertEqual(int(returns["all_lines"].sum()), 17)
        self.assertAlmostEqual(returns["cancelled_value"].sum(), 28.05,
                               places=2)

    def test_repeat_customers_and_top_customer(self):
        repeat = self.results["repeat_vs_onetime_customers"]
        # Every identified customer in the sample ordered 2+ times.
        self.assertEqual(list(repeat["segment"]), ["repeat (2+ orders)"])
        self.assertEqual(int(repeat.loc[0, "customers"]), 5)
        self.assertAlmostEqual(repeat.loc[0, "revenue"], 310.68, places=2)

        top = self.results["top_customers"]
        self.assertEqual(str(top.loc[0, "customer_id"]), "14646")
        self.assertAlmostEqual(top.loc[0, "revenue"], 117.30, places=2)
        self.assertAlmostEqual(top["cumulative_share_pct"].iloc[-1], 100.0,
                               places=2)

    def test_new_vs_returning_splits_identified_revenue(self):
        split = self.results["new_vs_returning_revenue_by_month"]
        total = split["new_customer_revenue"].sum() \
            + split["returning_customer_revenue"].sum()
        self.assertAlmostEqual(total, 310.68, places=2)

    def test_basket_profile(self):
        basket = self.results["basket_profile"].loc[0]
        self.assertEqual(int(basket["orders"]), 13)
        self.assertAlmostEqual(basket["avg_order_value"], 24.94, places=2)
        self.assertAlmostEqual(basket["median_order_value"], 22.0, places=2)


if __name__ == "__main__":
    unittest.main()
