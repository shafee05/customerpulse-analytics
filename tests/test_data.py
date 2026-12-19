"""Tests for the loading/cleaning pipeline. Run: python -m pytest
(or python -m unittest discover -s tests)."""

import unittest

import pandas as pd

from customerpulse.data import clean_transactions, load_transactions


def raw(rows):
    return pd.DataFrame(rows, columns=[
        "Invoice", "StockCode", "Description", "Quantity",
        "InvoiceDate", "Price", "Customer ID", "Country",
    ])


class CleanTransactionsTest(unittest.TestCase):
    def test_cancellation_flag_and_revenue(self):
        df, report = clean_transactions(raw([
            ["100001", "A1", "MUG", 2, "2011-01-01 10:00", 3.50, 17850, "United Kingdom"],
            ["C100002", "A1", "MUG", -2, "2011-01-02 10:00", 3.50, 17850, "United Kingdom"],
        ]))
        self.assertEqual(report.rows_out, 2)  # cancellations are kept
        self.assertEqual(report.cancelled_lines, 1)
        self.assertEqual(list(df["revenue"]), [7.0, -7.0])
        self.assertEqual(list(df["is_cancelled"]), [False, True])

    def test_duplicates_and_invalid_rows_are_counted(self):
        good = ["100001", "A1", "MUG", 1, "2011-01-01 10:00", 2.0, 1, "France"]
        df, report = clean_transactions(raw([
            good, list(good),                                            # duplicate
            ["100002", "A1", "MUG", 0, "2011-01-01 10:00", 2.0, 1, "France"],   # zero qty
            ["100003", "A1", "MUG", 1, "not-a-date", 2.0, 1, "France"],         # bad date
            ["", "A1", "MUG", 1, "2011-01-01 10:00", 2.0, 1, "France"],        # no invoice
        ]))
        self.assertEqual(report.rows_in, 5)
        self.assertEqual(report.duplicates_dropped, 1)
        self.assertEqual(report.invalid_rows_dropped, 3)
        self.assertEqual(report.rows_out, 1)

    def test_missing_customer_is_kept_and_counted(self):
        df, report = clean_transactions(raw([
            ["100001", "A1", "MUG", 1, "2011-01-01 10:00", 2.0, None, "France"],
            ["100002", "A1", "MUG", 1, "2011-01-01 11:00", 2.0, 12345.0, "France"],
        ]))
        self.assertEqual(report.lines_missing_customer, 1)
        # Float-style ids are normalised to plain integer strings.
        self.assertEqual(df.loc[1, "customer_id"], "12345")

    def test_old_column_spellings_are_accepted(self):
        old = pd.DataFrame(
            [["100001", "A1", "MUG", 1, "2011-01-01 10:00", 2.0, 1, "France"]],
            columns=["InvoiceNo", "StockCode", "Description", "Quantity",
                     "InvoiceDate", "UnitPrice", "CustomerID", "Country"],
        )
        df, _ = clean_transactions(old)
        self.assertEqual(df.loc[0, "unit_price"], 2.0)

    def test_missing_column_raises(self):
        with self.assertRaises(ValueError):
            clean_transactions(pd.DataFrame({"Invoice": ["100001"]}))

    def test_sample_fallback_loads_and_is_labelled(self):
        df, report = load_transactions()  # no real file in the repo
        self.assertTrue(report.is_sample)
        self.assertEqual(report.rows_in, 20)
        self.assertEqual(report.duplicates_dropped, 1)
        self.assertEqual(report.invalid_rows_dropped, 2)
        self.assertEqual(report.rows_out, 17)
        self.assertEqual(report.cancelled_lines, 2)
        self.assertEqual(report.lines_missing_customer, 1)
        self.assertTrue((df["quantity"] != 0).all())


if __name__ == "__main__":
    unittest.main()
