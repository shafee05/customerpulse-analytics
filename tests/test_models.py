"""Tests for segmentation + churn model. Run: python -m pytest
(or python -m unittest discover -s tests).

The larger fixtures are deterministic synthetic customers built in
this file, labelled as such: they verify the method, they are not
business results.
"""

import unittest

import pandas as pd

from customerpulse.data import clean_transactions, load_transactions
from customerpulse.models import (
    build_churn_dataset,
    customer_features,
    segment_customers,
    train_churn_model,
)


def raw(rows):
    return pd.DataFrame(rows, columns=[
        "Invoice", "StockCode", "Description", "Quantity",
        "InvoiceDate", "Price", "Customer ID", "Country",
    ])


def synthetic_customers(n_active=30, n_churned=30):
    """Active customers keep buying into June; churned stop in Feb.

    Last transaction 2011-06-30, so with a 60-day horizon the cutoff
    is 2011-05-01: features see Jan-Apr, labels see May-Jun.
    """
    rows = []
    invoice = 200000

    def add(customer, date, price):
        nonlocal invoice
        invoice += 1
        rows.append([str(invoice), "A1", "MUG", 1, f"{date} 10:00",
                     price, customer, "France"])

    for i in range(n_active):
        customer = 1000 + i
        for date in ("2011-01-10", "2011-02-10", "2011-03-10",
                     "2011-04-25", "2011-06-15"):
            add(customer, date, 20.0 + i)
    for i in range(n_churned):
        customer = 2000 + i
        for date in ("2011-01-05", "2011-02-05"):
            add(customer, date, 8.0 + i * 0.1)
    # One customer first appears after the cutoff: must be excluded
    # from the churn dataset (they were not a customer yet).
    add(9999, "2011-06-30", 50.0)
    df, _ = clean_transactions(raw(rows))
    return df


class CustomerFeaturesTest(unittest.TestCase):
    def test_features_exclude_cancellations_and_anonymous(self):
        df, _ = clean_transactions(raw([
            ["100001", "A1", "MUG", 2, "2011-01-05 10:00", 5.0, 1,
             "France"],
            ["100002", "B1", "CUP", 1, "2011-01-15 10:00", 10.0, 1,
             "France"],
            ["C100003", "A1", "MUG", -1, "2011-01-16 10:00", 5.0, 1,
             "France"],
            ["100004", "A1", "MUG", 1, "2011-01-20 10:00", 5.0, None,
             "France"],
        ]))
        features = customer_features(df)
        self.assertEqual(list(features["customer_id"]), ["1"])
        row = features.iloc[0]
        self.assertEqual(row["frequency"], 2)
        self.assertEqual(row["monetary"], 20.0)
        self.assertEqual(row["avg_order_value"], 10.0)
        self.assertEqual(row["distinct_products"], 2)
        self.assertEqual(row["cancelled_lines"], 1)
        # Snapshot = day after last completed purchase (2011-01-16):
        # last purchase 2011-01-15 -> recency 1 day, tenure 10 days.
        self.assertEqual(row["recency_days"], 1)
        self.assertEqual(row["tenure_days"], 10)


class SegmentationTest(unittest.TestCase):
    def test_segments_cover_every_customer_and_reconcile(self):
        df = synthetic_customers()
        features = customer_features(df)
        result = segment_customers(features, n_clusters=3)
        profile = result["profile"]
        self.assertEqual(profile["customers"].sum(), len(features))
        self.assertAlmostEqual(
            profile["total_monetary"].sum(),
            features["monetary"].sum(), places=2,
        )
        self.assertAlmostEqual(
            profile["revenue_share_pct"].sum(), 100.0, delta=0.1
        )
        # Segment 1 is defined as highest average monetary value.
        self.assertEqual(
            list(profile["avg_monetary"]),
            sorted(profile["avg_monetary"], reverse=True),
        )
        self.assertIsNotNone(result["silhouette"])
        self.assertGreaterEqual(result["silhouette"], -1.0)
        self.assertLessEqual(result["silhouette"], 1.0)
        self.assertEqual(len(result["assignments"]), len(features))

    def test_cluster_count_capped_at_customer_count(self):
        df, _ = load_transactions()  # synthetic sample: 5 customers
        features = customer_features(df)
        result = segment_customers(features, n_clusters=10)
        self.assertEqual(result["n_clusters"], len(features))
        self.assertIsNone(result["silhouette"])  # k == n: undefined


class ChurnDatasetTest(unittest.TestCase):
    def test_no_leakage_and_labels(self):
        df = synthetic_customers()
        dataset, cutoff = build_churn_dataset(df, horizon_days=60)
        self.assertEqual(str(cutoff.date()), "2011-05-01")
        # Post-cutoff newcomer excluded; 30 active + 30 churned remain.
        self.assertEqual(len(dataset), 60)
        self.assertNotIn("9999", set(dataset["customer_id"]))
        active = dataset[dataset["customer_id"].str.startswith("1")]
        churned = dataset[dataset["customer_id"].str.startswith("2")]
        self.assertEqual(active["churned"].sum(), 0)
        self.assertEqual(churned["churned"].sum(), 30)
        # Features stop at the cutoff: active customers show 4 orders
        # (Jan-Apr), not 5 -- the June order is label, not feature.
        self.assertTrue((active["frequency"] == 4).all())


class ChurnModelTest(unittest.TestCase):
    def test_model_trains_and_beats_chance_on_synthetic(self):
        df = synthetic_customers()
        dataset, _ = build_churn_dataset(df, horizon_days=60)
        result = train_churn_model(dataset)
        self.assertEqual(result["status"], "trained")
        self.assertEqual(result["n_train"] + result["n_test"], 60)
        self.assertEqual(result["churn_rate"], 0.5)
        metrics = result["metrics"]
        # Recency separates the synthetic groups almost perfectly;
        # demand a strong but not exact score.
        self.assertGreater(metrics["roc_auc"], 0.9)
        self.assertGreater(metrics["pr_auc"], 0.9)
        confusion = metrics["confusion_matrix"]
        self.assertEqual(sum(sum(r) for r in confusion), result["n_test"])
        # Higher recency must push risk up, not down.
        self.assertGreater(result["coefficients"]["recency_days"], 0)
        scores = result["risk_scores"]
        self.assertEqual(len(scores), 60)
        self.assertTrue(scores["churn_risk"].between(0, 1).all())

    def test_tiny_sample_refuses_to_report_scores(self):
        df, _ = load_transactions()  # synthetic sample: 5 customers
        dataset, _ = build_churn_dataset(df, horizon_days=60)
        result = train_churn_model(dataset)
        self.assertEqual(result["status"], "insufficient_data")
        self.assertNotIn("metrics", result)
        self.assertIn("No model scores", result["reason"])


if __name__ == "__main__":
    unittest.main()
