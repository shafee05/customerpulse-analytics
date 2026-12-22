"""Customer segmentation (K-Means) and churn-risk model (Day 5).

Two questions, answered with two different tools:

1. Segmentation -- K-Means over log-scaled, standardised RFM-style
   features. Clusters are *descriptive*: they group similar customers,
   they do not predict anything. Cluster labels are neutral
   (Segment 1 = highest average monetary value) and every segment is
   reported with its profile so a reader can name it from evidence,
   not from a flattering invented name.

2. Churn risk -- a logistic-regression classifier trained the honest
   way: features are computed only from transactions up to a cutoff,
   and the label is whether the customer bought again in the
   following ``horizon_days``. Nothing after the cutoff leaks into the
   features. Evaluation is a stratified hold-out with ROC-AUC,
   PR-AUC, precision/recall/F1 and a majority-class baseline, because
   accuracy alone is meaningless when most customers churn (or do
   not).

Limits, stated plainly: with too few customers, or too few of either
class, this module refuses to report model scores at all and says why
-- the bundled synthetic sample (5 identified customers) is exactly
that case. A score computed on five people would be theatre, not
analysis. Run it on the full UCI Online Retail II file for real
numbers.

    python -m customerpulse.models                 # synthetic sample
    python -m customerpulse.models data/online_retail_II.csv
    python -m customerpulse.models --clusters 5 --horizon-days 90
    python -m customerpulse.models --json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: charts are files, never a window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from .data import load_transactions  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "reports" / "models"

FEATURE_COLUMNS = [
    "recency_days",
    "frequency",
    "monetary",
    "avg_order_value",
    "tenure_days",
    "distinct_products",
    "cancelled_lines",
]
# Skewed money/count features are log-scaled before clustering/scaling
# so a few whale customers do not own every cluster centre.
LOG_FEATURES = ["frequency", "monetary", "avg_order_value",
                "distinct_products"]

MIN_CUSTOMERS_FOR_MODEL = 30
MIN_PER_CLASS = 5


def customer_features(df: pd.DataFrame,
                      snapshot: pd.Timestamp | None = None,
                      ) -> pd.DataFrame:
    """One feature row per identified customer, as of ``snapshot``.

    Only completed (non-cancelled) lines count towards recency,
    frequency and monetary value; cancelled lines are counted
    separately. Recency is measured against ``snapshot`` (default:
    the day after the last completed transaction), never "today", so
    rerunning old data gives the same answer.
    """
    done = df.loc[~df["is_cancelled"] & df["customer_id"].notna()].copy()
    if done.empty:
        return pd.DataFrame(columns=["customer_id"] + FEATURE_COLUMNS)
    if snapshot is None:
        snapshot = done["invoice_date"].max().normalize() + pd.Timedelta(days=1)
    cancelled = (
        df.loc[df["is_cancelled"] & df["customer_id"].notna()]
        .groupby("customer_id")
        .size()
        .rename("cancelled_lines")
    )
    features = (
        done.groupby("customer_id")
        .agg(
            first_purchase=("invoice_date", "min"),
            last_purchase=("invoice_date", "max"),
            frequency=("invoice", "nunique"),
            monetary=("revenue", "sum"),
            distinct_products=("stock_code", "nunique"),
        )
        .reset_index()
    )
    features["recency_days"] = (
        snapshot - features["last_purchase"].dt.normalize()
    ).dt.days
    features["tenure_days"] = (
        features["last_purchase"].dt.normalize()
        - features["first_purchase"].dt.normalize()
    ).dt.days
    features["avg_order_value"] = (
        features["monetary"] / features["frequency"]
    ).round(2)
    features["monetary"] = features["monetary"].round(2)
    features = features.join(cancelled, on="customer_id")
    features["cancelled_lines"] = (
        features["cancelled_lines"].fillna(0).astype(int)
    )
    return features[["customer_id"] + FEATURE_COLUMNS].sort_values(
        "customer_id"
    ).reset_index(drop=True)


def _scaled_matrix(features: pd.DataFrame) -> np.ndarray:
    matrix = features[FEATURE_COLUMNS].astype(float).copy()
    for col in LOG_FEATURES:
        matrix[col] = np.log1p(matrix[col].clip(lower=0))
    return StandardScaler().fit_transform(matrix)


def segment_customers(features: pd.DataFrame, n_clusters: int = 4,
                      random_state: int = 42) -> dict:
    """K-Means segmentation with a per-segment profile.

    ``n_clusters`` is capped at the number of customers. Segments are
    renumbered by average monetary value, highest first, so Segment 1
    always means the same thing across runs.
    """
    n = len(features)
    if n < 2:
        raise ValueError("need at least 2 identified customers to segment")
    k = max(1, min(n_clusters, n))
    matrix = _scaled_matrix(features)
    labels = KMeans(n_clusters=k, n_init=10,
                    random_state=random_state).fit_predict(matrix)

    assigned = features.copy()
    assigned["_cluster"] = labels
    profile = (
        assigned.groupby("_cluster")
        .agg(
            customers=("customer_id", "nunique"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            total_monetary=("monetary", "sum"),
        )
        .reset_index()
        .sort_values("avg_monetary", ascending=False)
        .reset_index(drop=True)
    )
    total = profile["total_monetary"].sum()
    profile["revenue_share_pct"] = (
        100 * profile["total_monetary"] / total
    ).round(2)
    for col in ("avg_recency_days", "avg_frequency", "avg_monetary",
                "total_monetary"):
        profile[col] = profile[col].round(2)
    profile["segment"] = [f"Segment {i + 1}" for i in range(len(profile))]
    name_by_cluster = dict(zip(profile["_cluster"], profile["segment"]))
    assigned["segment"] = assigned["_cluster"].map(name_by_cluster)
    profile = profile[["segment", "customers", "avg_recency_days",
                       "avg_frequency", "avg_monetary", "total_monetary",
                       "revenue_share_pct"]]

    silhouette = None
    if 2 <= k < n:
        silhouette = round(float(silhouette_score(matrix, labels)), 4)
    return {
        "n_customers": n,
        "n_clusters": k,
        "silhouette": silhouette,
        "assignments": assigned.drop(columns=["_cluster"]),
        "profile": profile,
    }


def build_churn_dataset(df: pd.DataFrame, horizon_days: int = 60,
                        cutoff: pd.Timestamp | None = None,
                        ) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Features up to ``cutoff``, label = no purchase in the horizon.

    Default cutoff is ``horizon_days`` before the last completed
    transaction, so the full horizon is observable. Customers whose
    first purchase is after the cutoff are excluded: they were not
    customers yet, and including them would leak the future.
    """
    done = df.loc[~df["is_cancelled"] & df["customer_id"].notna()]
    if cutoff is None:
        cutoff = done["invoice_date"].max().normalize() - pd.Timedelta(
            days=horizon_days
        )
    history = df.loc[df["invoice_date"] <= cutoff]
    features = customer_features(
        history, snapshot=cutoff + pd.Timedelta(days=1)
    )
    horizon_end = cutoff + pd.Timedelta(days=horizon_days)
    returned = set(
        done.loc[
            (done["invoice_date"] > cutoff)
            & (done["invoice_date"] <= horizon_end),
            "customer_id",
        ]
    )
    features["churned"] = (
        ~features["customer_id"].isin(returned)
    ).astype(int)
    return features, cutoff


def train_churn_model(dataset: pd.DataFrame,
                      random_state: int = 42) -> dict:
    """Logistic-regression churn model with hold-out evaluation.

    Returns ``status: insufficient_data`` (and no scores) when there
    are too few customers or too few of either class to evaluate
    honestly.
    """
    counts = dataset["churned"].value_counts().to_dict() \
        if "churned" in dataset else {}
    n = len(dataset)
    minority = min(counts.get(0, 0), counts.get(1, 0))
    if n < MIN_CUSTOMERS_FOR_MODEL or minority < MIN_PER_CLASS:
        return {
            "status": "insufficient_data",
            "n_customers": n,
            "class_counts": {str(k): int(v) for k, v in counts.items()},
            "reason": (
                f"need at least {MIN_CUSTOMERS_FOR_MODEL} customers and "
                f"{MIN_PER_CLASS} of each class to train and evaluate "
                f"honestly; got {n} customers, class counts {counts}. "
                "No model scores are reported."
            ),
        }

    x = dataset[FEATURE_COLUMNS].astype(float).copy()
    for col in LOG_FEATURES:
        x[col] = np.log1p(x[col].clip(lower=0))
    y = dataset["churned"].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=random_state, stratify=y
    )
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(max_iter=1000,
                                      class_weight="balanced")),
    ])
    model.fit(x_train, y_train)
    proba = model.predict_proba(x_test)[:, 1]
    predicted = (proba >= 0.5).astype(int)
    majority = max(y_test.mean(), 1 - y_test.mean())
    coefficients = {
        col: round(float(value), 4)
        for col, value in zip(
            FEATURE_COLUMNS, model.named_steps["logreg"].coef_[0]
        )
    }
    scored = dataset[["customer_id"]].copy()
    scored["churn_risk"] = model.predict_proba(x)[:, 1].round(4)
    scored = scored.sort_values(
        "churn_risk", ascending=False
    ).reset_index(drop=True)
    return {
        "status": "trained",
        "n_customers": n,
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "churn_rate": round(float(y.mean()), 4),
        "metrics": {
            "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
            "pr_auc": round(
                float(average_precision_score(y_test, proba)), 4
            ),
            "precision_at_0.5": round(
                float(precision_score(y_test, predicted,
                                      zero_division=0)), 4
            ),
            "recall_at_0.5": round(
                float(recall_score(y_test, predicted,
                                   zero_division=0)), 4
            ),
            "f1_at_0.5": round(
                float(f1_score(y_test, predicted, zero_division=0)), 4
            ),
            "majority_baseline_accuracy": round(float(majority), 4),
            "confusion_matrix": confusion_matrix(
                y_test, predicted, labels=[0, 1]
            ).tolist(),
        },
        "coefficients": coefficients,
        "risk_scores": scored,
    }


def chart_segments(assignments: pd.DataFrame, out_dir: Path,
                   label: str = "") -> Path:
    """Recency vs monetary scatter, coloured by segment."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for segment, group in assignments.groupby("segment"):
        ax.scatter(group["recency_days"], group["monetary"],
                   label=f"{segment} ({len(group)})", alpha=0.85, s=70)
    ax.set_yscale("symlog")
    ax.set_xlabel("Recency (days since last purchase)")
    ax.set_ylabel("Monetary value (symlog scale)")
    ax.set_title(f"K-Means customer segments{label}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "segments.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run_models(df: pd.DataFrame, out_dir: Path = DEFAULT_OUT_DIR,
               is_sample: bool = False, n_clusters: int = 4,
               horizon_days: int = 60) -> dict:
    """Segmentation + churn attempt; returns a JSON-friendly summary."""
    features = customer_features(df)
    segmentation = segment_customers(features, n_clusters=n_clusters)
    label = " (synthetic sample)" if is_sample else ""
    chart = chart_segments(segmentation["assignments"], out_dir, label)

    dataset, cutoff = build_churn_dataset(df, horizon_days=horizon_days)
    churn = train_churn_model(dataset)
    churn_summary = {k: v for k, v in churn.items()
                     if k != "risk_scores"}
    churn_summary["cutoff"] = str(cutoff.date())
    churn_summary["horizon_days"] = horizon_days
    if churn["status"] == "trained":
        churn_summary["top_risk"] = churn["risk_scores"].head(10).to_dict(
            "records"
        )
    return {
        "is_sample": is_sample,
        "n_customers": segmentation["n_customers"],
        "n_clusters": segmentation["n_clusters"],
        "silhouette": segmentation["silhouette"],
        "segment_profile": segmentation["profile"],
        "assignments": segmentation["assignments"],
        "churn": churn_summary,
        "charts": [str(chart)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?",
                        help="CSV/XLSX file (default: real data if "
                             "present, else synthetic sample)")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--clusters", type=int, default=4)
    parser.add_argument("--horizon-days", type=int, default=60)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    df, report = load_transactions(args.path)
    result = run_models(df, Path(args.out_dir), is_sample=report.is_sample,
                        n_clusters=args.clusters,
                        horizon_days=args.horizon_days)
    profile = result["segment_profile"]
    if args.json:
        print(json.dumps({
            "source": report.source,
            "is_sample": report.is_sample,
            "n_customers": result["n_customers"],
            "n_clusters": result["n_clusters"],
            "silhouette": result["silhouette"],
            "segment_profile": profile.to_dict("records"),
            "churn": result["churn"],
            "charts": result["charts"],
        }, indent=2))
        return

    label = "SYNTHETIC SAMPLE - not a business result" \
        if report.is_sample else f"source: {report.source}"
    print(f"# Segmentation + churn risk ({label})\n")
    print(f"Customers: {result['n_customers']}, "
          f"clusters: {result['n_clusters']}, "
          f"silhouette: {result['silhouette']}\n")
    print(profile.to_string(index=False))
    print("\n## Churn model\n")
    print(json.dumps(result["churn"], indent=2))
    print("\nCharts written:")
    for chart in result["charts"]:
        print(f"  {chart}")


if __name__ == "__main__":
    main()
