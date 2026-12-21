"""Exploratory analysis: revenue trend, cohort retention and RFM.

Day 4 of CustomerPulse. Everything here is computed from the cleaned
table produced by customerpulse.data; revenue always excludes cancelled
lines and customer-level views use identified customers only.

    python -m customerpulse.eda                 # synthetic sample
    python -m customerpulse.eda data/online_retail_II.csv
    python -m customerpulse.eda --out-dir reports/eda --json

Charts are written as PNGs to the output directory. When the synthetic
sample is used, every chart title and the printed summary say so: sample
numbers demonstrate the method, they are not business results.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: charts are files, never a window
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .data import load_transactions  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "reports" / "eda"


def _completed(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[~df["is_cancelled"]].copy()


def monthly_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Revenue, orders, identified customers and AOV per calendar month."""
    done = _completed(df)
    done["month"] = done["invoice_date"].dt.to_period("M").dt.to_timestamp()
    out = (
        done.groupby("month")
        .agg(
            revenue=("revenue", "sum"),
            orders=("invoice", "nunique"),
            customers=("customer_id", "nunique"),
        )
        .reset_index()
    )
    out["revenue"] = out["revenue"].round(2)
    out["avg_order_value"] = (out["revenue"] / out["orders"]).round(2)
    return out


def cohort_retention(df: pd.DataFrame) -> pd.DataFrame:
    """Share of each first-purchase cohort still buying in later months.

    Returns one row per (cohort_month, period_index) with the cohort
    size, active customers that month and the retention rate. Period 0
    is the cohort's first month, so its rate is 1.0 by construction.
    """
    done = _completed(df)
    done = done.loc[done["customer_id"].notna()].copy()
    done["month"] = done["invoice_date"].dt.to_period("M")
    first = done.groupby("customer_id")["month"].min().rename("cohort_month")
    done = done.join(first, on="customer_id")
    done["period_index"] = (
        (done["month"].dt.year - done["cohort_month"].dt.year) * 12
        + (done["month"].dt.month - done["cohort_month"].dt.month)
    )
    sizes = first.value_counts().rename("cohort_size")
    active = (
        done.groupby(["cohort_month", "period_index"])["customer_id"]
        .nunique()
        .rename("active_customers")
        .reset_index()
    )
    active = active.join(sizes, on="cohort_month")
    active["retention_rate"] = (
        active["active_customers"] / active["cohort_size"]
    ).round(4)
    active["cohort_month"] = active["cohort_month"].dt.to_timestamp()
    return active.sort_values(["cohort_month", "period_index"]).reset_index(
        drop=True
    )


def _quintile_scores(values: pd.Series, higher_is_better: bool) -> pd.Series:
    """1-5 scores from percentile ranks; ties share a score.

    Rank-based scoring keeps working on small samples where fixed
    quintile cut points (pandas.qcut) would collapse on duplicate edges.
    """
    pct = values.rank(method="average", pct=True)
    if higher_is_better:
        scores = (pct * 5).apply(math.ceil)
    else:
        scores = ((1 - pct) * 5).apply(math.ceil)
    return scores.clip(1, 5).astype(int)


def _segment(row: pd.Series) -> str:
    r, f = row["r_score"], row["f_score"]
    if r >= 4 and f >= 4:
        return "Champions"
    if r <= 2 and f >= 3:
        return "At Risk"
    if r <= 2 and f <= 2:
        return "Hibernating"
    if r >= 4 and f <= 2:
        return "New / Promising"
    if f >= 4:
        return "Loyal"
    return "Regular"


def rfm_table(df: pd.DataFrame,
              snapshot: pd.Timestamp | None = None) -> pd.DataFrame:
    """Recency (days), frequency (orders) and monetary per customer.

    Recency is measured against the day after the last completed
    transaction in the data (or an explicit snapshot), never against
    "today", so rerunning old data gives the same answer.
    """
    done = _completed(df)
    done = done.loc[done["customer_id"].notna()].copy()
    if snapshot is None:
        snapshot = done["invoice_date"].max().normalize() + pd.Timedelta(days=1)
    rfm = (
        done.groupby("customer_id")
        .agg(
            last_purchase=("invoice_date", "max"),
            frequency=("invoice", "nunique"),
            monetary=("revenue", "sum"),
        )
        .reset_index()
    )
    rfm["recency_days"] = (snapshot - rfm["last_purchase"].dt.normalize()).dt.days
    rfm["monetary"] = rfm["monetary"].round(2)
    rfm["r_score"] = _quintile_scores(rfm["recency_days"], higher_is_better=False)
    rfm["f_score"] = _quintile_scores(rfm["frequency"], higher_is_better=True)
    rfm["m_score"] = _quintile_scores(rfm["monetary"], higher_is_better=True)
    rfm["rfm_score"] = (
        rfm["r_score"].astype(str)
        + rfm["f_score"].astype(str)
        + rfm["m_score"].astype(str)
    )
    rfm["segment"] = rfm.apply(_segment, axis=1)
    return rfm.sort_values(
        ["monetary", "customer_id"], ascending=[False, True]
    ).reset_index(drop=True)


def segment_summary(rfm: pd.DataFrame) -> pd.DataFrame:
    """Customers, revenue and revenue share per RFM segment."""
    out = (
        rfm.groupby("segment")
        .agg(customers=("customer_id", "nunique"), revenue=("monetary", "sum"))
        .reset_index()
    )
    total = out["revenue"].sum()
    out["revenue"] = out["revenue"].round(2)
    out["revenue_share_pct"] = (100 * out["revenue"] / total).round(2)
    return out.sort_values("revenue", ascending=False).reset_index(drop=True)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def chart_revenue_trend(monthly: pd.DataFrame, out_dir: Path,
                        label: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    months = monthly["month"].dt.strftime("%Y-%m")
    ax.bar(months, monthly["revenue"], color="#2563eb", alpha=0.85)
    ax.plot(months, monthly["revenue"], color="#111827", marker="o")
    for x, y in zip(months, monthly["revenue"]):
        ax.annotate(f"{y:,.0f}", (x, y), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=9)
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue (excl. cancellations)")
    ax.set_title(f"Monthly revenue{label}")
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out_dir / "revenue_trend.png")


def chart_cohort_retention(cohorts: pd.DataFrame, out_dir: Path,
                           label: str = "") -> Path:
    pivot = cohorts.pivot(index="cohort_month", columns="period_index",
                          values="retention_rate")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    image = ax.imshow(pivot.values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)),
                  [f"+{c} mo" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)),
                  [d.strftime("%Y-%m") for d in pivot.index])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot.values[i, j]
            if pd.notna(value):
                ax.text(j, i, f"{value:.0%}", ha="center", va="center",
                        color="white" if value > 0.55 else "#111827",
                        fontsize=9)
    ax.set_xlabel("Months since first purchase")
    ax.set_ylabel("Cohort (first purchase month)")
    ax.set_title(f"Cohort retention{label}")
    fig.colorbar(image, ax=ax, label="Retention rate")
    return _save(fig, out_dir / "cohort_retention.png")


def chart_rfm_segments(segments: pd.DataFrame, out_dir: Path,
                       label: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(segments["segment"], segments["revenue"], color="#0f766e",
            alpha=0.9)
    for y, (revenue, customers) in enumerate(
            zip(segments["revenue"], segments["customers"])):
        ax.annotate(f"{revenue:,.0f} ({customers} cust.)", (revenue, y),
                    textcoords="offset points", xytext=(6, 0),
                    va="center", fontsize=9)
    ax.set_xlabel("Revenue (identified customers, excl. cancellations)")
    ax.set_title(f"RFM segment revenue{label}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.invert_yaxis()
    return _save(fig, out_dir / "rfm_segments.png")


def run_eda(df: pd.DataFrame, out_dir: Path = DEFAULT_OUT_DIR,
            is_sample: bool = False) -> dict:
    """Compute all three views, write the charts, return a summary."""
    monthly = monthly_revenue(df)
    cohorts = cohort_retention(df)
    rfm = rfm_table(df)
    segments = segment_summary(rfm)
    label = " (synthetic sample)" if is_sample else ""
    charts = [
        chart_revenue_trend(monthly, out_dir, label),
        chart_cohort_retention(cohorts, out_dir, label),
        chart_rfm_segments(segments, out_dir, label),
    ]
    return {
        "is_sample": is_sample,
        "monthly_revenue": monthly,
        "cohort_retention": cohorts,
        "rfm": rfm,
        "segment_summary": segments,
        "charts": [str(p) for p in charts],
    }


def _records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?",
                        help="CSV/XLSX file (default: real data if present, "
                             "else synthetic sample)")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR),
                        help="directory for chart PNGs")
    parser.add_argument("--json", action="store_true",
                        help="print the full summary as JSON")
    args = parser.parse_args()

    df, report = load_transactions(args.path)
    result = run_eda(df, Path(args.out_dir), is_sample=report.is_sample)

    if args.json:
        print(json.dumps({
            "source": report.source,
            "is_sample": report.is_sample,
            "monthly_revenue": _records(result["monthly_revenue"]),
            "cohort_retention": _records(result["cohort_retention"]),
            "rfm": _records(result["rfm"]),
            "segment_summary": _records(result["segment_summary"]),
            "charts": result["charts"],
        }, indent=2))
        return

    label = "SYNTHETIC SAMPLE - not a business result" if report.is_sample \
        else f"source: {report.source}"
    print(f"# EDA ({label})\n")
    for name in ("monthly_revenue", "cohort_retention", "rfm",
                 "segment_summary"):
        print(f"## {name}\n")
        print(result[name].to_string(index=False))
        print()
    print("Charts written:")
    for chart in result["charts"]:
        print(f"  {chart}")


if __name__ == "__main__":
    main()
