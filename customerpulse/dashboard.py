"""Pure data layer behind the Streamlit dashboard (app.py).

Day 6 of CustomerPulse. Everything the dashboard shows is computed
here with plain pandas -- no Streamlit imports -- so the numbers can
be unit-tested without a browser and the app file stays a thin view.
KPI definitions match the README (defined on Day 1, before analysis):
revenue excludes cancelled lines, customer rates use identified
customers only, and a rate with a zero denominator is None, never a
made-up 0%.
"""

from __future__ import annotations

import pandas as pd


def filter_transactions(df: pd.DataFrame,
                        countries: list[str] | None = None,
                        start=None, end=None) -> pd.DataFrame:
    """Apply the dashboard's country / date filters.

    `countries=None` means no country filter; an empty list means the
    user deselected everything and honestly gets an empty frame.
    Dates are inclusive whole days.
    """
    out = df
    if countries is not None:
        out = out.loc[out["country"].isin(countries)]
    if start is not None:
        out = out.loc[out["invoice_date"] >= pd.Timestamp(start)]
    if end is not None:
        # Inclusive: keep everything up to the end of that day.
        out = out.loc[out["invoice_date"]
                      < pd.Timestamp(end) + pd.Timedelta(days=1)]
    return out.reset_index(drop=True)


def compute_kpis(df: pd.DataFrame) -> dict:
    """Headline KPIs for a (possibly filtered) cleaned table."""
    done = df.loc[~df["is_cancelled"]]
    cancelled = df.loc[df["is_cancelled"]]
    revenue = round(float(done["revenue"].sum()), 2)
    orders = int(done["invoice"].nunique())
    identified = done.loc[done["customer_id"].notna()]
    customers = int(identified["customer_id"].nunique())
    orders_per_customer = identified.groupby("customer_id")["invoice"] \
        .nunique()
    repeat_customers = int((orders_per_customer >= 2).sum())
    return {
        "revenue": revenue,
        "orders": orders,
        "customers": customers,
        "avg_order_value": round(revenue / orders, 2) if orders else None,
        "repeat_customers": repeat_customers,
        "repeat_rate_pct": (
            round(100 * repeat_customers / customers, 2)
            if customers else None
        ),
        "cancelled_lines": int(len(cancelled)),
        "cancelled_value": round(float(-cancelled["revenue"].sum()), 2),
        "return_rate_pct": (
            round(100 * len(cancelled) / len(df), 2) if len(df) else None
        ),
        "lines": int(len(df)),
        "lines_missing_customer": int(df["customer_id"].isna().sum()),
    }


def top_products(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Top products by completed revenue, with share of total."""
    done = df.loc[~df["is_cancelled"]]
    out = (
        done.groupby(["stock_code", "description"], dropna=False)
        .agg(revenue=("revenue", "sum"), units=("quantity", "sum"),
             orders=("invoice", "nunique"))
        .reset_index()
        .sort_values("revenue", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )
    total = float(done["revenue"].sum())
    out["revenue"] = out["revenue"].round(2)
    out["revenue_share_pct"] = (
        (100 * out["revenue"] / total).round(2) if total else 0.0
    )
    return out


def revenue_by_country(df: pd.DataFrame) -> pd.DataFrame:
    """Completed revenue, orders and share per country."""
    done = df.loc[~df["is_cancelled"]]
    out = (
        done.groupby("country", dropna=False)
        .agg(revenue=("revenue", "sum"), orders=("invoice", "nunique"),
             customers=("customer_id", "nunique"))
        .reset_index()
        .sort_values("revenue", ascending=False)
        .reset_index(drop=True)
    )
    total = float(done["revenue"].sum())
    out["revenue"] = out["revenue"].round(2)
    out["revenue_share_pct"] = (
        (100 * out["revenue"] / total).round(2) if total else 0.0
    )
    return out
