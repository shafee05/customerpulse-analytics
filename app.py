"""CustomerPulse dashboard (Day 6).

    pip install -r requirements.txt
    streamlit run app.py

Reads the real UCI Online Retail II file from data/ when present and
falls back to the clearly labelled synthetic sample otherwise -- the
banner at the top always says which one is on screen. All numbers
come from the tested customerpulse modules; this file is only a view.
"""

from dataclasses import asdict

import pandas as pd
import streamlit as st

from customerpulse.dashboard import (
    compute_kpis,
    filter_transactions,
    revenue_by_country,
    top_products,
)
from customerpulse.data import load_transactions
from customerpulse.eda import cohort_retention, monthly_revenue, rfm_table
from customerpulse.eda import segment_summary
from customerpulse.forecast import (
    METHOD_LABELS,
    backtest,
    forecast_next,
    monthly_series,
)

st.set_page_config(page_title="CustomerPulse Analytics", layout="wide")


@st.cache_data(show_spinner=False)
def load():
    return load_transactions()


df, report = load()

st.title("CustomerPulse Analytics")
st.caption(
    "Which customers drive revenue, who is drifting away, and what "
    "should the business do next?"
)
if report.is_sample:
    st.warning(
        "Synthetic sample data — every number below demonstrates the "
        "method, it is not a business result. Drop the real UCI "
        "Online Retail II file into data/ and restart to analyse it."
    )
else:
    st.info(f"Source: {report.source}")

# --- Filters -------------------------------------------------------
countries = sorted(df["country"].dropna().unique())
with st.sidebar:
    st.header("Filters")
    selected = st.multiselect("Country", countries, default=countries)
    min_day = df["invoice_date"].min().date()
    max_day = df["invoice_date"].max().date()
    picked = st.date_input("Date range", value=(min_day, max_day),
                           min_value=min_day, max_value=max_day)
    horizon = st.slider("Forecast horizon (months)", 1, 6, 3)

if isinstance(picked, (tuple, list)) and len(picked) == 2:
    start, end = picked
else:  # mid-edit, one date picked so far
    start = end = picked[0] if isinstance(picked, (tuple, list)) else picked

view = filter_transactions(df, countries=selected, start=start, end=end)
if view.empty or not (~view["is_cancelled"]).any():
    st.error("No completed transactions match these filters.")
    st.stop()

# --- KPI row -------------------------------------------------------
kpis = compute_kpis(view)
cols = st.columns(5)
cols[0].metric("Revenue", f"{kpis['revenue']:,.2f}")
cols[1].metric("Orders", f"{kpis['orders']:,}")
cols[2].metric("Customers", f"{kpis['customers']:,}")
cols[3].metric(
    "Avg order value",
    f"{kpis['avg_order_value']:,.2f}"
    if kpis["avg_order_value"] is not None else "—",
)
cols[4].metric(
    "Repeat rate",
    f"{kpis['repeat_rate_pct']:.1f}%"
    if kpis["repeat_rate_pct"] is not None else "—",
)
st.caption(
    f"{kpis['cancelled_lines']} cancelled lines "
    f"({kpis['cancelled_value']:,.2f} returned, "
    f"{kpis['return_rate_pct']}% of lines) · "
    f"{kpis['lines_missing_customer']} lines without a customer id. "
    "Revenue excludes cancellations."
)

overview, customers_tab, forecast_tab, quality_tab = st.tabs(
    ["Overview", "Customers", "Forecast", "Data quality"]
)

with overview:
    monthly = monthly_revenue(view)
    st.subheader("Monthly revenue")
    st.bar_chart(monthly.set_index("month")["revenue"])
    st.dataframe(
        monthly.assign(month=monthly["month"].dt.strftime("%Y-%m")),
        use_container_width=True, hide_index=True,
    )
    left, right = st.columns(2)
    with left:
        st.subheader("Top products")
        st.dataframe(top_products(view), use_container_width=True,
                     hide_index=True)
    with right:
        st.subheader("Revenue by country")
        st.dataframe(revenue_by_country(view), use_container_width=True,
                     hide_index=True)

with customers_tab:
    identified = view.loc[view["customer_id"].notna()
                          & ~view["is_cancelled"]]
    if identified.empty:
        st.info("No identified customers in this filter selection.")
    else:
        rfm = rfm_table(view)
        st.subheader("RFM segments")
        st.bar_chart(segment_summary(rfm).set_index("segment")["revenue"])
        st.dataframe(segment_summary(rfm), use_container_width=True,
                     hide_index=True)
        st.subheader("Customers by monetary value")
        st.dataframe(rfm, use_container_width=True, hide_index=True)
        st.subheader("Cohort retention")
        cohorts = cohort_retention(view)
        if cohorts.empty:
            st.info("Not enough history for cohorts in this selection.")
        else:
            pivot = cohorts.pivot(index="cohort_month",
                                  columns="period_index",
                                  values="retention_rate")
            pivot.index = pivot.index.strftime("%Y-%m")
            st.dataframe(pivot.style.format("{:.0%}", na_rep="—"),
                         use_container_width=True)

with forecast_tab:
    series = monthly_series(view)
    result = backtest(series)
    future = forecast_next(series, horizon=horizon)
    st.subheader("Revenue forecast baseline")
    chart = pd.concat([
        series[["month", "revenue"]].rename(columns={"revenue": "Actual"}),
        future.rename(columns=METHOD_LABELS),
    ], ignore_index=True).set_index("month")
    st.line_chart(chart)
    st.dataframe(
        future.assign(month=future["month"].dt.strftime("%Y-%m"))
        .rename(columns=METHOD_LABELS),
        use_container_width=True, hide_index=True,
    )
    st.subheader("Backtest — time-based holdout")
    if result["status"] != "scored":
        st.info(result["reason"])
    else:
        scores = pd.DataFrame(result["scores"]).T
        scores.index = [METHOD_LABELS.get(name, name)
                        for name in scores.index]
        st.dataframe(scores, use_container_width=True)
        st.caption(
            f"Trained up to {result['train_end_month']}, scored on "
            f"{result['holdout_months']} held-out month(s) from "
            f"{result['holdout_start_month']}. {result['note']}"
        )
    st.caption(
        "Baselines only: no promotions, price, stock or seasonality "
        "beyond the seasonal-naive lag. First/last months in the "
        "source may be partial. Filters above change the series "
        "being forecast."
    )

with quality_tab:
    st.subheader("Cleaning report (full source, before filters)")
    st.json(asdict(report))
    st.subheader("Cleaned transactions (filtered)")
    st.dataframe(view, use_container_width=True, hide_index=True)
