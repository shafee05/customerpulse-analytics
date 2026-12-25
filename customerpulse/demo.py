"""One-command end-to-end demo with cross-layer reconciliation.

Bonus day of CustomerPulse. Every earlier day shipped its own module
and CLI; this runs the whole stack in one pass -- cleaning, dashboard
KPIs, the SQL business questions, EDA/RFM, segmentation, churn and
the forecast baseline -- and then checks that the layers agree with
each other. Total revenue must be identical in the dashboard KPIs,
the SQL monthly trend, the EDA monthly table and the forecast series;
identified-customer revenue must match across RFM and the K-Means
segment profiles. If any layer drifts, the demo says so and exits
non-zero instead of printing a clean-looking summary.

    python -m customerpulse.demo            # synthetic sample
    python -m customerpulse.demo data/online_retail_II.csv
    python -m customerpulse.demo --json     # machine-readable

No charts are written and nothing is downloaded: the demo is a
read-only proof that the pipeline runs and reconciles.
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from .dashboard import compute_kpis
from .data import CleaningReport, load_transactions
from .eda import monthly_revenue, rfm_table, segment_summary
from .forecast import backtest, forecast_next, monthly_series
from .models import (
    build_churn_dataset,
    customer_features,
    segment_customers,
    train_churn_model,
)
from .sql_analysis import run_queries

TOLERANCE = 0.01  # one cent: layers round at slightly different points


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= TOLERANCE


def run_demo(df: pd.DataFrame, report: CleaningReport) -> dict:
    """Run every layer over a cleaned table; return a summary dict.

    ``reconciled`` is True only when every cross-layer check passes.
    Model refusals (churn below its minimums, no forecast winner on a
    short holdout) are reported as-is, never dressed up as results.
    """
    kpis = compute_kpis(df)

    sql_results = run_queries(df)
    sql_monthly = sql_results["monthly_revenue_trend"]
    sql_revenue = round(float(sql_monthly["revenue"].sum()), 2)
    sql_orders = int(sql_monthly["orders"].sum())

    eda_monthly = monthly_revenue(df)
    eda_revenue = round(float(eda_monthly["revenue"].sum()), 2)
    rfm = rfm_table(df)
    rfm_revenue = round(float(rfm["monetary"].sum()), 2)
    rfm_segments = segment_summary(rfm)

    features = customer_features(df)
    segmentation = segment_customers(features)
    profile = segmentation["profile"]
    segment_revenue = round(float(profile["total_monetary"].sum()), 2)

    churn_dataset, cutoff = build_churn_dataset(df)
    churn = train_churn_model(churn_dataset)
    churn_summary = {k: v for k, v in churn.items() if k != "risk_scores"}
    churn_summary["cutoff"] = str(cutoff.date())

    series = monthly_series(df)
    forecast_revenue = round(float(series["revenue"].sum()), 2)
    forecast_backtest = backtest(series)
    future = forecast_next(series, horizon=3)
    future_records = [
        {"month": row["month"].strftime("%Y-%m"),
         **{col: round(float(row[col]), 2)
            for col in future.columns if col != "month"}}
        for _, row in future.iterrows()
    ]

    identified_revenue = rfm_revenue
    unidentified_revenue = round(kpis["revenue"] - identified_revenue, 2)
    checks = {
        "dashboard_vs_sql_revenue": _close(kpis["revenue"], sql_revenue),
        "dashboard_vs_eda_revenue": _close(kpis["revenue"], eda_revenue),
        "dashboard_vs_forecast_revenue": _close(
            kpis["revenue"], forecast_revenue),
        "dashboard_vs_sql_orders": kpis["orders"] == sql_orders,
        "rfm_vs_segment_revenue": _close(rfm_revenue, segment_revenue),
        "identified_plus_unidentified_equals_total": _close(
            identified_revenue + unidentified_revenue, kpis["revenue"]),
        "unidentified_revenue_not_negative": unidentified_revenue >= -TOLERANCE,
    }

    return {
        "source": report.source,
        "is_sample": report.is_sample,
        "cleaning": {
            "rows_in": report.rows_in,
            "rows_out": report.rows_out,
            "duplicates_dropped": report.duplicates_dropped,
            "invalid_rows_dropped": report.invalid_rows_dropped,
            "cancelled_lines": report.cancelled_lines,
            "lines_missing_customer": report.lines_missing_customer,
        },
        "kpis": kpis,
        "sql_queries_run": sorted(sql_results),
        "revenue_by_layer": {
            "dashboard_kpis": kpis["revenue"],
            "sql_monthly_trend": sql_revenue,
            "eda_monthly": eda_revenue,
            "forecast_series": forecast_revenue,
            "rfm_identified_customers": rfm_revenue,
            "kmeans_segment_profiles": segment_revenue,
            "unidentified_customers": unidentified_revenue,
        },
        "rfm_segments": rfm_segments.to_dict("records"),
        "segmentation": {
            "n_customers": segmentation["n_customers"],
            "n_clusters": segmentation["n_clusters"],
            "silhouette": segmentation["silhouette"],
            "profile": profile.to_dict("records"),
        },
        "churn": churn_summary,
        "forecast": {
            "months_of_history": int(len(series)),
            "backtest": forecast_backtest,
            "next_3_months": future_records,
        },
        "checks": checks,
        "reconciled": all(checks.values()),
    }


def format_demo(result: dict) -> str:
    """Human-readable one-page summary of a run_demo result."""
    label = ("SYNTHETIC SAMPLE - not a business result"
             if result["is_sample"] else f"source: {result['source']}")
    clean = result["cleaning"]
    kpis = result["kpis"]
    layers = result["revenue_by_layer"]
    lines = [
        f"# CustomerPulse demo ({label})",
        "",
        f"Cleaning: {clean['rows_in']} rows in, {clean['rows_out']} out "
        f"({clean['duplicates_dropped']} duplicates + "
        f"{clean['invalid_rows_dropped']} invalid dropped, "
        f"{clean['cancelled_lines']} cancelled kept, "
        f"{clean['lines_missing_customer']} missing a customer).",
        f"KPIs: revenue {kpis['revenue']:.2f}, {kpis['orders']} orders, "
        f"{kpis['customers']} identified customers, AOV "
        f"{kpis['avg_order_value']}, repeat rate "
        f"{kpis['repeat_rate_pct']}%.",
        f"SQL: {len(result['sql_queries_run'])} business questions run.",
        "",
        "Revenue by layer (must agree):",
    ]
    for name, value in layers.items():
        lines.append(f"  {name}: {value:.2f}")
    seg = result["segmentation"]
    lines += [
        "",
        f"Segmentation: {seg['n_customers']} customers, "
        f"{seg['n_clusters']} clusters, silhouette {seg['silhouette']}.",
        f"Churn: {result['churn']['status']} "
        f"(cutoff {result['churn']['cutoff']}).",
        f"Forecast: {result['forecast']['months_of_history']} months of "
        f"history, backtest {result['forecast']['backtest']['status']}, "
        f"best method {result['forecast']['backtest']['best_method']}.",
        "",
        "Reconciliation checks:",
    ]
    for name, passed in result["checks"].items():
        lines.append(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    lines.append("")
    lines.append("RECONCILED" if result["reconciled"]
                 else "NOT RECONCILED - layers disagree, do not trust "
                      "the summary above")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?",
                        help="CSV/XLSX file (default: real data if "
                             "present, else synthetic sample)")
    parser.add_argument("--json", action="store_true",
                        help="print the full summary as JSON")
    args = parser.parse_args(argv)

    df, report = load_transactions(args.path)
    result = run_demo(df, report)
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(format_demo(result))
    return 0 if result["reconciled"] else 1


if __name__ == "__main__":
    sys.exit(main())
