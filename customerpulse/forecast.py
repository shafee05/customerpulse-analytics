"""Revenue forecast baseline with a time-based holdout.

Day 6 of CustomerPulse. Deliberately simple, defensible baselines --
last value (naive), trailing 3-month mean, linear trend and, when a
full year of history exists, seasonal naive (same month last year).
Every method is first scored on a holdout made of the most recent
months (train strictly before test, never shuffled), and only then
used to forecast the next months. A fancier model has to beat these
numbers before it earns its place.

Honesty rules, same as the churn model on Day 5: with too little
history the backtest refuses to crown a winner, methods that cannot
run (seasonal naive without 12 months) are omitted rather than
faked, and negative trend forecasts are clipped at zero and say so
through the numbers themselves. First/last months in a source file
may be partial months; that caveat travels with every result.

    python -m customerpulse.forecast            # synthetic sample
    python -m customerpulse.forecast data/online_retail_II.csv
    python -m customerpulse.forecast --horizon 6 --holdout 3 --json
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

from .data import load_transactions  # noqa: E402
from .eda import monthly_revenue  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "reports" / "forecast"

METHOD_LABELS = {
    "naive_last": "Naive (last month)",
    "mean_3m": "Trailing 3-month mean",
    "linear_trend": "Linear trend",
    "seasonal_naive": "Seasonal naive (same month last year)",
}


def monthly_series(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly revenue on a complete calendar: gaps become real zeros.

    A month with no completed sales is information, not a missing
    row -- dropping it would silently shorten every lag and trend.
    """
    monthly = monthly_revenue(df)
    if monthly.empty:
        return monthly.assign(month=pd.Series(dtype="datetime64[ns]"))
    full = pd.date_range(monthly["month"].min(), monthly["month"].max(),
                         freq="MS")
    out = monthly.set_index("month").reindex(full)
    out.index.name = "month"
    out = out.reset_index().rename(columns={"index": "month"})
    for col in ("revenue", "orders", "customers"):
        out[col] = out[col].fillna(0)
    out["orders"] = out["orders"].astype(int)
    out["customers"] = out["customers"].astype(int)
    out["revenue"] = out["revenue"].round(2)
    out["avg_order_value"] = (
        out["revenue"] / out["orders"].replace(0, np.nan)
    ).round(2)
    return out


def _forecast_values(values: np.ndarray, horizon: int) -> dict[str, np.ndarray]:
    """Forecast `horizon` steps from a 1-D monthly revenue array."""
    if len(values) == 0:
        raise ValueError("cannot forecast an empty series")
    if horizon < 1:
        raise ValueError("horizon must be at least 1 month")
    out: dict[str, np.ndarray] = {}
    out["naive_last"] = np.repeat(values[-1], horizon)
    out["mean_3m"] = np.repeat(values[-3:].mean(), horizon)
    if len(values) >= 2:
        x = np.arange(len(values), dtype=float)
        slope, intercept = np.polyfit(x, values, 1)
        future_x = np.arange(len(values), len(values) + horizon,
                              dtype=float)
        # Revenue cannot be negative; a falling trend floors at zero.
        out["linear_trend"] = np.clip(intercept + slope * future_x, 0, None)
    if len(values) >= 12:
        # Same month last year, cycling if horizon runs past a year.
        idx = [len(values) - 12 + (i % 12) for i in range(horizon)]
        out["seasonal_naive"] = values[idx]
    return {name: np.round(pred, 2) for name, pred in out.items()}


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    errors = predicted - actual
    nonzero = actual != 0
    return {
        "mae": round(float(np.mean(np.abs(errors))), 2),
        "rmse": round(float(np.sqrt(np.mean(errors ** 2))), 2),
        # MAPE is undefined at zero actuals; report null, not a lie.
        "mape_pct": (
            round(float(np.mean(np.abs(errors[nonzero] / actual[nonzero]))
                        * 100), 2)
            if nonzero.any() else None
        ),
        "bias": round(float(np.mean(errors)), 2),
    }


def default_holdout(n_months: int) -> int:
    """3 holdout months with a year+ of history, 1 with 4+, else 0."""
    if n_months >= 12:
        return 3
    if n_months >= 4:
        return 1
    return 0


def backtest(series: pd.DataFrame, holdout: int | None = None) -> dict:
    """Score every method on the most recent months, time-ordered.

    Returns status "insufficient_history" (and no scores) when the
    series is too short to hold anything out honestly.
    """
    values = series["revenue"].to_numpy(dtype=float)
    if holdout is None:
        holdout = default_holdout(len(values))
    if holdout < 1 or len(values) - holdout < 2:
        return {
            "status": "insufficient_history",
            "n_months": int(len(values)),
            "holdout_months": 0,
            "reason": (
                f"{len(values)} month(s) of history: need at least 4 "
                "months to hold out 1 and still train on 2+."
            ),
            "scores": {},
            "best_method": None,
        }
    train, actual = values[:-holdout], values[-holdout:]
    predictions = _forecast_values(train, holdout)
    scores = {name: _metrics(actual, pred)
              for name, pred in predictions.items()}
    # One held-out month can rank methods arithmetically, but calling
    # that a winner would be overclaiming; require 3+ to crown one.
    best = None
    if holdout >= 3:
        best = min(scores, key=lambda name: scores[name]["mae"])
    return {
        "status": "scored",
        "n_months": int(len(values)),
        "holdout_months": int(holdout),
        "train_end_month": series["month"].iloc[-holdout - 1]
        .strftime("%Y-%m"),
        "holdout_start_month": series["month"].iloc[-holdout]
        .strftime("%Y-%m"),
        "actual": [round(float(v), 2) for v in actual],
        "predictions": {name: [float(v) for v in pred]
                        for name, pred in predictions.items()},
        "scores": scores,
        "best_method": best,
        "note": (
            "Methods ranked on the holdout; no winner crowned below "
            "3 holdout months." if best is None else
            "Best method = lowest holdout MAE; still a baseline, "
            "re-check as new months land."
        ),
    }


def forecast_next(series: pd.DataFrame, horizon: int = 3) -> pd.DataFrame:
    """Next `horizon` months from every method, one column each."""
    values = series["revenue"].to_numpy(dtype=float)
    predictions = _forecast_values(values, horizon)
    months = pd.date_range(
        series["month"].max() + pd.offsets.MonthBegin(1),
        periods=horizon, freq="MS",
    )
    out = pd.DataFrame({"month": months})
    for name, pred in predictions.items():
        out[name] = pred
    return out


def chart_forecast(series: pd.DataFrame, future: pd.DataFrame,
                   out_dir: Path, label: str = "") -> Path:
    """Actual monthly revenue plus each method's next months."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(series["month"], series["revenue"], color="#111827",
            marker="o", label="Actual")
    # Anchor every forecast line at the last actual point so the
    # methods visibly diverge from the same place.
    anchor_month = series["month"].iloc[-1]
    anchor_value = series["revenue"].iloc[-1]
    for name in future.columns:
        if name == "month":
            continue
        months = pd.concat([pd.Series([anchor_month]), future["month"]],
                           ignore_index=True)
        values = [anchor_value, *future[name]]
        ax.plot(months, values, marker="s", linestyle="--",
                label=METHOD_LABELS.get(name, name))
    ax.axvline(anchor_month, color="#9ca3af", linestyle=":", linewidth=1)
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue (excl. cancellations)")
    ax.set_title(f"Revenue forecast baseline{label}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.autofmt_xdate(rotation=30)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "forecast.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run_forecast(df: pd.DataFrame, out_dir: Path = DEFAULT_OUT_DIR,
                 is_sample: bool = False, horizon: int = 3,
                 holdout: int | None = None) -> dict:
    """Series + backtest + next-months forecast + chart."""
    series = monthly_series(df)
    if series.empty:
        raise ValueError("no completed transactions to forecast from")
    result_backtest = backtest(series, holdout=holdout)
    future = forecast_next(series, horizon=horizon)
    label = " (synthetic sample)" if is_sample else ""
    chart = chart_forecast(series, future, out_dir, label)
    return {
        "is_sample": is_sample,
        "series": series,
        "backtest": result_backtest,
        "forecast": future,
        "charts": [str(chart)],
        "caveat": (
            "First/last months in the source may be partial. "
            "Baselines only: no promotions, price, stock or "
            "seasonality beyond the seasonal-naive lag."
        ),
    }


def _records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?",
                        help="CSV/XLSX file (default: real data if "
                             "present, else synthetic sample)")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--horizon", type=int, default=3,
                        help="months to forecast (default 3)")
    parser.add_argument("--holdout", type=int, default=None,
                        help="holdout months (default: adaptive)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    df, report = load_transactions(args.path)
    result = run_forecast(df, Path(args.out_dir),
                          is_sample=report.is_sample,
                          horizon=args.horizon, holdout=args.holdout)
    if args.json:
        print(json.dumps({
            "source": report.source,
            "is_sample": report.is_sample,
            "series": _records(result["series"]),
            "backtest": result["backtest"],
            "forecast": _records(result["forecast"]),
            "caveat": result["caveat"],
            "charts": result["charts"],
        }, indent=2))
        return

    label = "SYNTHETIC SAMPLE - not a business result" \
        if report.is_sample else f"source: {report.source}"
    print(f"# Revenue forecast baseline ({label})\n")
    series = result["series"].copy()
    series["month"] = series["month"].dt.strftime("%Y-%m")
    print(series.to_string(index=False))
    print("\n## Backtest (time-based holdout)\n")
    print(json.dumps(result["backtest"], indent=2))
    print("\n## Next months by method\n")
    future = result["forecast"].copy()
    future["month"] = future["month"].dt.strftime("%Y-%m")
    print(future.to_string(index=False))
    print(f"\n{result['caveat']}")
    print("\nCharts written:")
    for chart in result["charts"]:
        print(f"  {chart}")


if __name__ == "__main__":
    main()
