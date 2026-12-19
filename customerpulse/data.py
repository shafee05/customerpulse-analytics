"""Loading and cleaning for CustomerPulse transaction data.

Accepts the UCI Online Retail II schema (and the older Online Retail
column spellings) and returns one canonical, typed table plus a report
of every row that was dropped and why. Cancellations/returns are kept
and flagged, because return rate is a KPI; only rows that cannot be
interpreted at all are dropped.

Run as a module to clean a file and print the report as JSON:

    python -m customerpulse                      # sample fallback
    python -m customerpulse path/to/file.csv
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PATH = REPO_ROOT / "data" / "sample_transactions_synthetic.csv"
# Real dataset locations, checked in order when no path is given.
REAL_CANDIDATES = (
    REPO_ROOT / "data" / "online_retail_II.csv",
    REPO_ROOT / "data" / "online_retail_II.xlsx",
)

# Raw header -> canonical name. Both UCI spellings are accepted so the
# full dataset can be dropped in unchanged.
COLUMN_ALIASES = {
    "invoice": "invoice",
    "invoiceno": "invoice",
    "stockcode": "stock_code",
    "description": "description",
    "quantity": "quantity",
    "invoicedate": "invoice_date",
    "price": "unit_price",
    "unitprice": "unit_price",
    "customer id": "customer_id",
    "customerid": "customer_id",
    "country": "country",
}
REQUIRED_COLUMNS = [
    "invoice",
    "stock_code",
    "description",
    "quantity",
    "invoice_date",
    "unit_price",
    "customer_id",
    "country",
]


@dataclass
class CleaningReport:
    source: str
    is_sample: bool
    rows_in: int
    rows_out: int
    duplicates_dropped: int
    invalid_rows_dropped: int
    cancelled_lines: int
    lines_missing_customer: int


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in COLUMN_ALIASES:
            rename[col] = COLUMN_ALIASES[key]
    df = df.rename(columns=rename)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    return df[REQUIRED_COLUMNS].copy()


def clean_transactions(df: pd.DataFrame, source: str = "dataframe",
                       is_sample: bool = False) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean a raw transaction frame; return (clean_df, report)."""
    rows_in = len(df)
    df = _normalise_columns(df)

    for col in ("invoice", "stock_code", "description", "country"):
        df[col] = df[col].astype("string").str.strip()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")
    # Customer ids arrive as floats (12345.0) when any are missing.
    customer = pd.to_numeric(df["customer_id"], errors="coerce")
    df["customer_id"] = customer.astype("Int64").astype("string")

    before = len(df)
    df = df.drop_duplicates()
    duplicates_dropped = before - len(df)

    usable = (
        df["invoice"].notna() & (df["invoice"] != "")
        & df["invoice_date"].notna()
        & df["quantity"].notna() & (df["quantity"] != 0)
        & df["unit_price"].notna() & (df["unit_price"] >= 0)
    )
    invalid_rows_dropped = int((~usable).sum())
    df = df.loc[usable].copy()

    df["quantity"] = df["quantity"].astype(int)
    df["is_cancelled"] = (
        df["invoice"].str.upper().str.startswith("C") | (df["quantity"] < 0)
    )
    df["revenue"] = (df["quantity"] * df["unit_price"]).round(2)
    df = df.sort_values(["invoice_date", "invoice"]).reset_index(drop=True)

    report = CleaningReport(
        source=source,
        is_sample=is_sample,
        rows_in=rows_in,
        rows_out=len(df),
        duplicates_dropped=int(duplicates_dropped),
        invalid_rows_dropped=invalid_rows_dropped,
        cancelled_lines=int(df["is_cancelled"].sum()),
        lines_missing_customer=int(df["customer_id"].isna().sum()),
    )
    return df, report


def resolve_source(path: str | Path | None = None) -> tuple[Path, bool]:
    """Pick the input file: explicit path, else real data, else sample."""
    if path is not None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(p)
        return p, p.resolve() == SAMPLE_PATH.resolve()
    for candidate in REAL_CANDIDATES:
        if candidate.exists():
            return candidate, False
    return SAMPLE_PATH, True


def load_transactions(path: str | Path | None = None) -> tuple[pd.DataFrame, CleaningReport]:
    """Load and clean transactions from CSV/XLSX, with sample fallback."""
    source, is_sample = resolve_source(path)
    if source.suffix.lower() in {".xlsx", ".xls"}:
        raw = pd.read_excel(source)
    else:
        raw = pd.read_csv(source, dtype=str, keep_default_na=False)
        raw = raw.replace("", pd.NA)
    return clean_transactions(raw, source=str(source.name), is_sample=is_sample)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", help="CSV/XLSX file (default: real data if present, else synthetic sample)")
    parser.add_argument("--out", help="optional path to write the cleaned CSV")
    args = parser.parse_args()
    df, report = load_transactions(args.path)
    if args.out:
        df.to_csv(args.out, index=False)
    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
