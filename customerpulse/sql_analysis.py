"""Run the SQL business questions (sql/business_questions.sql) with DuckDB.

The cleaned transactions table from customerpulse.data is registered as
the `transactions` view, then each named query in the .sql file is run in
order. Nothing is hard-coded here: edit the SQL, rerun, get new answers.

    python -m customerpulse.sql_analysis            # synthetic sample
    python -m customerpulse.sql_analysis data/online_retail_II.csv
    python -m customerpulse.sql_analysis --json     # machine-readable
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import duckdb
import pandas as pd

from .data import load_transactions

REPO_ROOT = Path(__file__).resolve().parent.parent
SQL_PATH = REPO_ROOT / "sql" / "business_questions.sql"
_NAME_MARKER = re.compile(r"^--\s*name:\s*(\S+)\s*$", re.MULTILINE)


def parse_queries(sql_text: str) -> list[tuple[str, str]]:
    """Split the .sql file into (name, query) pairs by `-- name:` markers."""
    parts = _NAME_MARKER.split(sql_text)
    # parts[0] is the file header; then alternating name, body, name, body.
    queries = []
    for name, body in zip(parts[1::2], parts[2::2]):
        # Drop comment lines; keep the single SELECT statement.
        lines = [ln for ln in body.splitlines()
                 if not ln.strip().startswith("--")]
        statement = "\n".join(lines).strip().rstrip(";")
        if statement:
            queries.append((name, statement))
    if not queries:
        raise ValueError("no named queries found in SQL file")
    return queries


def run_queries(df: pd.DataFrame,
                sql_path: Path = SQL_PATH) -> dict[str, pd.DataFrame]:
    """Run every named query against df; return {name: result_frame}."""
    queries = parse_queries(sql_path.read_text(encoding="utf-8"))
    con = duckdb.connect()
    try:
        con.register("transactions", df)
        return {name: con.execute(sql).fetchdf() for name, sql in queries}
    finally:
        con.close()


def _markdown_table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(frame.columns) + " |"
    divider = "| " + " | ".join("---" for _ in frame.columns) + " |"
    rows = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
            for row in frame.itertuples(index=False)]
    return "\n".join([header, divider, *rows])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?",
                        help="CSV/XLSX file (default: real data if present, "
                             "else synthetic sample)")
    parser.add_argument("--json", action="store_true",
                        help="print results as JSON instead of tables")
    args = parser.parse_args()

    df, report = load_transactions(args.path)
    results = run_queries(df)

    if args.json:
        payload = {
            "source": report.source,
            "is_sample": report.is_sample,
            "results": {name: json.loads(frame.to_json(orient="records",
                                                        date_format="iso"))
                        for name, frame in results.items()},
        }
        print(json.dumps(payload, indent=2))
        return

    label = "SYNTHETIC SAMPLE - not a business result" if report.is_sample \
        else f"source: {report.source}"
    print(f"# SQL business questions ({label})\n")
    for name, frame in results.items():
        print(f"## {name}\n")
        print(_markdown_table(frame))
        print()


if __name__ == "__main__":
    main()
