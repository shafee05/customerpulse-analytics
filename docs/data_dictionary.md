# Data dictionary

Source schema: **UCI Online Retail II** (real transactions from a
UK-based online retailer, Dec 2009 - Dec 2011). The older Online Retail
column spellings (`InvoiceNo`, `UnitPrice`, `CustomerID`) are accepted
too, so either file can be dropped into `data/` unchanged.

`data/sample_transactions_synthetic.csv` is a small **synthetic** file
with the same schema, written by hand for this project so the pipeline
runs and is tested without a download. It deliberately contains one
exact duplicate, one zero-quantity line, one unparseable date, two
cancellations and one line with no customer, to exercise the cleaning
rules. No finding in this project is ever computed from the sample and
presented as a business result; sample runs are labelled as sample.

## Raw columns (as downloaded)

| Column | Type | Meaning |
|---|---|---|
| `Invoice` | string | Invoice number. A leading `C` marks a cancellation. |
| `StockCode` | string | Product code. |
| `Description` | string | Product name. |
| `Quantity` | integer | Units on this line; negative on returns. |
| `InvoiceDate` | timestamp | When the invoice was generated. |
| `Price` | float | Unit price in GBP. |
| `Customer ID` | integer, nullable | Customer identifier; missing for guest/unidentified sales. |
| `Country` | string | Customer's country. |

## Cleaned columns (`customerpulse.data.clean_transactions`)

| Column | Type | Meaning |
|---|---|---|
| `invoice` | string | Trimmed invoice number. |
| `stock_code` | string | Trimmed product code. |
| `description` | string | Trimmed product name. |
| `quantity` | int | Units; never zero in cleaned output. |
| `invoice_date` | datetime | Parsed timestamp. |
| `unit_price` | float | Unit price in GBP, never negative. |
| `customer_id` | string, nullable | Customer id as a plain integer string (`17850`, not `17850.0`); missing stays missing. |
| `country` | string | Trimmed country. |
| `is_cancelled` | bool | True when the invoice starts with `C` or quantity is negative. |
| `revenue` | float | `quantity * unit_price`, rounded to 2 decimals; negative on returns. |

## Cleaning rules (in order)

1. Headers are normalised to the canonical names above; a file missing
   any required column raises `ValueError` naming what is missing.
2. Strings are trimmed; dates and numbers are coerced, with failures
   becoming missing values rather than guesses.
3. Exact duplicate rows are dropped and counted.
4. Rows that cannot be interpreted are dropped and counted: missing
   invoice, unparseable date, missing or zero quantity, missing or
   negative unit price.
5. Cancellations/returns and lines with no customer are **kept and
   flagged**, because return rate needs the former and revenue KPIs
   need the latter; customer-level analysis filters explicitly.
6. Output is sorted by `invoice_date`, then `invoice`.

Every run returns a `CleaningReport` (rows in/out, duplicates dropped,
invalid rows dropped, cancelled lines, lines missing a customer, and
whether the source was the synthetic sample), so data loss is always
visible instead of silent.
