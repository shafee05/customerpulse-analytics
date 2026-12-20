# CustomerPulse Analytics

**Which customers drive revenue, who is drifting away, and what should the business do next?**

An end-to-end data analytics and data science project by **Mohammad Shafee**, built in public over seven days. It takes raw e-commerce transactions and turns them into checked KPIs, customer segments, a churn-risk model and a dashboard a business team can act on.

## Business questions

1. How is revenue trending, and how much of it comes from repeat customers?
2. Which products and countries drive sales, and where do returns hurt most?
3. How well do new customers retain month over month (cohort retention)?
4. Which customer segments matter most (RFM + clustering), and who is at risk of churning?
5. What is a defensible baseline forecast for next-period revenue?

## KPIs (defined before analysis, not after)

- **Revenue**: sum of quantity x unit price for completed, non-cancelled lines.
- **Repeat customer rate**: customers with 2+ orders / all identified customers.
- **Average order value**: revenue / distinct invoices.
- **Return rate**: cancelled/returned lines / all lines.
- **Cohort retention**: share of a first-purchase cohort still buying in each later month.
- **RFM segments**: recency, frequency and monetary quintiles per customer.

## Data

Primary dataset: **UCI Online Retail II**, real transactions from a UK-based online retailer (2009-2011). The pipeline also ships with a small, clearly labelled sample file with the same schema, so the project runs end to end without any download, and accepts the full dataset unchanged when it is present.

No results are claimed in this README until they have been produced by a real run and verified. Findings, charts and model scores are added day by day as they are computed.

## Build plan (7 days)

- [x] Day 1: project framing, KPI definitions, roadmap (this README)
- [x] Day 2: data loading and cleaning pipeline, data dictionary, tests
- [x] Day 3: SQL business-question set with verified answers
- [ ] Day 4: exploratory analysis, cohort retention and RFM charts
- [ ] Day 5: customer segmentation and churn-risk model with honest evaluation
- [ ] Day 6: interactive dashboard and revenue forecast baseline
- [ ] Day 7: findings, recommendations, licence, final verification

## Running the pipeline (Day 2)

```bash
pip install -r requirements.txt
python -m customerpulse            # synthetic sample fallback
python -m customerpulse data/online_retail_II.csv --out data/cleaned.csv
python -m pytest                   # or: python -m unittest discover -s tests
```

The loader accepts the UCI Online Retail II schema (and the older
Online Retail spellings), normalises headers, trims strings, parses
dates/numbers, drops and counts exact duplicates and uninterpretable
rows, and keeps cancellations and customer-less lines flagged rather
than deleting them silently. Every run prints a cleaning report so
data loss is visible. Column definitions and cleaning rules:
[docs/data_dictionary.md](docs/data_dictionary.md).

Verified sample run (synthetic sample only, not a business result):
20 rows in, 17 out, 1 duplicate dropped, 2 invalid rows dropped,
2 cancelled lines kept, 1 line missing a customer. All 6 tests pass.

## SQL business questions (Day 3)

Eight DuckDB queries in [sql/business_questions.sql](sql/business_questions.sql),
run against the cleaned table by `customerpulse/sql_analysis.py` — the SQL
file is the source of truth, the Python only registers the table and prints
each named result:

```bash
python -m customerpulse.sql_analysis            # synthetic sample
python -m customerpulse.sql_analysis data/online_retail_II.csv
python -m customerpulse.sql_analysis --json     # machine-readable
```

Questions covered: monthly revenue/AOV trend, top products and revenue
concentration, revenue by country, cancellation cost and return rate,
repeat vs one-time customers, top customers with cumulative revenue share,
new vs returning revenue by month, and basket profile. Revenue always
excludes cancelled lines; customer-level queries use identified customers
only and say so.

Verified sample run (synthetic sample only, not a business result):
13 orders, total revenue 324.24 across 2010-12 to 2011-03, top product
85123A at 122.40 (37.75%), top country United Kingdom at 138.18 (42.62%),
2 cancelled lines worth 28.05, all 5 identified customers repeat buyers
(310.68; the remaining 13.56 has no customer id), average order value
24.94, median 22.00. Product, country and monthly totals reconcile to the
same 324.24. All 14 tests pass (6 pipeline + 8 SQL).

## Stack

Python, pandas, SQL (DuckDB), scikit-learn, Streamlit, pytest.

## Author

Mohammad Shafee — Gen AI Engineer and Data Scientist, Hyderabad, India.
GitHub: [@shafee05](https://github.com/shafee05)
