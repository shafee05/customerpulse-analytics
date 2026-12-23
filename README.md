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
- [x] Day 4: exploratory analysis, cohort retention and RFM charts
- [x] Day 5: customer segmentation and churn-risk model with honest evaluation
- [x] Day 6: interactive dashboard and revenue forecast baseline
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

## EDA, cohort retention and RFM (Day 4)

`customerpulse/eda.py` computes three views from the cleaned table and
writes them as charts to `reports/eda/`:

```bash
python -m customerpulse.eda            # synthetic sample
python -m customerpulse.eda data/online_retail_II.csv
python -m customerpulse.eda --json     # machine-readable tables
```

- **Monthly revenue trend** — revenue, orders, identified customers and
  average order value per month, cancellations excluded.
- **Cohort retention** — customers grouped by first-purchase month; each
  cell is the share of that cohort buying again that many months later.
- **RFM segments** — recency (days since last purchase, measured against
  the day after the last transaction in the data, never "today"),
  frequency (distinct orders) and monetary value per identified
  customer, scored 1-5 by percentile rank (ties share a score, so small
  samples do not collapse) and mapped to rule-based segments:
  Champions, Loyal, New / Promising, Regular, At Risk, Hibernating.

![Monthly revenue, synthetic sample](reports/eda/revenue_trend.png)

![Cohort retention, synthetic sample](reports/eda/cohort_retention.png)

![RFM segment revenue, synthetic sample](reports/eda/rfm_segments.png)

Verified sample run (synthetic sample only, not a business result):
monthly revenue 167.98 / 33.92 / 15.30 / 107.04 for 2010-12 to 2011-03,
reconciling to the same 324.24 total as the Day 3 SQL run. The 2010-12
cohort (3 customers) shows 33% retention at +1, +2 and +3 months. RFM
covers the 5 identified customers (310.68 identified revenue): 1 Champion
at 117.30 (37.76%), 2 Hibernating at 74.60 (24.01%), 1 At Risk at 72.94
(23.48%) and 1 Regular at 45.84 (14.75%). All 21 tests pass
(6 pipeline + 8 SQL + 7 EDA). These numbers only prove the method runs;
real findings wait for the full UCI dataset.

## Segmentation and churn risk (Day 5)

`customerpulse/models.py` builds one feature row per identified
customer (recency, frequency, monetary value, average order value,
tenure, distinct products, cancelled lines) and answers two different
questions with two different tools:

```bash
python -m customerpulse.models            # synthetic sample
python -m customerpulse.models data/online_retail_II.csv
python -m customerpulse.models --clusters 5 --horizon-days 90 --json
```

- **Segmentation** — K-Means over log-scaled, standardised features.
  Clusters are descriptive, not predictive. Segments are numbered by
  average monetary value (Segment 1 = highest) and reported with a
  profile (customers, average recency/frequency/monetary, revenue
  share) plus a silhouette score, so segments are named from evidence
  rather than given flattering invented names.
- **Churn risk** — logistic regression trained without leakage:
  features use only transactions up to a cutoff, the label is whether
  the customer bought again in the following horizon (default 60
  days), and customers who first appear after the cutoff are
  excluded. Evaluation is a stratified hold-out reporting ROC-AUC,
  PR-AUC, precision/recall/F1 at 0.5, the confusion matrix and a
  majority-class baseline, with feature coefficients for direction.

![K-Means segments, synthetic sample](reports/models/segments.png)

Verified sample run (synthetic sample only, not a business result):
5 identified customers form 4 clusters with silhouette 0.0182 — near
zero, i.e. no real cluster structure, which is exactly what five
people should produce. Segment profiles still reconcile to the
310.68 identified revenue from Days 3-4 (Segment 1: 1 customer,
117.30, 37.76%; Segment 4: 1 customer, 22.92, 7.38%). The churn model
**refuses to report scores** on the sample: at the 2011-01-14 cutoff
only 4 customers are eligible (2 churned, 2 returned), below the
minimum of 30 customers and 5 per class required to train and
evaluate honestly. The training/evaluation path is verified instead
on a deterministic 60-customer synthetic fixture in the tests, where
it must clear ROC-AUC and PR-AUC above 0.9 and learn that higher
recency raises churn risk. All 27 tests pass (6 pipeline + 8 SQL +
7 EDA + 6 models). Real segment and churn numbers wait for the full
UCI dataset; nothing here is a business finding.

Known limits: K-Means assumes roughly spherical clusters and the
choice of k is a judgement call (try `--clusters` and compare
silhouette); churn here means "no purchase in the horizon", which
suits repeat-purchase retail but is not a subscription cancellation;
logistic regression is a transparent baseline, not the last word.


## Dashboard and forecast baseline (Day 6)

```bash
streamlit run app.py                    # dashboard (sample or real data)
python -m customerpulse.forecast        # forecast baseline, synthetic sample
python -m customerpulse.forecast data/online_retail_II.csv --horizon 6 --json
```

The Streamlit dashboard (`app.py`) is a thin view over tested code:
country/date filters and a forecast-horizon slider drive KPI cards
(revenue, orders, customers, average order value, repeat rate) and
four tabs — Overview (monthly revenue, top products, revenue by
country), Customers (RFM segments, cohort retention), Forecast
(backtest scores and next months by method) and Data quality (the
cleaning report). A banner always states whether the synthetic
sample or the real file is on screen, and every filter recomputes
from the same `customerpulse` functions the tests cover
(`customerpulse/dashboard.py` holds the KPI/filter logic with no
Streamlit imports, so it is unit-tested without a browser).

`customerpulse/forecast.py` sets the bar any fancier model must
beat: naive (last month), trailing 3-month mean, linear trend
(floored at zero) and seasonal naive (same month last year, only
with 12+ months of history). Methods are scored first on a
time-based holdout — train strictly before test, never shuffled —
and only then forecast the next months. Gap months are real zeros,
not dropped rows, and no winner is crowned on fewer than 3 holdout
months.

![Revenue forecast baseline, synthetic sample](reports/forecast/forecast.png)

Verified sample run (synthetic sample only, not a business result):
the 4-month series reconciles to the Day 3 total of 324.24. Holding
out 2011-03 (actual 107.04), the trailing 3-month mean predicts
72.40 (MAE 34.64), naive predicts 15.30 (MAE 91.74) and the linear
trend floors at 0.00 (MAE 107.04) — with one held-out month that
ranking is reported but no winner is claimed. Next 3 months by
method: naive 107.04 flat, 3-month mean 52.09 flat, trend
30.70 / 10.56 / 0.00. That disagreement is the honest headline:
four volatile months cannot pin down a forecast, which is exactly
why the baselines and the holdout exist before any real model.
Dashboard verified headless with Streamlit's AppTest (no
exceptions; KPI cards 324.24 revenue, 13 orders, 5 customers,
24.94 AOV, 100.0% repeat rate). All 40 tests pass (6 pipeline +
8 SQL + 7 EDA + 6 models + 9 forecast + 4 dashboard).

Known limits: baselines see no promotions, price, stock or
seasonality beyond the seasonal-naive lag; first/last months in a
source file may be partial and are flagged, not silently dropped;
on the full UCI dataset (25 months) the holdout becomes 3 months
and seasonal naive joins the comparison.


## Stack

Python, pandas, SQL (DuckDB), matplotlib, scikit-learn, Streamlit, pytest.

## Author

Mohammad Shafee — Gen AI Engineer and Data Scientist, Hyderabad, India.
GitHub: [@shafee05](https://github.com/shafee05)
