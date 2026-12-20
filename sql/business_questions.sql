-- CustomerPulse Analytics: SQL business questions (Day 3)
-- Engine: DuckDB. Input: view `transactions`, the cleaned table produced
-- by customerpulse.data (one row per invoice line, cancellations kept and
-- flagged in is_cancelled, revenue = quantity * unit_price).
-- Revenue KPIs always exclude cancelled lines unless a query says otherwise.
-- Each query is introduced by a "-- name:" marker so the Python runner can
-- execute and label them one by one.

-- name: monthly_revenue_trend
-- Q1. How is revenue trending month over month, and what is AOV doing?
SELECT
    strftime(invoice_date, '%Y-%m')              AS month,
    round(sum(revenue), 2)                       AS revenue,
    count(DISTINCT invoice)                      AS orders,
    round(sum(revenue) / count(DISTINCT invoice), 2) AS avg_order_value,
    count(DISTINCT customer_id)                  AS identified_customers
FROM transactions
WHERE NOT is_cancelled
GROUP BY month
ORDER BY month;

-- name: top_products_by_revenue
-- Q2. Which products drive revenue, and how concentrated is it?
SELECT
    stock_code,
    max(description)                             AS description,
    sum(quantity)                                AS units_sold,
    round(sum(revenue), 2)                       AS revenue,
    round(100.0 * sum(revenue) / sum(sum(revenue)) OVER (), 2) AS revenue_share_pct
FROM transactions
WHERE NOT is_cancelled
GROUP BY stock_code
ORDER BY revenue DESC
LIMIT 10;

-- name: revenue_by_country
-- Q3. Which countries drive sales?
SELECT
    country,
    round(sum(revenue), 2)                       AS revenue,
    count(DISTINCT invoice)                      AS orders,
    round(100.0 * sum(revenue) / sum(sum(revenue)) OVER (), 2) AS revenue_share_pct
FROM transactions
WHERE NOT is_cancelled
GROUP BY country
ORDER BY revenue DESC;

-- name: returns_overview
-- Q4. How much do cancellations/returns cost, overall and by country?
SELECT
    country,
    count(*) FILTER (WHERE is_cancelled)         AS cancelled_lines,
    count(*)                                     AS all_lines,
    round(100.0 * count(*) FILTER (WHERE is_cancelled) / count(*), 2) AS return_rate_pct,
    round(abs(sum(revenue) FILTER (WHERE is_cancelled)), 2) AS cancelled_value
FROM transactions
GROUP BY country
ORDER BY cancelled_value DESC NULLS LAST;

-- name: repeat_vs_onetime_customers
-- Q5. Do repeat customers drive revenue? (identified customers only)
WITH per_customer AS (
    SELECT
        customer_id,
        count(DISTINCT invoice) AS orders,
        sum(revenue)            AS revenue
    FROM transactions
    WHERE NOT is_cancelled AND customer_id IS NOT NULL
    GROUP BY customer_id
)
SELECT
    CASE WHEN orders >= 2 THEN 'repeat (2+ orders)' ELSE 'one-time' END AS segment,
    count(*)                                     AS customers,
    round(sum(revenue), 2)                       AS revenue,
    round(100.0 * sum(revenue) / sum(sum(revenue)) OVER (), 2) AS revenue_share_pct,
    round(avg(revenue), 2)                       AS avg_customer_revenue
FROM per_customer
GROUP BY segment
ORDER BY revenue DESC;

-- name: top_customers
-- Q6. Who are the highest-value customers, and what share do they hold?
WITH per_customer AS (
    SELECT
        customer_id,
        max(country)            AS country,
        count(DISTINCT invoice) AS orders,
        sum(revenue)            AS revenue,
        max(invoice_date)       AS last_order_date
    FROM transactions
    WHERE NOT is_cancelled AND customer_id IS NOT NULL
    GROUP BY customer_id
)
SELECT
    customer_id,
    country,
    orders,
    round(revenue, 2)                            AS revenue,
    round(100.0 * revenue / sum(revenue) OVER (), 2) AS revenue_share_pct,
    round(100.0 * sum(revenue) OVER (ORDER BY revenue DESC
          ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
          / sum(revenue) OVER (), 2)             AS cumulative_share_pct,
    last_order_date
FROM per_customer
ORDER BY revenue DESC
LIMIT 10;

-- name: new_vs_returning_revenue_by_month
-- Q7. Each month, how much revenue comes from first-time vs returning
-- customers? (identified customers only; first order month = new)
WITH first_order AS (
    SELECT customer_id, min(strftime(invoice_date, '%Y-%m')) AS first_month
    FROM transactions
    WHERE NOT is_cancelled AND customer_id IS NOT NULL
    GROUP BY customer_id
)
SELECT
    strftime(t.invoice_date, '%Y-%m')            AS month,
    round(sum(t.revenue) FILTER (
        WHERE strftime(t.invoice_date, '%Y-%m') = f.first_month), 2) AS new_customer_revenue,
    round(sum(t.revenue) FILTER (
        WHERE strftime(t.invoice_date, '%Y-%m') > f.first_month), 2) AS returning_customer_revenue
FROM transactions t
JOIN first_order f USING (customer_id)
WHERE NOT t.is_cancelled
GROUP BY month
ORDER BY month;

-- name: basket_profile
-- Q8. What does a typical basket look like?
WITH per_order AS (
    SELECT
        invoice,
        count(*)      AS lines,
        sum(quantity) AS units,
        sum(revenue)  AS order_value
    FROM transactions
    WHERE NOT is_cancelled
    GROUP BY invoice
)
SELECT
    count(*)                                     AS orders,
    round(avg(lines), 2)                         AS avg_lines_per_order,
    round(avg(units), 2)                         AS avg_units_per_order,
    round(avg(order_value), 2)                   AS avg_order_value,
    round(median(order_value), 2)                AS median_order_value
FROM per_order;
