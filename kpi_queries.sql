-- =============================================================================
-- KPI Queries — Online Food Delivery Analysis
-- Database: food_delivery_analysis_db | Table: food_orders
-- =============================================================================

USE `food_delivery_analysis_db`;

-- Single-row executive KPI summary
SELECT
    COUNT(*) AS total_orders,
    ROUND(SUM(COALESCE(final_amount, order_value, revenue_amount, 0)), 2) AS total_revenue,
    ROUND(AVG(COALESCE(final_amount, order_value, revenue_amount, 0)), 2) AS avg_order_value,
    ROUND(AVG(delivery_time_min), 2) AS avg_delivery_time_min,
    ROUND(
        SUM(CASE WHEN LOWER(order_status) LIKE '%cancel%' THEN 1 ELSE 0 END) * 100.0 / COUNT(*),
        2
    ) AS cancellation_rate_pct,
    ROUND(AVG(delivery_rating), 2) AS avg_delivery_rating,
    ROUND(AVG(profit_margin_pct), 2) AS profit_margin_pct
FROM food_orders;

-- KPI 1: Total Orders
SELECT COUNT(*) AS total_orders FROM food_orders;

-- KPI 2: Total Revenue
SELECT ROUND(SUM(COALESCE(final_amount, order_value, revenue_amount, 0)), 2) AS total_revenue
FROM food_orders;

-- KPI 3: Average Order Value
SELECT ROUND(AVG(COALESCE(final_amount, order_value, revenue_amount, 0)), 2) AS avg_order_value
FROM food_orders
WHERE COALESCE(final_amount, order_value, revenue_amount, 0) > 0;

-- KPI 4: Average Delivery Time
SELECT ROUND(AVG(delivery_time_min), 2) AS avg_delivery_time_min
FROM food_orders
WHERE delivery_time_min IS NOT NULL;

-- KPI 5: Cancellation Rate
SELECT ROUND(
    SUM(CASE WHEN LOWER(order_status) LIKE '%cancel%' THEN 1 ELSE 0 END) * 100.0 / COUNT(*),
    2
) AS cancellation_rate_pct
FROM food_orders;

-- KPI 6: Average Delivery Rating
SELECT ROUND(AVG(delivery_rating), 2) AS avg_delivery_rating
FROM food_orders
WHERE delivery_rating IS NOT NULL;

-- KPI 7: Profit Margin %
SELECT ROUND(AVG(profit_margin_pct), 2) AS profit_margin_pct
FROM food_orders
WHERE profit_margin_pct IS NOT NULL;

-- KPI breakdown by city (drill-down)
SELECT
    city,
    COUNT(*) AS total_orders,
    ROUND(SUM(COALESCE(final_amount, order_value, revenue_amount, 0)), 2) AS total_revenue,
    ROUND(
        SUM(CASE WHEN LOWER(order_status) LIKE '%cancel%' THEN 1 ELSE 0 END) * 100.0 / COUNT(*),
        2
    ) AS cancellation_rate_pct
FROM food_orders
GROUP BY city
ORDER BY total_revenue DESC;
