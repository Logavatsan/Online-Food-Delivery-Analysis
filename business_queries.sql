-- =============================================================================
-- Online Food Delivery Analysis — Business Analytical Queries
-- Database: food_delivery_analysis_db | Table: food_orders
-- Column names match sanitized export from Python pipeline
-- =============================================================================

USE `food_delivery_analysis_db`;

-- -----------------------------------------------------------------------------
-- CUSTOMER ANALYSIS
-- -----------------------------------------------------------------------------

-- 1. Top spending customers (Basic)
SELECT
    customer_id,
    COUNT(*) AS total_orders,
    SUM(COALESCE(final_amount, order_value, revenue_amount, 0)) AS total_spend,
    AVG(COALESCE(final_amount, order_value, revenue_amount, 0)) AS avg_order_value
FROM food_orders
GROUP BY customer_id
ORDER BY total_spend DESC
LIMIT 20;

-- 2. Average spending by age group (Intermediate)
SELECT
    customer_age_group,
    COUNT(*) AS orders,
    AVG(COALESCE(final_amount, order_value, revenue_amount, 0)) AS avg_spend,
    SUM(COALESCE(final_amount, order_value, revenue_amount, 0)) AS total_revenue
FROM food_orders
WHERE customer_age_group IS NOT NULL
GROUP BY customer_age_group
ORDER BY avg_spend DESC;

-- 3. Weekend vs weekday demand (Basic)
SELECT
    order_day_type,
    COUNT(*) AS order_count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct_of_orders
FROM food_orders
GROUP BY order_day_type;

-- Advanced: Weekend vs weekday revenue comparison
SELECT
    order_day_type,
    SUM(COALESCE(final_amount, order_value, revenue_amount, 0)) AS revenue,
    AVG(delivery_time_min) AS avg_delivery_time
FROM food_orders
GROUP BY order_day_type;

-- -----------------------------------------------------------------------------
-- REVENUE ANALYSIS
-- -----------------------------------------------------------------------------

-- 4. Monthly revenue trend (Intermediate)
SELECT
    order_yearmonth,
    COUNT(*) AS orders,
    SUM(COALESCE(final_amount, order_value, revenue_amount, 0)) AS monthly_revenue,
    AVG(profit_margin_pct) AS avg_profit_margin_pct
FROM food_orders
WHERE order_yearmonth IS NOT NULL
GROUP BY order_yearmonth
ORDER BY order_yearmonth;

-- 5. Discount impact on profit (Advanced)
SELECT
    CASE
        WHEN discount_applied IS NULL THEN 'No Discount'
        WHEN discount_applied = 0 THEN 'No Discount'
        WHEN discount_applied <= 20 THEN 'Low (1-20%)'
        WHEN discount_applied <= 50 THEN 'Medium (21-50%)'
        ELSE 'High (51%+)'
    END AS discount_band,
    COUNT(*) AS orders,
    AVG(profit_margin_pct) AS avg_profit_margin_pct,
    SUM(COALESCE(final_amount, order_value, revenue_amount, 0)) AS revenue
FROM food_orders
GROUP BY discount_band
ORDER BY avg_profit_margin_pct DESC;

-- 6. High revenue cities (Basic)
SELECT
    city,
    COUNT(*) AS orders,
    SUM(COALESCE(final_amount, order_value, revenue_amount, 0)) AS total_revenue
FROM food_orders
GROUP BY city
ORDER BY total_revenue DESC
LIMIT 15;

-- 7. High revenue cuisines (Basic)
SELECT
    cuisine_type,
    COUNT(*) AS orders,
    SUM(COALESCE(final_amount, order_value, revenue_amount, 0)) AS total_revenue,
    AVG(restaurant_rating) AS avg_rating
FROM food_orders
WHERE cuisine_type IS NOT NULL AND cuisine_type != ''
GROUP BY cuisine_type
ORDER BY total_revenue DESC;

-- -----------------------------------------------------------------------------
-- DELIVERY PERFORMANCE
-- -----------------------------------------------------------------------------

-- 8. Average delivery time by city (Basic)
SELECT
    city,
    ROUND(AVG(delivery_time_min), 2) AS avg_delivery_time_min,
    ROUND(AVG(distance_km), 2) AS avg_distance_km,
    COUNT(*) AS orders
FROM food_orders
WHERE delivery_time_min IS NOT NULL
GROUP BY city
ORDER BY avg_delivery_time_min DESC;

-- 9. Distance vs delay (Advanced)
SELECT
    CASE
        WHEN distance_km < 5 THEN '0-5 km'
        WHEN distance_km < 10 THEN '5-10 km'
        WHEN distance_km < 20 THEN '10-20 km'
        ELSE '20+ km'
    END AS distance_band,
    ROUND(AVG(delivery_time_min), 2) AS avg_delivery_time,
    ROUND(AVG(is_delayed), 3) AS delay_rate,
    COUNT(*) AS orders
FROM food_orders
WHERE distance_km IS NOT NULL AND delivery_time_min IS NOT NULL
GROUP BY distance_band
ORDER BY avg_delivery_time DESC;

-- -----------------------------------------------------------------------------
-- RESTAURANT ANALYSIS
-- -----------------------------------------------------------------------------

-- 10. Top restaurants by rating and volume (Intermediate)
SELECT
    restaurant_name,
    COUNT(*) AS order_volume,
    AVG(restaurant_rating) AS avg_rating,
    SUM(COALESCE(final_amount, order_value, revenue_amount, 0)) AS revenue
FROM food_orders
GROUP BY restaurant_name
HAVING COUNT(*) >= 50
ORDER BY avg_rating DESC, order_volume DESC
LIMIT 20;

-- 11. Cancellation rate by restaurant (Advanced)
SELECT
    restaurant_name,
    COUNT(*) AS total_orders,
    SUM(CASE WHEN LOWER(order_status) LIKE '%cancel%' THEN 1 ELSE 0 END) AS cancelled_orders,
    ROUND(
        SUM(CASE WHEN LOWER(order_status) LIKE '%cancel%' THEN 1 ELSE 0 END) * 100.0 / COUNT(*),
        2
    ) AS cancellation_rate_pct
FROM food_orders
GROUP BY restaurant_name
HAVING COUNT(*) >= 30
ORDER BY cancellation_rate_pct DESC
LIMIT 25;

-- 12. Cuisine performance scorecard (Advanced)
SELECT
    cuisine_type,
    COUNT(*) AS orders,
    AVG(restaurant_rating) AS avg_restaurant_rating,
    AVG(delivery_rating) AS avg_delivery_rating,
    SUM(COALESCE(final_amount, order_value, revenue_amount, 0)) AS revenue,
    ROUND(AVG(profit_margin_pct), 2) AS avg_profit_margin_pct
FROM food_orders
WHERE cuisine_type IS NOT NULL
GROUP BY cuisine_type
ORDER BY revenue DESC;

-- -----------------------------------------------------------------------------
-- OPERATIONAL ANALYTICS
-- -----------------------------------------------------------------------------

-- 13. Peak hour demand (Basic)
SELECT
    peak_hour_indicator,
    COUNT(*) AS orders,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct_share
FROM food_orders
GROUP BY peak_hour_indicator
ORDER BY orders DESC;

-- 14. Payment preferences (Basic)
SELECT
    payment_mode,
    COUNT(*) AS transactions,
    SUM(COALESCE(final_amount, order_value, revenue_amount, 0)) AS revenue
FROM food_orders
WHERE payment_mode IS NOT NULL
GROUP BY payment_mode
ORDER BY transactions DESC;

-- 15. Cancellation reasons (Intermediate)
SELECT
    cancellation_reason,
    COUNT(*) AS cancellations
FROM food_orders
WHERE LOWER(order_status) LIKE '%cancel%'
  AND cancellation_reason IS NOT NULL
  AND cancellation_reason NOT IN ('Not Specified', 'None', '')
GROUP BY cancellation_reason
ORDER BY cancellations DESC;

-- Advanced: Customer cohort repeat rate
SELECT
    customer_type,
    COUNT(DISTINCT customer_id) AS customers,
    COUNT(*) AS orders,
    AVG(COALESCE(final_amount, order_value, revenue_amount, 0)) AS avg_order_value
FROM food_orders
GROUP BY customer_type;

-- Advanced: Delivery performance vs rating
SELECT
    delivery_performance_category,
    COUNT(*) AS orders,
    AVG(delivery_rating) AS avg_delivery_rating,
    AVG(delivery_time_min) AS avg_delivery_time
FROM food_orders
GROUP BY delivery_performance_category
ORDER BY orders DESC;
