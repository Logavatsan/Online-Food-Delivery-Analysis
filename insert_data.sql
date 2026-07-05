-- Data load for food_orders table
-- =============================================================================
-- RECOMMENDED: Use Python pipeline for full 100,000-row load (no manual INSERTs)
--
--   cd ONLINE_FOOD_DELIVERY_ANALYSIS
--   python main.py
--
-- Or from src:
--   python sql_export.py
--
-- Alternative MySQL LOAD DATA (adjust path):
-- =============================================================================

USE `food_delivery_analysis_db`;

-- TRUNCATE TABLE `food_orders`;

-- LOAD DATA LOCAL INFILE 'C:/path/to/data/processed/featured_food_delivery_data.csv'
-- INTO TABLE food_orders
-- FIELDS TERMINATED BY ',' ENCLOSED BY '"'
-- LINES TERMINATED BY '\n'
-- IGNORE 1 ROWS;

-- Verify row count after load:
-- SELECT COUNT(*) FROM food_orders;
