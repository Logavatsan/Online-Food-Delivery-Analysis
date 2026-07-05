"""
Export cleaned/featured data to MySQL and generate SQL DDL/DML scripts.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from sqlalchemy import text

from mysql_connection import DB_NAME, get_engine, test_connection
from utils import (
    DATA_PROCESSED_DIR,
    FEATURED_CSV_NAME,
    SQL_DIR,
    detect_column_roles,
    ensure_directories,
    sanitize_sql_identifier,
)

logger = logging.getLogger(__name__)

TABLE_NAME = "food_orders"
BATCH_SIZE = 1000


def infer_mysql_ddl(df: pd.DataFrame) -> str:
    """Build CREATE TABLE statement from dataframe schema."""
    col_defs = ["`id` INT AUTO_INCREMENT PRIMARY KEY"]

    for col in df.columns:
        sql_col = sanitize_sql_identifier(col)
        series = df[col]
        if pd.api.types.is_integer_dtype(series):
            sql_type = "INT"
        elif pd.api.types.is_float_dtype(series):
            sql_type = "DOUBLE"
        elif pd.api.types.is_datetime64_any_dtype(series):
            sql_type = "DATETIME"
        else:
            max_len = series.astype(str).str.len().max()
            max_len = int(min(max(max_len if pd.notna(max_len) else 50, 20), 500))
            sql_type = f"VARCHAR({max_len})"
        col_defs.append(f"`{sql_col}` {sql_type} NULL")

    index_cols = ["city", "cuisine_type", "order_status", "order_date"]
    sanitized = {sanitize_sql_identifier(c) for c in df.columns}
    for idx_col in index_cols:
        if idx_col in sanitized:
            col_defs.append(f"INDEX idx_{idx_col} (`{idx_col}`)")

    body = ",\n    ".join(col_defs)
    return f"CREATE TABLE IF NOT EXISTS `{TABLE_NAME}` (\n    {body}\n) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;"


def generate_sql_files(df: pd.DataFrame) -> None:
    """Write create_database, create_tables, and sample insert SQL."""
    ensure_directories()
    roles = detect_column_roles(list(df.columns))

    create_db = f"""-- Create database for Online Food Delivery Analysis
CREATE DATABASE IF NOT EXISTS `{DB_NAME}`
CHARACTER SET utf8mb4
COLLATE utf8mb4_unicode_ci;

USE `{DB_NAME}`;
"""
    (SQL_DIR / "create_database.sql").write_text(create_db, encoding="utf-8")

    # Map dataframe columns to sanitized names for DDL
    ddl_df = df.rename(columns={c: sanitize_sql_identifier(c) for c in df.columns})
    create_tables = f"""-- Create normalized fact table for orders
USE `{DB_NAME}`;

DROP TABLE IF EXISTS `{TABLE_NAME}`;

{infer_mysql_ddl(ddl_df)}
"""
    (SQL_DIR / "create_tables.sql").write_text(create_tables, encoding="utf-8")

    # Generate INSERT header (bulk load via Python recommended)
    insert_header = f"""-- Bulk insert: use Python sql_export.export_to_mysql() for full load
-- Sample INSERT template (first row) generated for reference
USE `{DB_NAME}`;

-- Truncate before reload (optional)
-- TRUNCATE TABLE `{TABLE_NAME}`;
"""
    (SQL_DIR / "insert_data.sql").write_text(insert_header, encoding="utf-8")
    logger.info("SQL files written to %s", SQL_DIR)


def export_to_mysql(df: Optional[pd.DataFrame] = None) -> bool:
    """
    Load featured dataset into MySQL using SQLAlchemy.
    Returns True on success, False if connection unavailable.
    """
    ensure_directories()
    path = DATA_PROCESSED_DIR / FEATURED_CSV_NAME
    if df is None:
        if not path.exists():
            from feature_engineering import engineer_features

            df, _ = engineer_features()
        else:
            df = pd.read_csv(path, low_memory=False)

    generate_sql_files(df)

    if not test_connection():
        logger.warning(
            "Skipping MySQL upload — connection failed. SQL files are still generated."
        )
        return False

    export_df = df.rename(columns={c: sanitize_sql_identifier(c) for c in df.columns})

    # Create database if not exists
    engine_no_db = get_engine(include_database=False)
    with engine_no_db.connect() as conn:
        conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}`"))
        conn.commit()

    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text(f"USE `{DB_NAME}`"))
        conn.execute(text(f"DROP TABLE IF EXISTS `{TABLE_NAME}`"))
        conn.commit()

    export_df.to_sql(
        TABLE_NAME,
        con=engine,
        if_exists="replace",
        index=False,
        chunksize=BATCH_SIZE,
        method="multi",
    )
    logger.info("Exported %d rows to MySQL table %s.%s", len(export_df), DB_NAME, TABLE_NAME)
    return True


if __name__ == "__main__":
    export_to_mysql()
