"""
MySQL connection via SQLAlchemy with environment-driven configuration.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional
from urllib.parse import quote_plus

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

DB_NAME = os.getenv("MYSQL_DATABASE", "food_delivery_analysis_db")
DB_USER = os.getenv("MYSQL_USER", "root")
DB_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
DB_HOST = os.getenv("MYSQL_HOST", "localhost")
DB_PORT = os.getenv("MYSQL_PORT", "3306")


def get_connection_url(include_database: bool = True) -> str:
    password = quote_plus(DB_PASSWORD) if DB_PASSWORD else ""
    auth = f"{DB_USER}:{password}@" if password else f"{DB_USER}@"
    host = f"{DB_HOST}:{DB_PORT}"
    if include_database:
        return f"mysql+pymysql://{auth}{host}/{DB_NAME}"
    return f"mysql+pymysql://{auth}{host}"


def get_engine(include_database: bool = True, **kwargs: Any) -> Engine:
    url = get_connection_url(include_database=include_database)
    return create_engine(url, pool_pre_ping=True, **kwargs)


def test_connection() -> bool:
    """Verify MySQL connectivity."""
    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("MySQL connection successful to %s", DB_NAME)
        return True
    except Exception as exc:
        logger.warning("MySQL connection failed: %s", exc)
        return False


def get_db_config() -> Dict[str, str]:
    return {
        "database": DB_NAME,
        "user": DB_USER,
        "host": DB_HOST,
        "port": DB_PORT,
    }
