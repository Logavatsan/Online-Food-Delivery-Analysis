"""
Shared utilities for Online Food Delivery Analysis.
Schema-agnostic: detects columns and paths from the dataset at runtime.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths (resolved relative to project root)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
VISUALIZATIONS_DIR = PROJECT_ROOT / "visualizations"
DOCS_DIR = PROJECT_ROOT / "docs"
SQL_DIR = PROJECT_ROOT / "sql"

RAW_CSV_GLOB = "ONLINE_FOOD_DELIVERY*.csv"
PROCESSED_CSV_NAME = "cleaned_food_delivery_data.csv"
FEATURED_CSV_NAME = "featured_food_delivery_data.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def find_raw_csv() -> Path:
    """Locate the raw CSV in data/raw or project root."""
    candidates = list(DATA_RAW_DIR.glob(RAW_CSV_GLOB))
    if not candidates:
        candidates = list(PROJECT_ROOT.glob(RAW_CSV_GLOB))
    if not candidates:
        raise FileNotFoundError(
            f"No raw CSV matching '{RAW_CSV_GLOB}' in {DATA_RAW_DIR} or {PROJECT_ROOT}"
        )
    return sorted(candidates)[0]


def ensure_directories() -> None:
    """Create required output directories."""
    for d in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        VISUALIZATIONS_DIR,
        DOCS_DIR,
        SQL_DIR,
        PROJECT_ROOT / "notebooks",
        PROJECT_ROOT / "powerbi",
    ):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Column role detection (no hardcoded column names in business logic)
# ---------------------------------------------------------------------------
ROLE_PATTERNS: Dict[str, List[str]] = {
    "order_id": [r"order.?id", r"^id$", r"transaction.?id"],
    "customer_id": [r"customer.?id", r"cust.?id", r"user.?id"],
    "customer_age": [r"customer.?age", r"^age$", r"cust.?age"],
    "customer_gender": [r"gender", r"sex"],
    "city": [r"^city$", r"location", r"metro"],
    "area": [r"area", r"zone", r"region", r"locality"],
    "restaurant_id": [r"restaurant.?id", r"res.?id", r"vendor.?id"],
    "restaurant_name": [r"restaurant.?name", r"vendor.?name", r"outlet"],
    "cuisine": [r"cuisine", r"food.?type", r"category"],
    "order_date": [r"order.?date", r"date", r"order.?dt"],
    "order_time": [r"order.?time", r"time", r"order.?hour"],
    "delivery_time": [r"delivery.?time", r"deliver.*min", r"prep.?time"],
    "distance": [r"distance", r"km", r"miles"],
    "order_value": [r"order.?value", r"subtotal", r"bill.?amount", r"gross"],
    "discount": [r"discount", r"promo", r"coupon"],
    "final_amount": [r"final.?amount", r"revenue", r"net.?amount", r"total.?paid"],
    "payment_mode": [r"payment", r"pay.?mode", r"payment.?method"],
    "order_status": [r"order.?status", r"status", r"delivery.?status"],
    "cancellation_reason": [r"cancel", r"reason"],
    "delivery_partner_id": [r"delivery.?partner", r"rider", r"driver"],
    "delivery_rating": [r"delivery.?rating", r"rider.?rating"],
    "restaurant_rating": [r"restaurant.?rating", r"food.?rating"],
    "order_day": [r"order.?day", r"day.?type", r"weekday"],
    "peak_hour_flag": [r"peak.?hour", r"is.?peak"],
    "profit_margin": [r"profit.?margin", r"margin", r"profit.?pct"],
    "cost": [r"^cost$", r"expense", r"cogs"],
}


def _normalize_col_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def detect_column_roles(columns: List[str]) -> Dict[str, Optional[str]]:
    """
    Map semantic roles to actual column names using pattern matching.
    Returns dict role -> column_name (or None if not found).
    """
    normalized = {_normalize_col_name(c): c for c in columns}
    roles: Dict[str, Optional[str]] = {k: None for k in ROLE_PATTERNS}

    for role, patterns in ROLE_PATTERNS.items():
        for ncol, original in normalized.items():
            for pat in patterns:
                if re.search(pat, ncol):
                    if roles[role] is None:
                        roles[role] = original
                    break
            if roles[role]:
                break

    # Revenue: prefer final_amount, else order_value
    if roles["final_amount"] is None and roles["order_value"]:
        roles["revenue"] = roles["order_value"]
    else:
        roles["revenue"] = roles["final_amount"] or roles["order_value"]

    return roles


def get_revenue_column(roles: Dict[str, Optional[str]]) -> Optional[str]:
    return roles.get("revenue") or roles.get("final_amount") or roles.get("order_value")


def load_dataset(path: Optional[Path] = None) -> pd.DataFrame:
    """Load raw CSV with all columns as string first for safe inspection."""
    path = path or find_raw_csv()
    logger.info("Loading dataset from %s", path)
    df = pd.read_csv(path, low_memory=False)
    return df


def profile_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate a JSON-serializable profile of the dataset."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    object_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()

    profile = {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "columns": list(df.columns),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "missing_counts": df.isnull().sum().astype(int).to_dict(),
        "missing_pct": (df.isnull().sum() / max(len(df), 1) * 100).round(2).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df[numeric_cols].describe().to_dict() if numeric_cols else {},
        "categorical_cardinality": {
            c: int(df[c].nunique(dropna=True)) for c in object_cols[:20]
        },
    }
    return profile


def save_profile(profile: Dict[str, Any], path: Optional[Path] = None) -> Path:
    path = path or (DOCS_DIR / "dataset_profile.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, default=str)
    return path


def normalize_text_series(s: pd.Series) -> pd.Series:
    """Trim, collapse whitespace, title-case for display categories."""
    out = s.astype("string").str.strip()
    out = out.str.replace(r"\s+", " ", regex=True)
    return out


def standardize_category(
    s: pd.Series,
    mapping: Optional[Dict[str, str]] = None,
) -> pd.Series:
    """
    Lowercase-normalize for matching, apply optional mapping, restore title case.
    """
    mapping = mapping or {}
    base = s.astype("string").str.strip().str.lower()
    base = base.replace({"": np.nan, "nan": np.nan, "none": np.nan, "null": np.nan})
    if mapping:
        base = base.replace(mapping)
    # Title case for consistent display (except known acronyms)
    result = base.where(base.isna(), base.str.title())
    acronym_fix = {
        "Cod": "COD",
        "Upi": "UPI",
        "Atm": "ATM",
        "Id": "ID",
    }
    for old, new in acronym_fix.items():
        result = result.str.replace(f"^{old}$", new, regex=True)
    return result


def build_payment_mapping(unique_vals: pd.Series) -> Dict[str, str]:
    """Build payment mode mapping from observed values."""
    mapping: Dict[str, str] = {}
    synonyms = {
        "cash on delivery": "COD",
        "cashondelivery": "COD",
        "cod": "COD",
        "credit card": "Card",
        "debit card": "Card",
        "card": "Card",
        "upi": "UPI",
        "wallet": "Wallet",
        "net banking": "Net Banking",
        "netbanking": "Net Banking",
    }
    for v in unique_vals.dropna().astype(str):
        key = v.strip().lower()
        if key in synonyms:
            mapping[key] = synonyms[key]
        elif key != v.strip().lower():
            mapping[key] = v.strip()
    return mapping


def build_city_mapping(unique_vals: pd.Series) -> Dict[str, str]:
    """Normalize city name variants."""
    mapping: Dict[str, str] = {}
    for v in unique_vals.dropna().astype(str):
        key = v.strip().lower()
        canonical = v.strip().title()
        if key != canonical.lower():
            mapping[key] = canonical
        # Fix common typos when canonical known
        fixes = {
            "chenai": "Chennai",
            "bangalore": "Bengaluru",
            "bombay": "Mumbai",
        }
        if key in fixes:
            mapping[key] = fixes[key]
    return mapping


def iqr_bounds(series: pd.Series, factor: float = 1.5) -> Tuple[float, float]:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - factor * iqr), float(q3 + factor * iqr)


def winsorize_series(series: pd.Series, lower: float, upper: float) -> pd.Series:
    return series.clip(lower=lower, upper=upper)


def mysql_type_from_series(s: pd.Series, col_name: str) -> str:
    """Infer MySQL column type from pandas series."""
    if pd.api.types.is_integer_dtype(s):
        return "INT"
    if pd.api.types.is_float_dtype(s):
        return "DOUBLE"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "DATETIME"
    if pd_name_is_id(col_name):
        return "VARCHAR(50)"
    max_len = s.astype(str).str.len().max() if len(s) else 0
    if pd.isna(max_len):
        max_len = 50
    max_len = int(min(max(max_len, 10), 500))
    return f"VARCHAR({max_len})"


def pd_name_is_id(name: str) -> bool:
    n = _normalize_col_name(name)
    return "id" in n or n.endswith("id")


def sanitize_sql_identifier(name: str) -> str:
    """Convert column name to safe SQL identifier."""
    clean = re.sub(r"[^a-zA-Z0-9_]", "_", str(name))
    if clean and clean[0].isdigit():
        clean = f"col_{clean}"
    return clean.lower()


def get_project_config() -> Dict[str, Any]:
    """Load or build runtime config from dataset."""
    df = load_dataset()
    roles = detect_column_roles(list(df.columns))
    return {
        "raw_path": str(find_raw_csv()),
        "roles": roles,
        "columns": list(df.columns),
        "processed_path": str(DATA_PROCESSED_DIR / PROCESSED_CSV_NAME),
        "featured_path": str(DATA_PROCESSED_DIR / FEATURED_CSV_NAME),
    }
