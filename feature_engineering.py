"""
Feature engineering for Online Food Delivery Analysis.
Creates mandatory derived features from detected schema roles.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from utils import (
    DATA_PROCESSED_DIR,
    detect_column_roles,
    ensure_directories,
    get_revenue_column,
)

logger = logging.getLogger(__name__)

PROCESSED_NAME = "cleaned_food_delivery_data.csv"
FEATURED_NAME = "featured_food_delivery_data.csv"


def _extract_hour(df: pd.DataFrame, roles: Dict[str, Optional[str]]) -> pd.Series:
    """Extract order hour from time column or datetime."""
    time_col = roles.get("order_time")
    date_col = roles.get("order_date")

    if time_col and time_col in df.columns:
        hours = df[time_col].apply(
            lambda t: t.hour if hasattr(t, "hour") and t is not pd.NaT and pd.notna(t) else np.nan
        )
        if hours.notna().sum() > 0:
            return hours

    if date_col and date_col in df.columns and pd.api.types.is_datetime64_any_dtype(df[date_col]):
        return df[date_col].dt.hour

    # Fallback: parse string time column
    if time_col and time_col in df.columns:
        parsed = pd.to_datetime(df[time_col].astype(str), errors="coerce")
        return parsed.dt.hour

    return pd.Series(np.nan, index=df.index)


def create_order_day_type(df: pd.DataFrame, roles: Dict[str, Optional[str]]) -> pd.DataFrame:
    """
    Order Day Type: Weekday vs Weekend.
    Uses existing order_day column if present, else derives from order_date.
    """
    day_col = roles.get("order_day")
    date_col = roles.get("order_date")

    if day_col and day_col in df.columns:
        normalized = df[day_col].astype(str).str.strip().str.lower()
        df["Order_Day_Type"] = np.where(
            normalized.str.contains("weekend", na=False),
            "Weekend",
            np.where(normalized.str.contains("weekday", na=False), "Weekday", np.nan),
        )
    elif date_col and date_col in df.columns:
        dow = pd.to_datetime(df[date_col], errors="coerce").dt.dayofweek
        df["Order_Day_Type"] = np.where(dow >= 5, "Weekend", "Weekday")
    else:
        df["Order_Day_Type"] = "Unknown"

    df["Order_Day_Type"] = df["Order_Day_Type"].fillna("Unknown")
    return df


def create_peak_hour_indicator(df: pd.DataFrame, roles: Dict[str, Optional[str]]) -> pd.DataFrame:
    """
    Peak Hour Indicator: Breakfast, Lunch, Evening, Dinner, Late Night.
    Based on order hour (not the existing TRUE/FALSE peak flag).
    """
    hours = _extract_hour(df, roles).fillna(0).astype(int)

    conditions = [
        (hours >= 5) & (hours < 11),
        (hours >= 11) & (hours < 15),
        (hours >= 15) & (hours < 18),
        (hours >= 18) & (hours < 23),
        (hours >= 23) | (hours < 5),
    ]
    choices = ["Breakfast", "Lunch", "Evening", "Dinner", "Late Night"]
    df["Peak_Hour_Indicator"] = np.select(conditions, choices, default="Late Night")
    df["Order_Hour"] = hours
    return df


def create_profit_margin_pct(df: pd.DataFrame, roles: Dict[str, Optional[str]]) -> pd.DataFrame:
    """
    Profit Margin % = ((Revenue - Cost) / Revenue) * 100
    Derives cost from margin ratio column when direct cost unavailable.
    """
    revenue_col = get_revenue_column(roles)
    margin_col = roles.get("profit_margin")
    cost_col = roles.get("cost")

    revenue = pd.Series(np.nan, index=df.index)
    if revenue_col and revenue_col in df.columns:
        revenue = pd.to_numeric(df[revenue_col], errors="coerce")
        # If final amount missing, use order value
        ov = roles.get("order_value")
        if ov and ov in df.columns:
            revenue = revenue.fillna(pd.to_numeric(df[ov], errors="coerce"))

    cost = pd.Series(np.nan, index=df.index)
    if cost_col and cost_col in df.columns:
        cost = pd.to_numeric(df[cost_col], errors="coerce")
    elif margin_col and margin_col in df.columns:
        margin = pd.to_numeric(df[margin_col], errors="coerce")
        # Detect ratio vs percent
        if margin.abs().median(skipna=True) <= 1.5:
            # margin as profit/revenue ratio
            cost = revenue * (1 - margin)
        else:
            cost = revenue * (1 - margin / 100)

    df["Revenue_Amount"] = revenue
    df["Cost_Amount"] = cost
    with np.errstate(divide="ignore", invalid="ignore"):
        df["Profit_Margin_Pct"] = np.where(
            revenue > 0,
            ((revenue - cost) / revenue) * 100,
            np.nan,
        )

    # Fill from existing margin column where calculation failed
    if margin_col and margin_col in df.columns:
        m = pd.to_numeric(df[margin_col], errors="coerce")
        if m.abs().median(skipna=True) <= 1.5:
            m_pct = m * 100
        else:
            m_pct = m
        df["Profit_Margin_Pct"] = df["Profit_Margin_Pct"].fillna(m_pct)

    return df


def create_delivery_performance_category(
    df: pd.DataFrame,
    roles: Dict[str, Optional[str]],
) -> pd.DataFrame:
    """Classify delivery performance using delivery time percentiles."""
    dt_col = roles.get("delivery_time")
    if not dt_col or dt_col not in df.columns:
        df["Delivery_Performance_Category"] = "Unknown"
        return df

    times = pd.to_numeric(df[dt_col], errors="coerce")
    valid = times.dropna()
    if len(valid) < 10:
        df["Delivery_Performance_Category"] = "Unknown"
        return df

    p20, p40, p60, p80 = valid.quantile([0.2, 0.4, 0.6, 0.8])

    df["Delivery_Performance_Category"] = pd.cut(
        times,
        bins=[-np.inf, p20, p40, p60, p80, np.inf],
        labels=["Excellent", "Good", "Average", "Delayed", "Highly Delayed"],
    ).astype(str)
    df.loc[times.isna(), "Delivery_Performance_Category"] = "Unknown"
    return df


def create_customer_age_groups(df: pd.DataFrame, roles: Dict[str, Optional[str]]) -> pd.DataFrame:
    """Customer age bins: Teen, Young Adult, Adult, Middle Age, Senior."""
    age_col = roles.get("customer_age")
    if not age_col or age_col not in df.columns:
        df["Customer_Age_Group"] = "Unknown"
        return df

    age = pd.to_numeric(df[age_col], errors="coerce")
    bins = [0, 18, 25, 35, 50, 100]
    labels = ["Teen", "Young Adult", "Adult", "Middle Age", "Senior"]
    df["Customer_Age_Group"] = pd.cut(age, bins=bins, labels=labels, right=False).astype(str)
    df.loc[age.isna(), "Customer_Age_Group"] = "Unknown"
    return df


def create_customer_type(df: pd.DataFrame, roles: Dict[str, Optional[str]]) -> pd.DataFrame:
    """Repeat vs New customer based on order count per customer_id."""
    cid = roles.get("customer_id")
    if not cid or cid not in df.columns:
        df["Customer_Type"] = "Unknown"
        return df

    counts = df.groupby(cid)[cid].transform("count")
    df["Customer_Order_Count"] = counts
    df["Customer_Type"] = np.where(counts > 1, "Repeat", "New")
    return df


def create_month_year(df: pd.DataFrame, roles: Dict[str, Optional[str]]) -> pd.DataFrame:
    date_col = roles.get("order_date")
    if date_col and date_col in df.columns:
        dt = pd.to_datetime(df[date_col], errors="coerce")
        df["Order_Year"] = dt.dt.year
        df["Order_Month"] = dt.dt.month
        df["Order_YearMonth"] = dt.dt.to_period("M").astype(str)
    return df


def create_delay_flag(df: pd.DataFrame, roles: Dict[str, Optional[str]]) -> pd.DataFrame:
    """Binary delay indicator: delivery time above 75th percentile."""
    dt_col = roles.get("delivery_time")
    if dt_col and dt_col in df.columns:
        times = pd.to_numeric(df[dt_col], errors="coerce")
        threshold = times.quantile(0.75)
        df["Is_Delayed"] = (times > threshold).astype(int)
    return df


def engineer_features(
    df: Optional[pd.DataFrame] = None,
    save: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    """Run full feature engineering pipeline."""
    ensure_directories()

    if df is None:
        path = DATA_PROCESSED_DIR / PROCESSED_NAME
        if not path.exists():
            from data_cleaning import clean_data

            df, _ = clean_data()
        else:
            df = pd.read_csv(path, low_memory=False)
            # Restore date types
            roles_tmp = detect_column_roles(list(df.columns))
            dc = roles_tmp.get("order_date")
            if dc and dc in df.columns:
                df[dc] = pd.to_datetime(df[dc], errors="coerce")

    roles = detect_column_roles(list(df.columns))

    df = create_order_day_type(df, roles)
    df = create_peak_hour_indicator(df, roles)
    df = create_profit_margin_pct(df, roles)
    df = create_delivery_performance_category(df, roles)
    df = create_customer_age_groups(df, roles)
    df = create_customer_type(df, roles)
    df = create_month_year(df, roles)
    df = create_delay_flag(df, roles)

    if save:
        out = DATA_PROCESSED_DIR / FEATURED_NAME
        df.to_csv(out, index=False)
        logger.info("Saved featured dataset to %s", out)

    return df, roles


if __name__ == "__main__":
    featured, roles = engineer_features()
    print(f"Feature engineering complete: {featured.shape}")
