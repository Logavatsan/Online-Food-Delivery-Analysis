"""
Data cleaning and preprocessing for Online Food Delivery Analysis.
All column references are resolved dynamically via utils.detect_column_roles.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from utils import (
    DATA_PROCESSED_DIR,
    DOCS_DIR,
    VISUALIZATIONS_DIR,
    build_city_mapping,
    build_payment_mapping,
    detect_column_roles,
    ensure_directories,
    find_raw_csv,
    get_revenue_column,
    iqr_bounds,
    load_dataset,
    normalize_text_series,
    profile_dataset,
    save_profile,
    standardize_category,
    winsorize_series,
)

logger = logging.getLogger(__name__)

CLEANING_LOG: List[str] = []


def _log(msg: str) -> None:
    CLEANING_LOG.append(msg)
    logger.info(msg)


def inspect_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Step 1: full data understanding."""
    ensure_directories()
    profile = profile_dataset(df)
    roles = detect_column_roles(list(df.columns))
    profile["detected_roles"] = roles

    # Missing heatmap
    plt.figure(figsize=(12, max(6, len(df.columns) * 0.25)))
    sns.heatmap(df.isnull(), cbar=True, yticklabels=False, cmap="viridis")
    plt.title("Missing Value Heatmap")
    plt.tight_layout()
    plt.savefig(VISUALIZATIONS_DIR / "01_missing_value_heatmap.png", dpi=120)
    plt.close()

    # Correlation (numeric only)
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] >= 2:
        plt.figure(figsize=(10, 8))
        sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
        plt.title("Correlation Matrix (Raw Numeric Columns)")
        plt.tight_layout()
        plt.savefig(VISUALIZATIONS_DIR / "02_correlation_matrix_raw.png", dpi=120)
        plt.close()

    save_profile(profile)
    _log(f"Inspection complete: {profile['shape']}, duplicates={profile['duplicate_rows']}")
    return profile


def _impute_numeric(
    df: pd.DataFrame,
    col: str,
    roles: Dict[str, Optional[str]],
    strategy: str = "auto",
) -> None:
    """Impute numeric column with median (skewed) or mean, optionally group-wise."""
    if col not in df.columns:
        return
    series = pd.to_numeric(df[col], errors="coerce")
    missing_before = int(series.isna().sum())
    if missing_before == 0:
        return

    group_col = roles.get("city") or roles.get("cuisine")
    if strategy == "auto":
        skew = series.dropna().skew() if series.notna().sum() > 10 else 0
        strategy = "median" if abs(skew) > 1 else "mean"

    if group_col and group_col in df.columns and df[group_col].notna().sum() > 0:
        if strategy == "median":
            fill = df.groupby(group_col)[col].transform(
                lambda x: pd.to_numeric(x, errors="coerce").median()
            )
        else:
            fill = df.groupby(group_col)[col].transform(
                lambda x: pd.to_numeric(x, errors="coerce").mean()
            )
        global_fill = series.median() if strategy == "median" else series.mean()
        df[col] = series.fillna(fill).fillna(global_fill)
        _log(
            f"Numeric '{col}': group-wise {strategy} by '{group_col}' "
            f"({missing_before} missing imputed)"
        )
    else:
        val = series.median() if strategy == "median" else series.mean()
        df[col] = series.fillna(val)
        _log(f"Numeric '{col}': global {strategy}={val:.4f} ({missing_before} imputed)")


def _impute_categorical(df: pd.DataFrame, col: str, roles: Dict[str, Optional[str]]) -> None:
    if col not in df.columns:
        return
    missing_before = int(df[col].isna().sum() + (df[col].astype(str).str.strip() == "").sum())
    mode_vals = df[col].mode(dropna=True)
    if len(mode_vals):
        fill_val = mode_vals.iloc[0]
        reason = "mode"
    else:
        fill_val = "Unknown"
        reason = "Unknown (no mode)"
    df[col] = df[col].replace("", np.nan).fillna(fill_val)
    _log(f"Categorical '{col}': filled with {reason}='{fill_val}' ({missing_before} affected)")


def fix_datatypes(df: pd.DataFrame, roles: Dict[str, Optional[str]]) -> None:
    """Convert dates, numeric fields, IDs."""
    date_col = roles.get("order_date")
    if date_col and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce", dayfirst=False)
        _log(f"Converted '{date_col}' to datetime")

    time_col = roles.get("order_time")
    if time_col and time_col in df.columns:
        # Parse time strings; combine with date if needed later in FE
        def _parse_time(val):
            if pd.isna(val):
                return np.nan
            try:
                return pd.to_datetime(str(val).strip(), format="%H:%M", errors="coerce").time()
            except Exception:
                return pd.to_datetime(str(val), errors="coerce").time()

        df[time_col] = df[time_col].apply(_parse_time)
        _log(f"Parsed '{time_col}' as time objects")

    numeric_roles = [
        "customer_age",
        "delivery_time",
        "distance",
        "order_value",
        "discount",
        "final_amount",
        "delivery_rating",
        "restaurant_rating",
        "profit_margin",
    ]
    for role in numeric_roles:
        col = roles.get(role)
        if col and col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for role in ["order_id", "customer_id", "restaurant_id", "delivery_partner_id"]:
        col = roles.get(role)
        if col and col in df.columns:
            df[col] = df[col].astype("string")


def fix_invalid_values(df: pd.DataFrame, roles: Dict[str, Optional[str]]) -> None:
    """Correct impossible values with documented rules."""
    rating_cols = [roles.get("delivery_rating"), roles.get("restaurant_rating")]
    for col in rating_cols:
        if col and col in df.columns:
            invalid_high = df[col] > 5
            invalid_low = df[col] < 0
            df.loc[invalid_high, col] = 5
            df.loc[invalid_low, col] = np.nan
            _log(f"'{col}': capped >5 to 5, set <0 to NaN ({invalid_high.sum() + invalid_low.sum()} fixes)")

    dt_col = roles.get("delivery_time")
    if dt_col and dt_col in df.columns:
        neg = df[dt_col] < 0
        df.loc[neg, dt_col] = np.nan
        _log(f"'{dt_col}': set negative delivery times to NaN ({neg.sum()} rows)")

    rev_col = get_revenue_column(roles)
    for col in [roles.get("order_value"), roles.get("final_amount"), rev_col]:
        if col and col in df.columns:
            neg = df[col] < 0
            df.loc[neg, col] = np.nan
            if neg.sum():
                _log(f"'{col}': set negative amounts to NaN ({neg.sum()} rows)")

    age_col = roles.get("customer_age")
    if age_col and age_col in df.columns:
        invalid = (df[age_col] < 10) | (df[age_col] > 100)
        df.loc[invalid, age_col] = np.nan
        _log(f"'{age_col}': ages outside [10,100] set to NaN ({invalid.sum()} rows)")

    dist_col = roles.get("distance")
    if dist_col and dist_col in df.columns:
        invalid = (df[dist_col] < 0) | (df[dist_col] > 100)
        df.loc[invalid, dist_col] = np.nan
        _log(f"'{dist_col}': invalid distance set to NaN ({invalid.sum()} rows)")

    disc_col = roles.get("discount")
    if disc_col and disc_col in df.columns:
        df.loc[df[disc_col] < 0, disc_col] = 0
        df.loc[df[disc_col] > 100, disc_col] = 100
        _log(f"'{disc_col}': discount clipped to [0, 100]")

    margin_col = roles.get("profit_margin")
    if margin_col and margin_col in df.columns:
        # Ratios may exceed 1 in bad data; clip extreme
        df.loc[df[margin_col] < -1, margin_col] = np.nan
        df.loc[df[margin_col] > 1, margin_col] = np.nan
        _log(f"'{margin_col}': extreme margins (<-1 or >1 as ratio) set to NaN")

    # Discount > order value
    ov, fa, dc = roles.get("order_value"), roles.get("final_amount"), roles.get("discount")
    if ov and dc and ov in df.columns and dc in df.columns:
        mask = (df[dc] > df[ov]) & df[ov].notna() & df[dc].notna()
        df.loc[mask, dc] = df.loc[mask, ov]
        _log(f"Discount capped to order value where discount > order ({mask.sum()} rows)")


def standardize_categories(df: pd.DataFrame, roles: Dict[str, Optional[str]]) -> None:
    """Normalize text categories."""
    cat_cols = [
        roles.get("city"),
        roles.get("area"),
        roles.get("customer_gender"),
        roles.get("cuisine"),
        roles.get("payment_mode"),
        roles.get("order_status"),
        roles.get("cancellation_reason"),
        roles.get("order_day"),
    ]
    for col in cat_cols:
        if not col or col not in df.columns:
            continue
        df[col] = normalize_text_series(df[col])

    pay = roles.get("payment_mode")
    if pay and pay in df.columns:
        mapping = build_payment_mapping(df[pay].dropna().unique())
        df[pay] = standardize_category(df[pay], mapping)
        _log(f"Standardized payment modes using {len(mapping)} mappings")

    city = roles.get("city")
    if city and city in df.columns:
        mapping = build_city_mapping(df[city].dropna().unique())
        df[city] = standardize_category(df[city], mapping)
        blank = df[city].astype(str).str.strip() == ""
        df.loc[blank, city] = "Unknown"
        _log(f"Standardized cities; blank -> Unknown")

    status = roles.get("order_status")
    if status and status in df.columns:
        status_map = {
            "delivered": "Delivered",
            "cancelled": "Cancelled",
            "canceled": "Cancelled",
            "pending": "Pending",
            "refunded": "Refunded",
        }
        df[status] = standardize_category(df[status], status_map)

    cancel = roles.get("cancellation_reason")
    if cancel and cancel in df.columns:
        df[cancel] = df[cancel].replace(
            {"None": np.nan, "none": np.nan, "": np.nan, "Nan": np.nan}
        )
        df[cancel] = standardize_category(df[cancel])


def logical_consistency_checks(df: pd.DataFrame, roles: Dict[str, Optional[str]]) -> None:
    """Fix logical contradictions in order lifecycle fields."""
    status = roles.get("order_status")
    cancel = roles.get("cancellation_reason")
    d_rating = roles.get("delivery_rating")
    dt = roles.get("delivery_time")

    if not status or status not in df.columns:
        return

    cancelled = df[status].astype(str).str.lower().str.contains("cancel", na=False)
    delivered = df[status].astype(str).str.lower().eq("delivered")

    # Cancelled orders should not have delivery rating
    if d_rating and d_rating in df.columns:
        mask = cancelled & df[d_rating].notna()
        df.loc[mask, d_rating] = np.nan
        _log(f"Removed delivery ratings on cancelled orders ({mask.sum()} rows)")

    # Cancelled should have null delivery time or keep for analysis — set unrealistic
    if dt and dt in df.columns:
        mask = cancelled & delivered  # impossible combo
        if mask.sum():
            df.loc[mask, status] = "Cancelled"
            _log(f"Resolved status conflicts for cancelled+delivered label ({mask.sum()} rows)")

    # Delivered must have delivery time — impute later; flag missing
    if dt and dt in df.columns:
        missing_dt = delivered & df[dt].isna()
        if missing_dt.sum():
            median_dt = df.loc[delivered, dt].median()
            df.loc[missing_dt, dt] = median_dt
            _log(
                f"Imputed delivery time for delivered orders missing time "
                f"({missing_dt.sum()} rows, median={median_dt})"
            )

    if cancel and cancel in df.columns:
        need_reason = cancelled & df[cancel].isna()
        df.loc[need_reason, cancel] = "Not Specified"
        _log(f"Filled missing cancellation reason on cancelled orders ({need_reason.sum()} rows)")


def handle_duplicates(df: pd.DataFrame, roles: Dict[str, Optional[str]]) -> pd.DataFrame:
    oid = roles.get("order_id")
    before = len(df)
    if oid and oid in df.columns:
        df = df.drop_duplicates(subset=[oid], keep="first")
    else:
        df = df.drop_duplicates(keep="first")
    removed = before - len(df)
    _log(f"Duplicates removed: {removed} (kept first occurrence)")
    return df


def treat_outliers(
    df: pd.DataFrame,
    roles: Dict[str, Optional[str]],
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """IQR-based winsorization with before/after plots."""
    default_cols = [
        roles.get("delivery_time"),
        roles.get("order_value"),
        roles.get("final_amount"),
        roles.get("profit_margin"),
        roles.get("distance"),
    ]
    cols = [c for c in (columns or default_cols) if c and c in df.columns]

    for col in cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) < 50:
            continue
        low, high = iqr_bounds(series)
        before = df[col].copy()

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        sns.boxplot(x=before, ax=axes[0], color="steelblue")
        axes[0].set_title(f"{col} - Before Outlier Treatment")

        df[col] = winsorize_series(pd.to_numeric(df[col], errors="coerce"), low, high)
        sns.boxplot(x=df[col], ax=axes[1], color="seagreen")
        axes[1].set_title(f"{col} - After Winsorization (IQR)")
        plt.tight_layout()
        safe_name = col.replace(" ", "_").lower()
        plt.savefig(VISUALIZATIONS_DIR / f"outlier_{safe_name}_before_after.png", dpi=120)
        plt.close()
        _log(f"Outlier winsorization on '{col}': bounds [{low:.2f}, {high:.2f}]")

    return df


def clean_data(
    df: Optional[pd.DataFrame] = None,
    save: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Full cleaning pipeline.
    Returns cleaned dataframe and inspection profile.
    """
    global CLEANING_LOG
    CLEANING_LOG = []
    ensure_directories()

    if df is None:
        df = load_dataset()

    profile = inspect_dataset(df.copy())
    roles = detect_column_roles(list(df.columns))

    df = handle_duplicates(df, roles)

    fix_datatypes(df, roles)

    # Missing values after type coercion
    numeric_impute = [
        roles.get("customer_age"),
        roles.get("delivery_time"),
        roles.get("distance"),
        roles.get("order_value"),
        roles.get("discount"),
        roles.get("final_amount"),
        roles.get("delivery_rating"),
        roles.get("restaurant_rating"),
        roles.get("profit_margin"),
    ]
    for col in numeric_impute:
        if col and col in df.columns:
            _impute_numeric(df, col, roles)

    categorical_impute = [
        roles.get("city"),
        roles.get("area"),
        roles.get("customer_gender"),
        roles.get("cuisine"),
        roles.get("payment_mode"),
        roles.get("restaurant_name"),
    ]
    for col in categorical_impute:
        if col and col in df.columns:
            _impute_categorical(df, col, roles)

    fix_invalid_values(df, roles)
    standardize_categories(df, roles)
    logical_consistency_checks(df, roles)
    df = treat_outliers(df, roles)

    if save:
        time_col = roles.get("order_time")
        if time_col and time_col in df.columns:
            df[time_col] = df[time_col].apply(
                lambda t: t.strftime("%H:%M")
                if hasattr(t, "strftime")
                else (str(t) if pd.notna(t) else "")
            )
        out_path = DATA_PROCESSED_DIR / "cleaned_food_delivery_data.csv"
        df.to_csv(out_path, index=False)
        _log(f"Saved cleaned data to {out_path}")

        log_path = DOCS_DIR / "cleaning_log.txt"
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(CLEANING_LOG))

    profile["cleaned_shape"] = {"rows": int(df.shape[0]), "columns": int(df.shape[1])}
    return df, profile


if __name__ == "__main__":
    cleaned, _ = clean_data()
    print(f"Cleaning complete: {cleaned.shape}")
