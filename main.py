"""
Master pipeline — Online Food Delivery Analysis
Executes: cleaning → feature engineering → EDA → SQL export
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src on path
SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))

from data_cleaning import clean_data  # noqa: E402
from eda_analysis import run_eda  # noqa: E402
from feature_engineering import engineer_features  # noqa: E402
from sql_export import export_to_mysql, generate_sql_files  # noqa: E402
from utils import DOCS_DIR, detect_column_roles, ensure_directories  # noqa: E402


def generate_data_dictionary(df, roles, path=None):
    """Auto-generate data dictionary markdown."""
    path = path or (DOCS_DIR / "data_dictionary.md")
    lines = [
        "# Data Dictionary — Online Food Delivery Analysis",
        "",
        "Auto-generated from dataset schema and detected semantic roles.",
        "",
        "## Dataset Overview",
        f"- **Rows:** {len(df):,}",
        f"- **Columns:** {len(df.columns)}",
        "",
        "## Semantic Role Mapping",
        "",
        "| Role | Column |",
        "|------|--------|",
    ]
    for role, col in roles.items():
        if col and role != "revenue":
            lines.append(f"| {role} | `{col}` |")
    lines.extend(["", "## Column Definitions", ""])
    for col in df.columns:
        dtype = df[col].dtype
        null_pct = df[col].isnull().mean() * 100
        nunique = df[col].nunique(dropna=True)
        sample = df[col].dropna().head(3).tolist()
        lines.append(f"### `{col}`")
        lines.append(f"- **Data type:** `{dtype}`")
        lines.append(f"- **Missing %:** {null_pct:.2f}%")
        lines.append(f"- **Unique values:** {nunique:,}")
        lines.append(f"- **Sample values:** {sample}")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    print("=" * 60)
    print("Online Food Delivery Analysis — Pipeline Start")
    print("=" * 60)

    ensure_directories()

    print("\n[1/4] Data Cleaning & Preprocessing...")
    cleaned_df, profile = clean_data()
    print(f"      Cleaned shape: {cleaned_df.shape}")

    print("\n[2/4] Feature Engineering...")
    featured_df, roles = engineer_features(cleaned_df)
    print(f"      Featured shape: {featured_df.shape}")

    print("\n[3/4] Exploratory Data Analysis...")
    kpis = run_eda(featured_df)
    for k, v in kpis.items():
        print(f"      {k}: {v}")

    print("\n[4/4] SQL Export & MySQL Load...")
    generate_sql_files(featured_df)
    mysql_ok = export_to_mysql(featured_df)
    print(f"      MySQL export: {'SUCCESS' if mysql_ok else 'SKIPPED (check connection)'}")

    roles = detect_column_roles(list(featured_df.columns))
    dict_path = generate_data_dictionary(featured_df, roles)
    print(f"\nData dictionary: {dict_path}")

    print("\n" + "=" * 60)
    print("Pipeline completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()
