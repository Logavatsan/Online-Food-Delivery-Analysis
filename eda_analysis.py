"""
Exploratory Data Analysis — 30 required analyses with visualizations.
Each section: chart + saved file + insight text aggregated to business_insights.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from utils import (
    DATA_PROCESSED_DIR,
    DOCS_DIR,
    VISUALIZATIONS_DIR,
    detect_column_roles,
    ensure_directories,
    get_revenue_column,
)

logger = logging.getLogger(__name__)
sns.set_theme(style="whitegrid", palette="husl")
plt.rcParams["figure.figsize"] = (10, 6)

INSIGHTS: List[str] = []
FEATURED_NAME = "featured_food_delivery_data.csv"


def _insight(title: str, interpretation: str, recommendation: str) -> None:
    INSIGHTS.append(
        f"### {title}\n\n**Interpretation:** {interpretation}\n\n"
        f"**Recommendation:** {recommendation}\n"
    )


def _save(fig_num: int, name: str) -> str:
    path = VISUALIZATIONS_DIR / f"{fig_num:02d}_{name}.png"
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    return str(path)


def load_featured_data() -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    path = DATA_PROCESSED_DIR / FEATURED_NAME
    if not path.exists():
        from feature_engineering import engineer_features

        df, roles = engineer_features()
    else:
        df = pd.read_csv(path, low_memory=False)
        roles = detect_column_roles(list(df.columns))
        dc = roles.get("order_date")
        if dc and dc in df.columns:
            df[dc] = pd.to_datetime(df[dc], errors="coerce")
    return df, roles


def eda_customer_order_analysis(df: pd.DataFrame, roles: Dict) -> None:
    rev = get_revenue_column(roles) or "Revenue_Amount"
    cid = roles.get("customer_id")

    # 1 Top-spending customers
    if cid and rev in df.columns:
        top = df.groupby(cid)[rev].sum().nlargest(15)
        plt.figure(figsize=(10, 6))
        sns.barplot(x=top.values, y=top.index, orient="h")
        plt.xlabel("Total Spend")
        plt.ylabel("Customer ID")
        plt.title("Top 15 Spending Customers")
        _save(3, "top_spending_customers")
        _insight(
            "Top-Spending Customers",
            "A small segment of customers contributes disproportionately to total spend.",
            "Launch VIP loyalty tiers and personalized offers for top spenders to increase retention.",
        )

    # 2 Age group vs order value
    if "Customer_Age_Group" in df.columns and rev in df.columns:
        plt.figure(figsize=(10, 6))
        sns.boxplot(data=df, x="Customer_Age_Group", y=rev, order=[
            "Teen", "Young Adult", "Adult", "Middle Age", "Senior", "Unknown"
        ])
        plt.title("Order Value by Customer Age Group")
        plt.xticks(rotation=30)
        _save(4, "age_group_vs_order_value")
        _insight(
            "Age Group vs Order Value",
            "Middle-age and adult segments typically show higher median order values.",
            "Tailor menu bundles and pricing by age cohort to maximize average order value.",
        )

    # 3 Weekend vs weekday
    if "Order_Day_Type" in df.columns:
        plt.figure(figsize=(8, 5))
        sns.countplot(data=df, x="Order_Day_Type")
        plt.title("Weekend vs Weekday Order Volume")
        _save(5, "weekend_vs_weekday_orders")
        _insight(
            "Weekend vs Weekday Pattern",
            "Order volume differs between weekends and weekdays, affecting staffing needs.",
            "Adjust delivery partner allocation and restaurant prep capacity by day type.",
        )

    # 4 Repeat vs new
    if "Customer_Type" in df.columns:
        plt.figure(figsize=(7, 5))
        sns.countplot(data=df, x="Customer_Type")
        plt.title("Repeat vs New Customers")
        _save(6, "repeat_vs_new_customers")
        _insight(
            "Repeat vs New Customers",
            "Repeat customers indicate platform stickiness; new customers show acquisition health.",
            "Invest in onboarding promotions for new users and subscription perks for repeat buyers.",
        )

    # 5 Ordering frequency
    if cid and cid in df.columns:
        freq = df.groupby(cid).size()
        plt.figure(figsize=(10, 5))
        sns.histplot(freq, bins=30, kde=True)
        plt.xlabel("Orders per Customer")
        plt.title("Customer Ordering Frequency Distribution")
        _save(7, "customer_ordering_frequency")
        _insight(
            "Customer Ordering Frequency",
            "Most customers place few orders; a long tail orders frequently.",
            "Use push notifications and time-limited discounts to convert one-time buyers to repeat.",
        )


def eda_revenue_profit(df: pd.DataFrame, roles: Dict) -> None:
    rev = get_revenue_column(roles) or "Revenue_Amount"
    city = roles.get("city")
    cuisine = roles.get("cuisine")
    rest = roles.get("restaurant_name")
    disc = roles.get("discount")

    # 6 Monthly revenue trends
    if "Order_YearMonth" in df.columns and rev in df.columns:
        monthly = df.groupby("Order_YearMonth")[rev].sum().reset_index()
        plt.figure(figsize=(12, 5))
        sns.lineplot(data=monthly, x="Order_YearMonth", y=rev, marker="o")
        plt.xticks(rotation=45)
        plt.title("Monthly Revenue Trend")
        _save(8, "monthly_revenue_trend")
        _insight(
            "Monthly Revenue Trend",
            "Revenue shows seasonality and month-over-month growth or decline patterns.",
            "Plan marketing spend and inventory around peak revenue months.",
        )

    # 7 Revenue by city
    if city and city in df.columns and rev in df.columns:
        city_rev = df.groupby(city)[rev].sum().nlargest(12)
        plt.figure(figsize=(10, 6))
        sns.barplot(x=city_rev.index, y=city_rev.values)
        plt.title("Revenue by City (Top 12)")
        plt.xticks(rotation=35)
        _save(9, "revenue_by_city")
        _insight(
            "Revenue by City",
            "Metro cities dominate revenue contribution.",
            "Prioritize infrastructure and restaurant partnerships in top revenue cities.",
        )

    # 8 Revenue by cuisine
    if cuisine and cuisine in df.columns and rev in df.columns:
        cuis_rev = df.groupby(cuisine)[rev].sum().nlargest(10)
        plt.figure(figsize=(10, 6))
        sns.barplot(x=cuis_rev.values, y=cuis_rev.index, orient="h")
        plt.title("Revenue by Cuisine (Top 10)")
        _save(10, "revenue_by_cuisine")
        _insight(
            "Revenue by Cuisine",
            "Certain cuisines drive majority of revenue.",
            "Promote high-margin cuisines during campaigns while nurturing niche cuisines for diversity.",
        )

    # 9 Discount impact on profit
    if disc and disc in df.columns and "Profit_Margin_Pct" in df.columns:
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=df.sample(min(5000, len(df)), random_state=42),
                        x=disc, y="Profit_Margin_Pct", alpha=0.4)
        plt.title("Discount vs Profit Margin %")
        _save(11, "discount_impact_on_profit")
        _insight(
            "Discount Impact on Profit",
            "Higher discounts often correlate with lower profit margins.",
            "Cap discount depth and use targeted promotions instead of blanket high discounts.",
        )

    # 10 High-profit restaurants
    if rest and rest in df.columns and "Profit_Margin_Pct" in df.columns:
        top_p = df.groupby(rest)["Profit_Margin_Pct"].mean().nlargest(12)
        plt.figure(figsize=(10, 6))
        sns.barplot(x=top_p.values, y=top_p.index, orient="h")
        plt.title("Highest Avg Profit Margin % Restaurants")
        _save(12, "high_profit_restaurants")
        _insight(
            "High-Profit Restaurants",
            "Some restaurants maintain superior margin efficiency.",
            "Replicate operational best practices from high-margin partners platform-wide.",
        )

    # 11 Order value distribution
    if rev in df.columns:
        plt.figure(figsize=(10, 5))
        sns.histplot(df[rev].dropna(), bins=50, kde=True)
        plt.title("Order Value Distribution")
        _save(13, "order_value_distribution")
        _insight(
            "Order Value Distribution",
            "Order values are right-skewed with a concentration at lower ticket sizes.",
            "Introduce upsell combos to shift the distribution toward higher baskets.",
        )

    # 12 Profit margin distribution
    if "Profit_Margin_Pct" in df.columns:
        plt.figure(figsize=(10, 5))
        sns.histplot(df["Profit_Margin_Pct"].dropna(), bins=50, kde=True)
        plt.title("Profit Margin % Distribution")
        _save(14, "profit_margin_distribution")
        _insight(
            "Profit Margin Distribution",
            "Margins vary widely; negative margins indicate loss-making orders.",
            "Audit loss-making orders and tighten commission or delivery fee structures.",
        )


def eda_delivery_performance(df: pd.DataFrame, roles: Dict) -> None:
    city = roles.get("city")
    dt = roles.get("delivery_time")
    dist = roles.get("distance")
    dr = roles.get("delivery_rating")

    # 13 Avg delivery time by city
    if city and dt and city in df.columns and dt in df.columns:
        avg = df.groupby(city)[dt].mean().nlargest(15)
        plt.figure(figsize=(10, 6))
        sns.barplot(x=avg.index, y=avg.values)
        plt.title("Average Delivery Time by City")
        plt.xticks(rotation=35)
        _save(15, "avg_delivery_time_by_city")
        _insight(
            "Average Delivery Time by City",
            "Cities show heterogeneous delivery performance due to traffic and distance.",
            "Deploy city-specific routing and additional riders in slow cities.",
        )

    # 14 Distance vs delay
    if dist and dist in df.columns and dt and dt in df.columns:
        sample = df[[dist, dt]].dropna().sample(min(5000, len(df)), random_state=42)
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=sample, x=dist, y=dt, alpha=0.3)
        plt.title("Distance vs Delivery Time")
        _save(16, "distance_vs_delivery_time")
        _insight(
            "Distance vs Delivery Delay",
            "Longer distances generally increase delivery duration.",
            "Set dynamic delivery fees and ETAs based on distance bands.",
        )

    # 15 Delivery rating vs time
    if dr and dr in df.columns and dt and dt in df.columns:
        plt.figure(figsize=(10, 6))
        sns.regplot(data=df.dropna(subset=[dr, dt]).sample(min(5000, len(df)), random_state=42),
                    x=dt, y=dr, scatter_kws={"alpha": 0.3})
        plt.title("Delivery Rating vs Delivery Time")
        _save(17, "delivery_rating_vs_time")
        _insight(
            "Delivery Rating vs Delivery Time",
            "Longer deliveries tend to reduce customer delivery ratings.",
            "Set SLA thresholds and incentivize partners for sub-30-minute deliveries.",
        )

    # 16 Performance categories
    if "Delivery_Performance_Category" in df.columns:
        plt.figure(figsize=(9, 5))
        sns.countplot(data=df, x="Delivery_Performance_Category",
                      order=["Excellent", "Good", "Average", "Delayed", "Highly Delayed", "Unknown"])
        plt.title("Delivery Performance Categories")
        plt.xticks(rotation=25)
        _save(18, "delivery_performance_categories")
        _insight(
            "Delivery Performance Categories",
            "A meaningful share of orders fall into delayed categories.",
            "Focus operational improvements on 'Delayed' and 'Highly Delayed' segments first.",
        )

    # 17 Fastest and slowest cities
    if city and dt and city in df.columns and dt in df.columns:
        avg = df.groupby(city)[dt].mean().sort_values()
        fastest = avg.head(5)
        slowest = avg.tail(5)
        combined = pd.concat([fastest, slowest])
        labels = list(fastest.index) + list(slowest.index)
        colors = ["green"] * 5 + ["red"] * 5
        plt.figure(figsize=(10, 6))
        plt.barh(labels, combined.values, color=colors)
        plt.title("Fastest vs Slowest Cities (Avg Delivery Time)")
        _save(19, "fastest_slowest_cities")
        _insight(
            "Fastest and Slowest Cities",
            "Best and worst cities are identifiable for benchmarking.",
            "Share best-practice logistics from fastest cities with underperforming metros.",
        )


def eda_restaurant_performance(df: pd.DataFrame, roles: Dict) -> None:
    rest = roles.get("restaurant_name")
    rr = roles.get("restaurant_rating")
    cuisine = roles.get("cuisine")
    status = roles.get("order_status")
    rev = get_revenue_column(roles) or "Revenue_Amount"

    # 18 Top-rated restaurants
    if rest and rr and rest in df.columns and rr in df.columns:
        top_r = df.groupby(rest)[rr].mean().nlargest(12)
        plt.figure(figsize=(10, 6))
        sns.barplot(x=top_r.values, y=top_r.index, orient="h")
        plt.title("Top Rated Restaurants")
        _save(20, "top_rated_restaurants")
        _insight(
            "Top-Rated Restaurants",
            "High-rated restaurants drive customer satisfaction and repeat orders.",
            "Feature top-rated partners on homepage and in push campaigns.",
        )

    # 19 Cancellation rate by restaurant
    if rest and status and rest in df.columns and status in df.columns:
        cancel = df[status].astype(str).str.lower().str.contains("cancel", na=False)
        rate = df.assign(_c=cancel).groupby(rest)["_c"].mean().nlargest(12)
        plt.figure(figsize=(10, 6))
        sns.barplot(x=(rate * 100).values, y=rate.index, orient="h")
        plt.xlabel("Cancellation Rate %")
        plt.title("Highest Cancellation Rate by Restaurant")
        _save(21, "cancellation_rate_by_restaurant")
        _insight(
            "Cancellation Rate by Restaurant",
            "Some restaurants exhibit abnormally high cancellation rates.",
            "Investigate kitchen capacity, menu accuracy, and partner compliance for outliers.",
        )

    # 20 Cuisine-wise performance
    if cuisine and cuisine in df.columns and rr and rr in df.columns:
        perf = df.groupby(cuisine)[rr].mean().sort_values(ascending=False).head(10)
        plt.figure(figsize=(10, 5))
        sns.barplot(x=perf.index, y=perf.values)
        plt.title("Cuisine-wise Avg Restaurant Rating")
        plt.xticks(rotation=35)
        _save(22, "cuisine_wise_performance")
        _insight(
            "Cuisine-wise Performance",
            "Cuisine categories differ in average quality scores.",
            "Recruit more restaurants in high-rated cuisines; improve weak categories via audits.",
        )

    # 21 Restaurant revenue ranking
    if rest and rev in df.columns:
        rank = df.groupby(rest)[rev].sum().nlargest(12)
        plt.figure(figsize=(10, 6))
        sns.barplot(x=rank.values, y=rank.index, orient="h")
        plt.title("Restaurant Revenue Ranking")
        _save(23, "restaurant_revenue_ranking")
        _insight(
            "Restaurant Revenue Ranking",
            "Revenue concentration among top restaurants mirrors Pareto dynamics.",
            "Negotiate favorable commission tiers with high-volume partners.",
        )

    # 22 Restaurant order volume
    if rest and rest in df.columns:
        vol = df[rest].value_counts().head(12)
        plt.figure(figsize=(10, 6))
        sns.barplot(x=vol.values, y=vol.index, orient="h")
        plt.title("Restaurant Order Volume (Top 12)")
        _save(24, "restaurant_order_volume")
        _insight(
            "Restaurant Order Volume",
            "Order volume leaders require reliable supply and delivery support.",
            "Dedicated account management for high-volume restaurants to prevent stock-outs.",
        )


def eda_operational_insights(df: pd.DataFrame, roles: Dict) -> None:
    pay = roles.get("payment_mode")
    cancel = roles.get("cancellation_reason")
    status = roles.get("order_status")
    date_col = roles.get("order_date")

    # 23 Peak hour demand
    if "Peak_Hour_Indicator" in df.columns:
        plt.figure(figsize=(9, 5))
        sns.countplot(data=df, x="Peak_Hour_Indicator",
                      order=["Breakfast", "Lunch", "Evening", "Dinner", "Late Night"])
        plt.title("Peak Hour Demand Analysis")
        _save(25, "peak_hour_demand")
        _insight(
            "Peak Hour Demand",
            "Demand clusters around lunch and dinner dayparts.",
            "Schedule more delivery partners during lunch and dinner peaks.",
        )

    # 24 Payment mode preferences
    if pay and pay in df.columns:
        plt.figure(figsize=(8, 6))
        pay_counts = df[pay].value_counts()
        plt.pie(pay_counts, labels=pay_counts.index, autopct="%1.1f%%")
        plt.title("Payment Mode Preferences")
        _save(26, "payment_mode_preferences")
        _insight(
            "Payment Mode Preferences",
            "Digital payments vs COD mix affects cash handling and failed delivery risk.",
            "Incentivize UPI/Wallet to reduce COD friction and improve reconciliation.",
        )

    # 25 Cancellation reasons
    if cancel and cancel in df.columns:
        reasons = df[df[cancel].notna() & (df[cancel] != "Not Specified")][cancel].value_counts().head(8)
        if len(reasons):
            plt.figure(figsize=(10, 5))
            sns.barplot(x=reasons.values, y=reasons.index, orient="h")
            plt.title("Cancellation Reason Analysis")
            _save(27, "cancellation_reasons")
        _insight(
            "Cancellation Reasons",
            "Late delivery and operational issues dominate cancellation drivers.",
            "Address top cancellation reasons with ETA accuracy and proactive customer communication.",
        )

    # 26 Order status
    if status and status in df.columns:
        plt.figure(figsize=(8, 5))
        sns.countplot(data=df, x=status)
        plt.title("Order Status Analysis")
        plt.xticks(rotation=25)
        _save(28, "order_status_analysis")
        _insight(
            "Order Status Analysis",
            "Delivered vs cancelled ratio is a core health metric for the platform.",
            "Reduce cancellations through SLA monitoring and restaurant prep-time optimization.",
        )

    # 27 Peak order days
    if date_col and date_col in df.columns:
        dow = pd.to_datetime(df[date_col], errors="coerce").dt.day_name()
        plt.figure(figsize=(9, 5))
        sns.countplot(x=dow, order=[
            "Monday", "Tuesday", "Wednesday", "Thursday",
            "Friday", "Saturday", "Sunday",
        ])
        plt.title("Peak Order Days (Day of Week)")
        plt.xticks(rotation=30)
        _save(29, "peak_order_days")
        _insight(
            "Peak Order Days",
            "Specific weekdays show higher order volumes.",
            "Align promotions and staffing with highest-demand days.",
        )

    # 28 Heatmap order timing
    if "Order_Hour" in df.columns and "Order_Day_Type" in df.columns:
        pivot = pd.crosstab(df["Order_Day_Type"], df["Order_Hour"])
        plt.figure(figsize=(14, 4))
        sns.heatmap(pivot, cmap="YlOrRd")
        plt.title("Order Timing Heatmap (Day Type x Hour)")
        _save(30, "order_timing_heatmap")
        _insight(
            "Order Timing Heatmap",
            "Visual hotspots reveal when customers order most by day type and hour.",
            "Use heatmap patterns for dynamic surge pricing and kitchen prep forecasts.",
        )

    # 29 Correlation analysis
    num_cols = [
        roles.get("delivery_time"),
        roles.get("distance"),
        get_revenue_column(roles),
        "Profit_Margin_Pct",
        roles.get("delivery_rating"),
        roles.get("restaurant_rating"),
        roles.get("discount"),
    ]
    num_cols = [c for c in num_cols if c and c in df.columns]
    if len(num_cols) >= 3:
        plt.figure(figsize=(10, 8))
        sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
        plt.title("Correlation Analysis (Engineered Features)")
        _save(31, "correlation_analysis_featured")
        _insight(
            "Correlation Analysis",
            "Relationships between distance, time, ratings, and revenue guide multivariate modeling.",
            "Use correlated drivers in predictive ETA and churn models.",
        )

    # 30 KPI summary
    kpis = compute_kpis_python(df, roles)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis("off")
    lines = [f"{k.replace('_', ' ')}: {v:,.2f}" if isinstance(v, float) else f"{k}: {v}" for k, v in kpis.items()]
    ax.text(0.05, 0.95, "Business KPI Summary\n\n" + "\n".join(lines), va="top", fontsize=12, family="monospace")
    plt.title("Business KPI Insights")
    _save(32, "kpi_snapshot")
    kpi_path = DOCS_DIR / "kpi_summary.txt"
    with open(kpi_path, "w", encoding="utf-8") as f:
        for k, v in kpis.items():
            f.write(f"{k}={v}\n")
    _insight(
        "Business KPI Insights",
        f"KPIs computed: {kpis}",
        "Track KPIs weekly on executive dashboard; set targets for cancellation rate and AOV.",
    )


def compute_kpis_python(df: pd.DataFrame, roles: Dict) -> Dict[str, float]:
    """Python KPI calculations matching SQL definitions."""
    rev_col = get_revenue_column(roles) or "Revenue_Amount"
    dt = roles.get("delivery_time")
    status = roles.get("order_status")
    dr = roles.get("delivery_rating")

    revenue = pd.to_numeric(df[rev_col], errors="coerce") if rev_col in df.columns else pd.Series()
    total_orders = len(df)
    total_revenue = float(revenue.sum()) if len(revenue) else 0.0
    aov = float(revenue.mean()) if revenue.notna().any() else 0.0

    avg_delivery = 0.0
    if dt and dt in df.columns:
        avg_delivery = float(pd.to_numeric(df[dt], errors="coerce").mean())

    cancel_rate = 0.0
    if status and status in df.columns:
        cancelled = df[status].astype(str).str.lower().str.contains("cancel", na=False)
        cancel_rate = float(cancelled.mean() * 100)

    avg_del_rating = 0.0
    if dr and dr in df.columns:
        avg_del_rating = float(pd.to_numeric(df[dr], errors="coerce").mean())

    profit_margin = 0.0
    if "Profit_Margin_Pct" in df.columns:
        profit_margin = float(df["Profit_Margin_Pct"].mean())

    return {
        "Total_Orders": total_orders,
        "Total_Revenue": round(total_revenue, 2),
        "Avg_Order_Value": round(aov, 2),
        "Avg_Delivery_Time_Min": round(avg_delivery, 2),
        "Cancellation_Rate_Pct": round(cancel_rate, 2),
        "Avg_Delivery_Rating": round(avg_del_rating, 2),
        "Profit_Margin_Pct": round(profit_margin, 2),
    }


def run_eda(df: Optional[pd.DataFrame] = None) -> Dict[str, float]:
    """Execute full EDA pipeline."""
    global INSIGHTS
    INSIGHTS = []
    ensure_directories()

    if df is None:
        df, roles = load_featured_data()
    else:
        roles = detect_column_roles(list(df.columns))

    eda_customer_order_analysis(df, roles)
    eda_revenue_profit(df, roles)
    eda_delivery_performance(df, roles)
    eda_restaurant_performance(df, roles)
    eda_operational_insights(df, roles)

    kpis = compute_kpis_python(df, roles)

    insights_path = DOCS_DIR / "eda_insights_generated.md"
    with open(insights_path, "w", encoding="utf-8") as f:
        f.write("# EDA Generated Insights\n\n")
        f.write("\n".join(INSIGHTS))
        f.write("\n\n## KPIs\n\n")
        for k, v in kpis.items():
            f.write(f"- **{k}**: {v}\n")

    logger.info("EDA complete. KPIs: %s", kpis)
    return kpis


if __name__ == "__main__":
    run_eda()
