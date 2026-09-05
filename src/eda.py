"""
Exploratory Data Analysis (EDA) Module
Calculates descriptive statistics, trend analysis, seasonal variations,
and periodic aggregations for tourism demand data.
"""

from typing import Dict, Any
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATE_COLUMN, TARGET_COLUMN


def compute_statistical_summary(df: pd.DataFrame, col: str = TARGET_COLUMN) -> Dict[str, Any]:
    """
    Compute key descriptive statistics for a numerical series (FR-008).
    """
    if df is None or df.empty or col not in df.columns:
        return {}

    series = pd.to_numeric(df[col], errors="coerce").dropna()
    if series.empty:
        return {}

    mean_val = float(series.mean())
    std_val = float(series.std())
    median_val = float(series.median())
    min_val = float(series.min())
    max_val = float(series.max())
    q25 = float(series.quantile(0.25))
    q75 = float(series.quantile(0.75))
    iqr = q75 - q25
    skew_val = float(series.skew()) if len(series) > 2 else 0.0

    return {
        "count": int(len(series)),
        "mean": round(mean_val, 2),
        "median": round(median_val, 2),
        "std": round(std_val, 2),
        "min": round(min_val, 2),
        "max": round(max_val, 2),
        "q25": round(q25, 2),
        "q75": round(q75, 2),
        "iqr": round(iqr, 2),
        "skewness": round(skew_val, 3),
    }


def analyze_trend(df: pd.DataFrame, date_col: str = DATE_COLUMN, target_col: str = TARGET_COLUMN) -> Dict[str, Any]:
    """
    Analyze the general direction and stability of historical tourism demand (FR-006).

    Classifies trend into: 'Increasing', 'Decreasing', 'Stable', or 'Fluctuating'.
    """
    if df is None or len(df) < 3:
        return {"trend_direction": "Unknown", "slope": 0.0, "total_pct_change": 0.0}

    df_sorted = df.sort_values(by=date_col).copy()
    y = df_sorted[target_col].values
    x = np.arange(len(y))

    # Calculate linear regression slope
    slope, intercept = np.polyfit(x, y, 1)

    # Calculate overall percentage change
    start_avg = np.mean(y[:min(6, len(y))])
    end_avg = np.mean(y[-min(6, len(y)):])
    pct_change = ((end_avg - start_avg) / start_avg) * 100 if start_avg != 0 else 0.0

    # Variation coefficient to check volatility
    cv = np.std(y) / np.mean(y) if np.mean(y) != 0 else 0

    if slope > 25 and pct_change > 10:
        trend_direction = "Increasing"
    elif slope < -25 and pct_change < -10:
        trend_direction = "Decreasing"
    elif cv > 0.35:
        trend_direction = "Fluctuating"
    else:
        trend_direction = "Stable"

    return {
        "trend_direction": trend_direction,
        "slope": round(float(slope), 2),
        "overall_pct_change": round(float(pct_change), 2),
        "coefficient_of_variation": round(float(cv), 3),
        "start_period_avg": round(float(start_avg), 1),
        "end_period_avg": round(float(end_avg), 1),
    }


def analyze_seasonality(df: pd.DataFrame, date_col: str = DATE_COLUMN, target_col: str = TARGET_COLUMN) -> Dict[str, Any]:
    """
    Identify seasonal peaks, troughs, and monthly averages (FR-007).
    """
    if df is None or len(df) < 12:
        return {"has_seasonality": False, "reason": "Insufficient data for 12-month seasonality"}

    df_temp = df.copy()
    df_temp[date_col] = pd.to_datetime(df_temp[date_col])
    df_temp["Month"] = df_temp[date_col].dt.month
    df_temp["Month_Name"] = df_temp[date_col].dt.strftime("%b")

    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly_stats = df_temp.groupby(["Month", "Month_Name"])[target_col].agg(["mean", "median", "std"]).reset_index()
    monthly_stats["Month_Name"] = pd.Categorical(monthly_stats["Month_Name"], categories=month_order, ordered=True)
    monthly_stats = monthly_stats.sort_values("Month").reset_index(drop=True)

    peak_row = monthly_stats.loc[monthly_stats["mean"].idxmax()]
    trough_row = monthly_stats.loc[monthly_stats["mean"].idxmin()]

    overall_mean = df_temp[target_col].mean()
    peak_ratio = peak_row["mean"] / overall_mean if overall_mean > 0 else 1.0
    trough_ratio = trough_row["mean"] / overall_mean if overall_mean > 0 else 1.0

    return {
        "has_seasonality": True,
        "peak_month": peak_row["Month_Name"],
        "peak_demand_mean": round(float(peak_row["mean"]), 1),
        "trough_month": trough_row["Month_Name"],
        "trough_demand_mean": round(float(trough_row["mean"]), 1),
        "peak_to_average_ratio": round(float(peak_ratio), 2),
        "trough_to_average_ratio": round(float(trough_ratio), 2),
        "monthly_averages": {row["Month_Name"]: round(float(row["mean"]), 1) for _, row in monthly_stats.iterrows()}
    }


def get_yearly_demand_summary(df: pd.DataFrame, date_col: str = DATE_COLUMN, target_col: str = TARGET_COLUMN) -> pd.DataFrame:
    """
    Aggregate total and average tourism demand by year with Year-over-Year (YoY) growth.
    """
    df_temp = df.copy()
    df_temp[date_col] = pd.to_datetime(df_temp[date_col])
    df_temp["Year"] = df_temp[date_col].dt.year

    yearly = df_temp.groupby("Year")[target_col].agg(
        Total_Demand="sum",
        Average_Monthly_Demand="mean",
        Max_Demand="max",
        Min_Demand="min",
        Months_Recorded="count"
    ).reset_index()

    yearly["YoY_Growth_Pct"] = yearly["Total_Demand"].pct_change() * 100
    yearly["YoY_Growth_Pct"] = yearly["YoY_Growth_Pct"].round(2)
    return yearly
