"""
Feature Engineering Module
Constructs calendar features, lag features, rolling statistics, and cyclical indicators
specifically for machine learning (XGBoost) time-series forecasting in Jammu & Kashmir (J&K).
"""

from typing import List, Tuple
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATE_COLUMN, TARGET_COLUMN, LAG_FEATURES, ROLLING_WINDOWS


def create_time_features(df: pd.DataFrame, date_col: str = DATE_COLUMN) -> pd.DataFrame:
    """Extract calendar and cyclical date features from the datetime column."""
    df_feat = df.copy()
    dt = pd.to_datetime(df_feat[date_col])

    df_feat["Year"] = dt.dt.year
    df_feat["Month"] = dt.dt.month
    df_feat["Quarter"] = dt.dt.quarter
    df_feat["DayOfWeek"] = dt.dt.dayofweek
    df_feat["DayOfYear"] = dt.dt.dayofyear

    # Cyclical trigonometric encodings
    df_feat["Month_Sin"] = np.sin(2 * np.pi * df_feat["Month"] / 12.0)
    df_feat["Month_Cos"] = np.cos(2 * np.pi * df_feat["Month"] / 12.0)
    df_feat["Quarter_Sin"] = np.sin(2 * np.pi * df_feat["Quarter"] / 4.0)
    df_feat["Quarter_Cos"] = np.cos(2 * np.pi * df_feat["Quarter"] / 4.0)

    return df_feat


def create_lag_features(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    lags: List[int] = None
) -> pd.DataFrame:
    """Generate past historical lag values: Demand(t-k)."""
    if lags is None:
        lags = LAG_FEATURES

    df_feat = df.copy()
    for lag in lags:
        df_feat[f"Lag_{lag}"] = df_feat[target_col].shift(lag)

    return df_feat


def create_rolling_features(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    windows: List[int] = None
) -> pd.DataFrame:
    """
    Calculate rolling statistical features.
    To prevent lookahead leakage, rolling stats use .shift(1).
    """
    if windows is None:
        windows = ROLLING_WINDOWS

    df_feat = df.copy()
    shifted_target = df_feat[target_col].shift(1)

    for w in windows:
        df_feat[f"Rolling_Mean_{w}"] = shifted_target.rolling(window=w, min_periods=1).mean()
        df_feat[f"Rolling_Std_{w}"] = shifted_target.rolling(window=w, min_periods=1).std().fillna(0)

    return df_feat


def prepare_xgboost_features(
    df: pd.DataFrame,
    date_col: str = DATE_COLUMN,
    target_col: str = TARGET_COLUMN,
    drop_na: bool = True
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Assemble the complete feature matrix for XGBoost.
    """
    df_feat = df.copy()
    df_feat = df_feat.sort_values(by=date_col).reset_index(drop=True)

    # 1. Calendar & Cyclical
    df_feat = create_time_features(df_feat, date_col=date_col)

    # 2. Lag Features
    df_feat = create_lag_features(df_feat, target_col=target_col)

    # 3. Rolling Features
    df_feat = create_rolling_features(df_feat, target_col=target_col)

    feature_cols = [
        "Year", "Month", "Quarter", "DayOfWeek",
        "Month_Sin", "Month_Cos", "Quarter_Sin", "Quarter_Cos"
    ]

    for lag in LAG_FEATURES:
        feature_cols.append(f"Lag_{lag}")

    for w in ROLLING_WINDOWS:
        feature_cols.append(f"Rolling_Mean_{w}")
        feature_cols.append(f"Rolling_Std_{w}")

    # Optional columns
    if "Holiday" in df_feat.columns:
        df_feat["Is_Holiday"] = (df_feat["Holiday"].astype(str).str.lower().isin(["yes", "1", "true"])).astype(int)
        feature_cols.append("Is_Holiday")

    for opt_num in ["Temperature", "Snowfall_cm", "Rainfall", "Hotel_Occupancy"]:
        if opt_num in df_feat.columns and pd.api.types.is_numeric_dtype(df_feat[opt_num]):
            df_feat[f"{opt_num}_Lag1"] = df_feat[opt_num].shift(1).bfill()
            feature_cols.append(f"{opt_num}_Lag1")

    if drop_na:
        df_clean = df_feat.dropna(subset=feature_cols).reset_index(drop=True)
    else:
        df_clean = df_feat

    return df_clean, feature_cols
