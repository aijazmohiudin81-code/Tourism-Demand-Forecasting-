"""
Data Preprocessing Module
Handles date parsing, chronological sorting, deduplication, missing value imputation,
outlier detection, and regular time-series formatting.
"""

from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATE_COLUMN, TARGET_COLUMN


def detect_outliers_iqr(df: pd.DataFrame, col: str = TARGET_COLUMN) -> pd.DataFrame:
    """
    Detect statistical outliers in a numerical column using the Interquartile Range (IQR) method.

    Returns:
        DataFrame with an additional boolean column '{col}_is_outlier'.
    """
    df_out = df.copy()
    if col not in df_out.columns or not pd.api.types.is_numeric_dtype(df_out[col]):
        return df_out

    q1 = df_out[col].quantile(0.25)
    q3 = df_out[col].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    df_out[f"{col}_is_outlier"] = (df_out[col] < lower_bound) | (df_out[col] > upper_bound)
    return df_out


def preprocess_data(
    df: pd.DataFrame,
    date_col: str = DATE_COLUMN,
    target_col: str = TARGET_COLUMN,
    freq: str = "MS"
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Preprocess raw tourism dataset into a cleaned, chronologically ordered time-series.

    Steps:
        1. Parse date column to datetime.
        2. Remove exact duplicates.
        3. Sort chronologically.
        4. Cast target column to numeric and impute missing values.
        5. If duplicate dates exist, aggregate numerical columns.
        6. Impute other numeric features if present.
        7. Tag outliers.

    Returns:
        Tuple[pd.DataFrame, Dict[str, Any]]: Preprocessed DataFrame and metadata summary.
    """
    if df is None or df.empty:
        raise ValueError("Cannot preprocess an empty DataFrame.")

    if date_col not in df.columns or target_col not in df.columns:
        raise KeyError(f"Required columns '{date_col}' and/or '{target_col}' missing.")

    cleaned = df.copy()
    meta: Dict[str, Any] = {}

    # 1. Parse dates and drop invalid date rows
    initial_rows = len(cleaned)
    cleaned[date_col] = pd.to_datetime(cleaned[date_col], errors="coerce")
    cleaned = cleaned.dropna(subset=[date_col])
    meta["dropped_invalid_dates"] = initial_rows - len(cleaned)

    # 2. Handle duplicates & sort chronologically
    dup_rows = cleaned.duplicated().sum()
    if dup_rows > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    meta["dropped_duplicates"] = int(dup_rows)

    cleaned = cleaned.sort_values(by=date_col).reset_index(drop=True)

    # 3. Handle target variable conversion & missing values
    cleaned[target_col] = pd.to_numeric(cleaned[target_col], errors="coerce")
    null_target_count = cleaned[target_col].isnull().sum()
    if null_target_count > 0:
        # Time-series linear interpolation followed by ffill and bfill
        cleaned[target_col] = cleaned[target_col].interpolate(method="linear").ffill().bfill()
        meta["imputed_target_values"] = int(null_target_count)
    else:
        meta["imputed_target_values"] = 0

    # 4. If same date appears multiple times, aggregate by date
    if cleaned[date_col].duplicated().any():
        agg_rules = {}
        for col in cleaned.columns:
            if col == date_col:
                continue
            if col == target_col:
                agg_rules[col] = "sum"
            elif pd.api.types.is_numeric_dtype(cleaned[col]):
                agg_rules[col] = "mean"
            else:
                agg_rules[col] = "first"
        cleaned = cleaned.groupby(date_col, as_index=False).agg(agg_rules)
        meta["aggregated_duplicate_dates"] = True
    else:
        meta["aggregated_duplicate_dates"] = False

    # 5. Impute other numeric columns if present
    for col in cleaned.columns:
        if col not in [date_col, target_col] and pd.api.types.is_numeric_dtype(cleaned[col]):
            if cleaned[col].isnull().any():
                cleaned[col] = cleaned[col].interpolate(method="linear").ffill().bfill()

    # 6. Detect outliers
    cleaned = detect_outliers_iqr(cleaned, target_col)
    meta["outliers_detected"] = int(cleaned[f"{target_col}_is_outlier"].sum())

    meta["final_rows"] = len(cleaned)
    meta["date_range"] = (
        cleaned[date_col].min().strftime("%Y-%m-%d"),
        cleaned[date_col].max().strftime("%Y-%m-%d")
    )

    return cleaned, meta
