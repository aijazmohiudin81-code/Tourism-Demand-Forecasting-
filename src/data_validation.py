"""
Data Validation Module
Validates datasets against project requirements: required columns, data types,
missing values, duplicate timestamps, valid dates, and sufficient historical observations.
"""

from typing import Dict, Any, List
import pandas as pd
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import REQUIRED_COLUMNS, DATE_COLUMN, TARGET_COLUMN


def validate_dataset(df: pd.DataFrame, min_records: int = 12) -> Dict[str, Any]:
    """
    Perform comprehensive dataset validation.

    Args:
        df: Input pandas DataFrame.
        min_records: Minimum required historical observations for meaningful forecasting.

    Returns:
        Dict[str, Any]: Validation report containing:
            - is_valid (bool): Overall validation status.
            - errors (List[str]): List of blocking issues.
            - warnings (List[str]): Non-blocking warnings.
            - summary (Dict[str, Any]): Detailed check results.
    """
    errors: List[str] = []
    warnings: List[str] = []
    summary: Dict[str, Any] = {}

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return {
            "is_valid": False,
            "errors": ["Dataset is empty or not a valid DataFrame."],
            "warnings": [],
            "summary": {"record_count": 0}
        }

    total_rows = len(df)
    summary["record_count"] = total_rows
    summary["column_count"] = len(df.columns)
    summary["columns"] = list(df.columns)

    # 1. Check Required Columns
    missing_required = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    summary["missing_required_columns"] = missing_required
    if missing_required:
        errors.append(f"Missing required column(s): {', '.join(missing_required)}")

    # 2. Check Record Count (FR-026: Insufficient Data)
    if total_rows < min_records:
        errors.append(
            f"Insufficient historical observations: Found {total_rows} rows, but at least "
            f"{min_records} are required to generate reliable forecasts."
        )

    # 3. Target Column Validation (Tourism_Demand)
    if TARGET_COLUMN in df.columns:
        null_target_count = int(df[TARGET_COLUMN].isnull().sum())
        summary["target_null_count"] = null_target_count
        if null_target_count > 0:
            errors.append(f"Target column '{TARGET_COLUMN}' contains {null_target_count} missing/null values.")

        # Check numeric type
        if not pd.api.types.is_numeric_dtype(df[TARGET_COLUMN]):
            # Try converting to numeric
            converted = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
            invalid_numerics = int(converted.isnull().sum()) - null_target_count
            if invalid_numerics > 0:
                errors.append(f"Column '{TARGET_COLUMN}' has {invalid_numerics} non-numeric values.")
            else:
                warnings.append(f"Column '{TARGET_COLUMN}' has object type but can be safely cast to numeric.")
        else:
            # Check for negative values in demand
            negative_count = int((df[TARGET_COLUMN] < 0).sum())
            if negative_count > 0:
                warnings.append(f"Column '{TARGET_COLUMN}' contains {negative_count} negative values.")

    # 4. Date Column Validation
    if DATE_COLUMN in df.columns:
        null_date_count = int(df[DATE_COLUMN].isnull().sum())
        summary["date_null_count"] = null_date_count
        if null_date_count > 0:
            errors.append(f"Date column '{DATE_COLUMN}' contains {null_date_count} null/empty values.")

        # Check parseability
        converted_dates = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
        invalid_dates = int(converted_dates.isnull().sum()) - null_date_count
        summary["invalid_date_count"] = invalid_dates
        if invalid_dates > 0:
            errors.append(f"Date column '{DATE_COLUMN}' contains {invalid_dates} invalid date strings.")

        # Check duplicate dates
        duplicate_dates = int(df[DATE_COLUMN].duplicated().sum())
        summary["duplicate_dates_count"] = duplicate_dates
        if duplicate_dates > 0:
            warnings.append(f"Found {duplicate_dates} duplicate date entries. Aggregation or deduplication will be applied.")

    # 5. General Missing Values Across Columns
    total_nulls = int(df.isnull().sum().sum())
    summary["total_missing_values"] = total_nulls
    if total_nulls > 0:
        null_breakdown = {col: int(cnt) for col, cnt in df.isnull().sum().items() if cnt > 0}
        summary["missing_by_column"] = null_breakdown
        warnings.append(f"Dataset contains {total_nulls} total missing values across columns: {null_breakdown}.")

    # 6. Overall Duplicate Rows
    exact_duplicates = int(df.duplicated().sum())
    summary["duplicate_rows_count"] = exact_duplicates
    if exact_duplicates > 0:
        warnings.append(f"Dataset contains {exact_duplicates} exact duplicate rows.")

    is_valid = len(errors) == 0

    return {
        "is_valid": is_valid,
        "errors": errors,
        "warnings": warnings,
        "summary": summary,
    }
