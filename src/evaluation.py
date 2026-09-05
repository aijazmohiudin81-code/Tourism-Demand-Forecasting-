"""
Evaluation Module
Calculates standard time-series forecasting performance metrics:
Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and
Mean Absolute Percentage Error (MAPE).
"""

from typing import Dict, Any, Union
import numpy as np
import pandas as pd


def calculate_mae(y_true: Union[np.ndarray, pd.Series], y_pred: Union[np.ndarray, pd.Series]) -> float:
    """
    Calculate Mean Absolute Error (FR-014).
    MAE = (1/n) * sum(|y_true - y_pred|)
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return round(float(np.mean(np.abs(y_t - y_p))), 2)


def calculate_rmse(y_true: Union[np.ndarray, pd.Series], y_pred: Union[np.ndarray, pd.Series]) -> float:
    """
    Calculate Root Mean Squared Error (FR-015).
    RMSE = sqrt((1/n) * sum((y_true - y_pred)^2))
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return round(float(np.sqrt(np.mean((y_t - y_p) ** 2))), 2)


def calculate_mape(y_true: Union[np.ndarray, pd.Series], y_pred: Union[np.ndarray, pd.Series]) -> float:
    """
    Calculate Mean Absolute Percentage Error in percentage (FR-016).
    Protects against division by zero by filtering out zero or near-zero true values.
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)

    # Filter out actual values close to zero to prevent extreme distortion
    mask = np.abs(y_t) > 1e-5
    if not np.any(mask):
        return 0.0

    mape_val = np.mean(np.abs((y_t[mask] - y_p[mask]) / y_t[mask])) * 100.0
    return round(float(mape_val), 2)


def evaluate_forecast(y_true: Union[np.ndarray, pd.Series], y_pred: Union[np.ndarray, pd.Series], model_name: str = "Model") -> Dict[str, Any]:
    """
    Compute full evaluation metrics dictionary for a single forecasting model.
    """
    mae = calculate_mae(y_true, y_pred)
    rmse = calculate_rmse(y_true, y_pred)
    mape = calculate_mape(y_true, y_pred)

    return {
        "model_name": model_name,
        "mae": mae,
        "rmse": rmse,
        "mape": mape
    }


def compare_models(evaluations: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """
    Format a comparison table for multiple forecasting models (FR-017).

    Args:
        evaluations: Dict mapping model name to its metrics dictionary.

    Returns:
        pd.DataFrame formatted with Model, MAE, RMSE, MAPE.
    """
    records = []
    for model_name, metrics in evaluations.items():
        records.append({
            "Model": model_name,
            "MAE": metrics.get("mae", 0.0),
            "RMSE": metrics.get("rmse", 0.0),
            "MAPE (%)": metrics.get("mape", 0.0),
        })

    df_comp = pd.DataFrame(records)
    if not df_comp.empty and "MAE" in df_comp.columns:
        df_comp = df_comp.sort_values(by="MAE").reset_index(drop=True)
    return df_comp
