"""
Forecasting Controller Module
Coordinates the end-to-end forecasting pipeline: chronological train/test splitting,
model training (SARIMA & XGBoost), performance evaluation, and multi-step future forecasting.
"""

from typing import Dict, Any, Tuple, Optional
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATE_COLUMN, TARGET_COLUMN, TEST_SPLIT_MONTHS
from src.sarima_model import SARIMAForecaster
from src.xgboost_model import XGBoostForecaster
from src.feature_engineering import prepare_xgboost_features
from src.evaluation import evaluate_forecast, compare_models


class ForecastingController:
    """
    Main orchestrator for tourism demand forecasting.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        date_col: str = DATE_COLUMN,
        target_col: str = TARGET_COLUMN,
        test_months: int = TEST_SPLIT_MONTHS
    ):
        self.df = df.copy().sort_values(by=date_col).reset_index(drop=True)
        self.df[date_col] = pd.to_datetime(self.df[date_col])
        self.date_col = date_col
        self.target_col = target_col
        self.test_months = min(test_months, max(3, len(self.df) // 4))

        # Models
        self.sarima_forecaster = SARIMAForecaster()
        self.xgboost_forecaster = XGBoostForecaster()

        # Cache
        self.evaluations: Dict[str, Dict[str, Any]] = {}
        self.test_predictions: Dict[str, pd.Series] = {}
        self.future_forecasts: Dict[str, pd.DataFrame] = {}

    def split_chronological(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Chronological train/test split (TRD Section 15).
        Last `test_months` reserved for testing.
        """
        split_idx = len(self.df) - self.test_months
        train_df = self.df.iloc[:split_idx].copy()
        test_df = self.df.iloc[split_idx:].copy()
        return train_df, test_df

    def train_and_evaluate(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Train both SARIMA and XGBoost on training split and evaluate against test split.

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: (comparison_metrics_df, test_predictions_df)
        """
        train_df, test_df = self.split_chronological()
        y_test = test_df[self.target_col].values

        # 1. Evaluate SARIMA
        train_series = train_df.set_index(self.date_col)[self.target_col]
        sarima_eval = SARIMAForecaster()
        sarima_eval.fit(train_series)
        sarima_test_preds, _, _ = sarima_eval.predict(steps=len(test_df))
        self.test_predictions["SARIMA"] = sarima_test_preds

        self.evaluations["SARIMA"] = evaluate_forecast(
            y_true=y_test,
            y_pred=sarima_test_preds.values,
            model_name="SARIMA"
        )

        # 2. Evaluate XGBoost
        # Feature matrix for chronological train/test
        full_feat_df, feature_names = prepare_xgboost_features(self.df, self.date_col, self.target_col, drop_na=True)
        # Match test dates
        test_dates = set(test_df[self.date_col])
        xgb_train = full_feat_df[~full_feat_df[self.date_col].isin(test_dates)].reset_index(drop=True)
        xgb_test = full_feat_df[full_feat_df[self.date_col].isin(test_dates)].reset_index(drop=True)

        xgb_eval = XGBoostForecaster()
        xgb_eval.fit(xgb_train[feature_names], xgb_train[self.target_col])
        xgb_test_preds = xgb_eval.predict(xgb_test[feature_names])

        xgb_pred_series = pd.Series(xgb_test_preds, index=xgb_test[self.date_col], name="XGBoost_Test")
        self.test_predictions["XGBoost"] = xgb_pred_series

        self.evaluations["XGBoost"] = evaluate_forecast(
            y_true=xgb_test[self.target_col].values,
            y_pred=xgb_test_preds,
            model_name="XGBoost"
        )

        # Comparison DataFrame
        comparison_df = compare_models(self.evaluations)

        # Build test predictions dataframe for visualization
        test_plot_df = pd.DataFrame({
            "Date": test_df[self.date_col].values,
            "Actual": y_test,
            "SARIMA": sarima_test_preds.values[:len(y_test)],
            "XGBoost": xgb_test_preds[:len(y_test)],
        })

        return comparison_df, test_plot_df

    def generate_future_forecast(self, model_name: str = "SARIMA", horizon: int = 12) -> pd.DataFrame:
        """
        Fit model on the full historical dataset and project future demand.

        Args:
            model_name: 'SARIMA' or 'XGBoost'.
            horizon: Number of future periods (e.g. 1, 3, 6, 12).

        Returns:
            pd.DataFrame: Table with columns [Date, Predicted_Demand, Lower_CI, Upper_CI, Model].
        """
        if model_name.upper() == "SARIMA":
            full_series = self.df.set_index(self.date_col)[self.target_col]
            self.sarima_forecaster.fit(full_series)
            preds, lower, upper = self.sarima_forecaster.predict(steps=horizon)
            active_model = "SARIMA"
        else:
            full_feat_df, feature_names = prepare_xgboost_features(self.df, self.date_col, self.target_col, drop_na=True)
            self.xgboost_forecaster.fit(full_feat_df[feature_names], full_feat_df[self.target_col])
            preds, lower, upper = self.xgboost_forecaster.recursive_forecast(
                historical_df=self.df,
                steps=horizon,
                date_col=self.date_col,
                target_col=self.target_col
            )
            active_model = "XGBoost"

        forecast_df = pd.DataFrame({
            "Date": preds.index.strftime("%Y-%m-%d"),
            "Predicted_Demand": preds.values,
            "Lower_CI": lower.values,
            "Upper_CI": upper.values,
            "Model": active_model
        })

        self.future_forecasts[active_model] = forecast_df
        return forecast_df
