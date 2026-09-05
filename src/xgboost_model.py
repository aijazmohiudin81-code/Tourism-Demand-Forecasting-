"""
XGBoost Model Module
Implements gradient-boosted decision tree time-series forecasting.
Uses XGBoost with an automatic fallback to Scikit-learn's GradientBoostingRegressor
if XGBoost is not yet installed in the student's Python environment.
"""

from typing import List, Tuple, Dict, Any, Optional
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import joblib
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import XGBOOST_CONFIG, DEFAULT_XGBOOST_MODEL_PATH, DATE_COLUMN, TARGET_COLUMN
from src.feature_engineering import prepare_xgboost_features, create_time_features

# Check XGBoost availability
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    from sklearn.ensemble import HistGradientBoostingRegressor


class XGBoostForecaster:
    """Wrapper class for XGBoost time-series regression and recursive forecasting."""

    def __init__(self, **hyperparams):
        self.params = {**XGBOOST_CONFIG, **hyperparams}
        self.feature_names: List[str] = []
        self.fitted_model: Any = None
        self.is_sklearn_fallback: bool = not HAS_XGBOOST
        self.last_historical_data: Optional[pd.DataFrame] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "XGBoostForecaster":
        """
        Train the gradient boosted tree model.
        """
        if X is None or y is None or len(X) == 0:
            raise ValueError("Training data cannot be empty.")

        self.feature_names = list(X.columns)
        X_clean = X.copy().fillna(0)

        if HAS_XGBOOST:
            self.fitted_model = xgb.XGBRegressor(
                n_estimators=self.params.get("n_estimators", 100),
                max_depth=self.params.get("max_depth", 5),
                learning_rate=self.params.get("learning_rate", 0.05),
                subsample=self.params.get("subsample", 0.8),
                colsample_bytree=self.params.get("colsample_bytree", 0.8),
                random_state=self.params.get("random_state", 42),
            )
            self.fitted_model.fit(X_clean, y)
            self.is_sklearn_fallback = False
        else:
            warnings.warn("XGBoost library not found. Falling back to Scikit-Learn HistGradientBoostingRegressor.")
            self.fitted_model = HistGradientBoostingRegressor(
                max_iter=self.params.get("n_estimators", 100),
                max_depth=self.params.get("max_depth", 5),
                learning_rate=self.params.get("learning_rate", 0.05),
                random_state=self.params.get("random_state", 42),
            )
            self.fitted_model.fit(X_clean, y)
            self.is_sklearn_fallback = True

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Generate point predictions for a feature matrix."""
        if self.fitted_model is None:
            raise RuntimeError("Model must be fitted before predicting.")
        X_mat = X[self.feature_names].copy().fillna(0)
        preds = self.fitted_model.predict(X_mat)
        return np.maximum(0, np.round(preds))

    def get_feature_importances(self) -> pd.DataFrame:
        """Return feature importance rankings."""
        if self.fitted_model is None:
            return pd.DataFrame()

        if hasattr(self.fitted_model, "feature_importances_"):
            importances = self.fitted_model.feature_importances_
        else:
            # Fallback uniform importances if model doesn't expose it directly
            importances = np.ones(len(self.feature_names)) / len(self.feature_names)

        fi_df = pd.DataFrame({
            "Feature": self.feature_names,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False).reset_index(drop=True)
        return fi_df

    def recursive_forecast(
        self,
        historical_df: pd.DataFrame,
        steps: int = 12,
        date_col: str = DATE_COLUMN,
        target_col: str = TARGET_COLUMN
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Generate multi-step out-of-sample forecast iteratively updating lags and rolling stats.

        Returns:
            Tuple[pd.Series, pd.Series, pd.Series]: (predictions, lower_bounds, upper_bounds)
        """
        if self.fitted_model is None:
            raise RuntimeError("Model must be fitted before generating recursive forecasts.")

        working_df = historical_df.copy().sort_values(by=date_col).reset_index(drop=True)
        working_df[date_col] = pd.to_datetime(working_df[date_col])

        last_date = working_df[date_col].iloc[-1]
        freq = pd.infer_freq(working_df[date_col]) or "MS"
        future_dates = pd.date_range(start=last_date, periods=steps + 1, freq=freq)[1:]

        predictions: List[float] = []

        for f_date in future_dates:
            # Build current feature row by temporarily appending row with f_date
            temp_row = {col: np.nan for col in working_df.columns}
            temp_row[date_col] = f_date
            temp_row[target_col] = np.nan

            # Inherit last known values for external factors (weather, destination, season)
            for c in working_df.columns:
                if c not in [date_col, target_col]:
                    temp_row[c] = working_df[c].iloc[-1]

            temp_df = pd.concat([working_df, pd.DataFrame([temp_row])], ignore_index=True)
            feat_df, _ = prepare_xgboost_features(temp_df, date_col=date_col, target_col=target_col, drop_na=False)

            current_features = feat_df.iloc[-1:][self.feature_names].copy().fillna(0)
            # Predict next step
            pred_val = float(self.predict(current_features)[0])
            predictions.append(pred_val)

            # Update working_df with the predicted value for subsequent steps
            temp_row[target_col] = pred_val
            working_df = pd.concat([working_df, pd.DataFrame([temp_row])], ignore_index=True)

        forecast_series = pd.Series(predictions, index=future_dates, name="XGBoost_Forecast")

        # Estimate empirical prediction interval (~10% growing uncertainty per step)
        hist_std = float(historical_df[target_col].std()) if target_col in historical_df else 500.0
        step_factors = np.linspace(1.0, 1.5, steps)
        lower_series = pd.Series(np.maximum(0, forecast_series.values - 1.96 * (hist_std * 0.4 * step_factors)), index=future_dates, name="Lower_CI")
        upper_series = pd.Series(forecast_series.values + 1.96 * (hist_std * 0.4 * step_factors), index=future_dates, name="Upper_CI")

        return forecast_series.round(), lower_series.round(), upper_series.round()

    def save(self, filepath: Optional[Path] = None):
        """Persist model to disk."""
        target = Path(filepath or DEFAULT_XGBOOST_MODEL_PATH)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)

    @classmethod
    def load(cls, filepath: Optional[Path] = None) -> "XGBoostForecaster":
        """Load persisted model from disk."""
        target = Path(filepath or DEFAULT_XGBOOST_MODEL_PATH)
        if not target.exists():
            raise FileNotFoundError(f"Model file not found at {target}")
        return joblib.load(target)
