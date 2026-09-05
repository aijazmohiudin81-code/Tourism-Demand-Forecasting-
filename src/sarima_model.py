"""
SARIMA Model Module
Implements Seasonal AutoRegressive Integrated Moving Average (SARIMA) forecasting
using statsmodels, supporting chronological fitting, parameter tuning, prediction intervals,
and model persistence.
"""

from typing import Tuple, Dict, Any, Optional
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import SARIMA_CONFIG, DATE_COLUMN, TARGET_COLUMN, DEFAULT_SARIMA_MODEL_PATH

# Check statsmodels availability
try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX, SARIMAXResults
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False


class FallbackSeasonalForecaster:
    """Lightweight seasonal baseline model used as a fallback if statsmodels is unavailable."""
    def __init__(self, seasonal_period: int = 12):
        self.seasonal_period = seasonal_period
        self.seasonal_indices: Dict[int, float] = {}
        self.trend_slope: float = 0.0
        self.trend_intercept: float = 0.0
        self.last_observed_value: float = 0.0
        self.residual_std: float = 0.0

    def fit(self, y: pd.Series, dates: pd.DatetimeIndex):
        n = len(y)
        x = np.arange(n)
        slope, intercept = np.polyfit(x, y.values, 1)
        self.trend_slope = float(slope)
        self.trend_intercept = float(intercept)

        trend_line = slope * x + intercept
        detrended = y.values - trend_line

        # Compute seasonal index per month
        months = dates.month
        month_res = {}
        for m in range(1, 13):
            mask = (months == m)
            month_res[m] = float(np.mean(detrended[mask])) if np.any(mask) else 0.0
        self.seasonal_indices = month_res
        self.last_observed_value = float(y.iloc[-1])
        residuals = y.values - (trend_line + np.array([month_res[m] for m in months]))
        self.residual_std = float(np.std(residuals)) if len(residuals) > 1 else 100.0
        return self

    def predict(self, start_idx: int, end_idx: int, future_dates: pd.DatetimeIndex) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        steps = end_idx - start_idx + 1
        x = np.arange(start_idx, end_idx + 1)
        trend = self.trend_slope * x + self.trend_intercept
        seasonal = np.array([self.seasonal_indices.get(d.month, 0.0) for d in future_dates[:steps]])
        mean_preds = np.maximum(0, trend + seasonal)
        ci_lower = np.maximum(0, mean_preds - 1.96 * self.residual_std)
        ci_upper = mean_preds + 1.96 * self.residual_std
        return mean_preds, ci_lower, ci_upper


class SARIMAForecaster:
    """Wrapper class for SARIMA forecasting pipeline."""

    def __init__(
        self,
        order: Tuple[int, int, int] = None,
        seasonal_order: Tuple[int, int, int, int] = None,
        enforce_stationarity: bool = False,
        enforce_invertibility: bool = False
    ):
        self.order = order or SARIMA_CONFIG["order"]
        self.seasonal_order = seasonal_order or SARIMA_CONFIG["seasonal_order"]
        self.enforce_stationarity = enforce_stationarity
        self.enforce_invertibility = enforce_invertibility
        self.fitted_model: Any = None
        self.training_series: Optional[pd.Series] = None
        self.is_fallback: bool = False

    def fit(self, series: pd.Series) -> "SARIMAForecaster":
        """
        Fit SARIMA on a time-series with a DatetimeIndex.
        """
        if series is None or len(series) < 8:
            raise ValueError(f"Insufficient time-series length ({len(series) if series is not None else 0}) for SARIMA.")

        self.training_series = series.copy()

        if not HAS_STATSMODELS:
            warnings.warn("statsmodels not installed; using FallbackSeasonalForecaster.")
            self.is_fallback = True
            self.fitted_model = FallbackSeasonalForecaster(seasonal_period=self.seasonal_order[3])
            self.fitted_model.fit(series, series.index)
            return self

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = SARIMAX(
                    series,
                    order=self.order,
                    seasonal_order=self.seasonal_order,
                    enforce_stationarity=self.enforce_stationarity,
                    enforce_invertibility=self.enforce_invertibility,
                )
                self.fitted_model = model.fit(disp=False, maxiter=200)
                self.is_fallback = False
        except Exception as err:
            warnings.warn(f"SARIMA primary convergence failed ({err}); attempting simpler order (1, 1, 0)x(0, 1, 0, 12).")
            try:
                model = SARIMAX(series, order=(1, 1, 0), seasonal_order=(0, 1, 0, 12))
                self.fitted_model = model.fit(disp=False, maxiter=100)
                self.is_fallback = False
            except Exception:
                warnings.warn("SARIMA secondary fitting failed; switching to seasonal baseline.")
                self.is_fallback = True
                self.fitted_model = FallbackSeasonalForecaster(seasonal_period=12)
                self.fitted_model.fit(series, series.index)

        return self

    def predict(self, steps: int = 12) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Generate out-of-sample forecasts and 95% confidence intervals.

        Returns:
            Tuple[pd.Series, pd.Series, pd.Series]: (forecast_mean, conf_lower, conf_upper)
        """
        if self.fitted_model is None or self.training_series is None:
            raise RuntimeError("Model must be fitted before predicting.")

        last_date = self.training_series.index[-1]
        freq = pd.infer_freq(self.training_series.index) or "MS"
        future_dates = pd.date_range(start=last_date, periods=steps + 1, freq=freq)[1:]

        if self.is_fallback:
            n = len(self.training_series)
            preds, lower, upper = self.fitted_model.predict(n, n + steps - 1, future_dates)
            forecast_mean = pd.Series(preds, index=future_dates, name="SARIMA_Forecast")
            conf_lower = pd.Series(lower, index=future_dates, name="Lower_CI")
            conf_upper = pd.Series(upper, index=future_dates, name="Upper_CI")
        else:
            forecast_res = self.fitted_model.get_forecast(steps=steps)
            forecast_mean = forecast_res.predicted_mean
            forecast_mean.index = future_dates
            forecast_mean.name = "SARIMA_Forecast"

            conf_int = forecast_res.conf_int(alpha=0.05)
            conf_int.index = future_dates
            conf_lower = np.maximum(0, conf_int.iloc[:, 0])
            conf_lower.name = "Lower_CI"
            conf_upper = conf_int.iloc[:, 1]
            conf_upper.name = "Upper_CI"

        forecast_mean = np.maximum(0, forecast_mean).round()
        conf_lower = np.maximum(0, conf_lower).round()
        conf_upper = np.maximum(0, conf_upper).round()

        return forecast_mean, conf_lower, conf_upper

    def predict_in_sample(self, start: int, end: int) -> pd.Series:
        """Predict within historical data range for evaluation."""
        if self.fitted_model is None or self.training_series is None:
            raise RuntimeError("Model must be fitted first.")

        if self.is_fallback:
            dates = self.training_series.index[start:end+1]
            preds, _, _ = self.fitted_model.predict(start, end, dates)
            return pd.Series(preds, index=dates, name="SARIMA_InSample")
        else:
            in_sample_preds = self.fitted_model.predict(start=start, end=end)
            return pd.Series(np.maximum(0, in_sample_preds).round(), index=self.training_series.index[start:end+1])

    def save(self, filepath: Optional[Path] = None):
        """Persist fitted model to disk."""
        target = Path(filepath or DEFAULT_SARIMA_MODEL_PATH)
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)

    @classmethod
    def load(cls, filepath: Optional[Path] = None) -> "SARIMAForecaster":
        """Load persisted model from disk."""
        target = Path(filepath or DEFAULT_SARIMA_MODEL_PATH)
        if not target.exists():
            raise FileNotFoundError(f"Model file not found at {target}")
        return joblib.load(target)
