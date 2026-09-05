"""
Unit tests for forecasting controller, SARIMA, and XGBoost models.
Verifies FR-009, FR-010, FR-011, FR-012, and FR-013 requirements.
"""

import unittest
import pandas as pd
import numpy as np
from src.forecasting import ForecastingController
from src.sarima_model import SARIMAForecaster
from src.xgboost_model import XGBoostForecaster


class TestForecasting(unittest.TestCase):

    def setUp(self):
        dates = pd.date_range("2020-01-01", periods=36, freq="MS")
        # Synthetic trend + seasonality
        trend = np.linspace(1000, 2000, 36)
        seasonal = np.sin(np.arange(36) * (2 * np.pi / 12)) * 300
        demand = trend + seasonal + 500

        self.df = pd.DataFrame({
            "Date": dates,
            "Tourism_Demand": demand
        })

    def test_chronological_split(self):
        controller = ForecastingController(self.df, test_months=6)
        train_df, test_df = controller.split_chronological()

        self.assertEqual(len(train_df) + len(test_df), len(self.df))
        self.assertEqual(len(test_df), 6)
        self.assertLess(train_df["Date"].max(), test_df["Date"].min())

    def test_sarima_forecaster(self):
        series = self.df.set_index("Date")["Tourism_Demand"]
        sarima = SARIMAForecaster()
        sarima.fit(series)
        preds, lower, upper = sarima.predict(steps=3)

        self.assertEqual(len(preds), 3)
        self.assertEqual(len(lower), 3)
        self.assertEqual(len(upper), 3)
        self.assertTrue(all(preds >= 0))
        self.assertTrue(all(upper >= lower))

    def test_forecasting_controller_e2e(self):
        controller = ForecastingController(self.df, test_months=6)
        comp_df, test_plot_df = controller.train_and_evaluate()

        self.assertIn("SARIMA", comp_df["Model"].values)
        self.assertIn("XGBoost", comp_df["Model"].values)

        # Test future forecasting for 6 months
        f_df = controller.generate_future_forecast(model_name="SARIMA", horizon=6)
        self.assertEqual(len(f_df), 6)
        self.assertIn("Predicted_Demand", f_df.columns)
        self.assertIn("Lower_CI", f_df.columns)
        self.assertIn("Upper_CI", f_df.columns)


if __name__ == "__main__":
    unittest.main()
