"""
Unit tests for evaluation metrics module.
Verifies FR-014 (MAE), FR-015 (RMSE), and FR-016 (MAPE) mathematical correctness.
"""

import unittest
import numpy as np
import pandas as pd
from src.evaluation import calculate_mae, calculate_rmse, calculate_mape, compare_models


class TestEvaluation(unittest.TestCase):

    def test_mae_exact_values(self):
        y_true = np.array([100, 200, 300])
        y_pred = np.array([110, 190, 320])
        # Errors: |10|, |-10|, |20| -> Mean: 40/3 = 13.33
        mae = calculate_mae(y_true, y_pred)
        self.assertAlmostEqual(mae, 13.33, places=2)

    def test_rmse_exact_values(self):
        y_true = np.array([100, 200, 300])
        y_pred = np.array([110, 200, 280])
        # Errors: 10^2=100, 0^2=0, (-20)^2=400 -> Mean=500/3 -> sqrt=12.91
        rmse = calculate_rmse(y_true, y_pred)
        self.assertAlmostEqual(rmse, 12.91, places=2)

    def test_mape_percentage(self):
        y_true = np.array([100, 200])
        y_pred = np.array([110, 180])
        # |10|/100 = 0.10, |20|/200 = 0.10 -> Average = 0.10 -> 10.0%
        mape = calculate_mape(y_true, y_pred)
        self.assertEqual(mape, 10.0)

    def test_mape_zero_division_guard(self):
        # Even if zeros are present, function shouldn't raise ZeroDivisionError
        y_true = np.array([0, 100])
        y_pred = np.array([10, 110])
        mape = calculate_mape(y_true, y_pred)
        self.assertIsInstance(mape, float)

    def test_model_comparison_format(self):
        evals = {
            "SARIMA": {"mae": 150.0, "rmse": 180.0, "mape": 8.5},
            "XGBoost": {"mae": 120.0, "rmse": 140.0, "mape": 6.2}
        }
        df_comp = compare_models(evals)
        self.assertEqual(len(df_comp), 2)
        # XGBoost should be ranked first because it has lower MAE
        self.assertEqual(df_comp.iloc[0]["Model"], "XGBoost")


if __name__ == "__main__":
    unittest.main()
