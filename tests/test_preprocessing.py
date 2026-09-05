"""
Unit tests for data preprocessing module.
Verifies FR-003 requirements: date conversion, sorting, missing value imputation, outlier detection.
"""

import unittest
import pandas as pd
import numpy as np
from src.preprocessing import preprocess_data, detect_outliers_iqr


class TestPreprocessing(unittest.TestCase):

    def setUp(self):
        # Unsorted with missing value and duplicate date
        self.df = pd.DataFrame({
            "Date": ["2023-03-01", "2023-01-01", "2023-02-01", "2023-01-01"],
            "Tourism_Demand": [3000, 1000, np.nan, 1200]
        })

    def test_chronological_sorting(self):
        cleaned, meta = preprocess_data(self.df)
        dates = pd.to_datetime(cleaned["Date"]).tolist()
        self.assertEqual(dates, sorted(dates))

    def test_missing_value_imputation(self):
        cleaned, meta = preprocess_data(self.df)
        self.assertEqual(cleaned["Tourism_Demand"].isnull().sum(), 0)
        self.assertGreaterEqual(meta["imputed_target_values"], 1)

    def test_duplicate_date_aggregation(self):
        cleaned, meta = preprocess_data(self.df)
        # Duplicate 2023-01-01 should be aggregated
        self.assertEqual(len(cleaned["Date"].unique()), len(cleaned))

    def test_outlier_detection(self):
        # Introduce a large outlier
        data = pd.DataFrame({
            "Date": pd.date_range("2022-01-01", periods=20, freq="MS"),
            "Tourism_Demand": [1000] * 19 + [99999]
        })
        out_df = detect_outliers_iqr(data, "Tourism_Demand")
        self.assertTrue(out_df["Tourism_Demand_is_outlier"].iloc[-1])
        self.assertFalse(out_df["Tourism_Demand_is_outlier"].iloc[0])


if __name__ == "__main__":
    unittest.main()
