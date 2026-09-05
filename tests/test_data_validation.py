"""
Unit tests for data validation module.
Verifies FR-002, FR-024, FR-025, and FR-026 requirements.
"""

import unittest
import pandas as pd
from src.data_validation import validate_dataset


class TestDataValidation(unittest.TestCase):

    def setUp(self):
        # Create a valid sample dataframe
        dates = pd.date_range("2022-01-01", periods=24, freq="MS")
        self.valid_df = pd.DataFrame({
            "Date": [d.strftime("%Y-%m-%d") for d in dates],
            "Tourism_Demand": [1000 + i * 50 for i in range(24)],
            "Destination": ["Pune"] * 24
        })

    def test_valid_dataset(self):
        result = validate_dataset(self.valid_df)
        self.assertTrue(result["is_valid"])
        self.assertEqual(len(result["errors"]), 0)

    def test_missing_required_column(self):
        # Drop Tourism_Demand column
        invalid_df = self.valid_df.drop(columns=["Tourism_Demand"])
        result = validate_dataset(invalid_df)
        self.assertFalse(result["is_valid"])
        self.assertTrue(any("Tourism_Demand" in err for err in result["errors"]))

    def test_insufficient_records(self):
        # FR-026: Insufficient data (< 12 records)
        short_df = self.valid_df.head(5)
        result = validate_dataset(short_df, min_records=12)
        self.assertFalse(result["is_valid"])
        self.assertTrue(any("Insufficient" in err for err in result["errors"]))

    def test_non_numeric_demand(self):
        bad_df = self.valid_df.copy()
        bad_df["Tourism_Demand"] = bad_df["Tourism_Demand"].astype(object)
        bad_df.loc[0, "Tourism_Demand"] = "NOT_A_NUMBER"
        result = validate_dataset(bad_df)
        self.assertFalse(result["is_valid"])
        self.assertTrue(any("non-numeric" in err for err in result["errors"]))

    def test_invalid_date_format(self):
        bad_df = self.valid_df.copy()
        bad_df.loc[1, "Date"] = "invalid-date-string"
        result = validate_dataset(bad_df)
        self.assertFalse(result["is_valid"])
        self.assertTrue(any("invalid date" in err.lower() for err in result["errors"]))


if __name__ == "__main__":
    unittest.main()
