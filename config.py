"""
Tourism Demand Forecasting (Jammu & Kashmir - J&K)
Configuration Module
Centralized project configuration settings, file paths, model parameters, and schema definitions.
"""

from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"

MODELS_DIR = PROJECT_ROOT / "models"
SARIMA_MODEL_DIR = MODELS_DIR / "sarima"
XGBOOST_MODEL_DIR = MODELS_DIR / "xgboost"

DATABASE_DIR = PROJECT_ROOT / "database"
DB_PATH = DATABASE_DIR / "tourism.db"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FORECASTS_DIR = OUTPUTS_DIR / "forecasts"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"

# Default File Paths
DEFAULT_RAW_DATA_PATH = RAW_DATA_DIR / "tourism_data.csv"
DEFAULT_PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "processed_tourism_data.csv"
DEFAULT_SAMPLE_DATA_PATH = SAMPLE_DATA_DIR / "sample_tourism_data.csv"
DEFAULT_FORECAST_OUTPUT_PATH = FORECASTS_DIR / "forecast_results.csv"
DEFAULT_SARIMA_MODEL_PATH = SARIMA_MODEL_DIR / "sarima_model.pkl"
DEFAULT_XGBOOST_MODEL_PATH = XGBOOST_MODEL_DIR / "xgboost_model.pkl"

# Schema Specifications
REQUIRED_COLUMNS = ["Date", "Tourism_Demand"]
OPTIONAL_COLUMNS = [
    "Destination",
    "Season",
    "Holiday",
    "Hotel_Occupancy",
    "Temperature",
    "Snowfall_cm",
    "Special_Event"
]

DATE_COLUMN = "Date"
TARGET_COLUMN = "Tourism_Demand"

# Region & Target Settings
REGION_NAME = "Jammu & Kashmir (J&K)"
DESTINATIONS = ["All J&K", "Srinagar", "Gulmarg", "Pahalgam", "Katra"]

# Time-Series Validation Settings
TEST_SPLIT_MONTHS = 12  # Hold-out test set
DEFAULT_FORECAST_HORIZONS = [1, 3, 6, 12]  # Future horizons in months
SEASONAL_PERIOD = 12  # Annual 12-month seasonality

# SARIMA Model Hyperparameters
SARIMA_CONFIG = {
    "order": (1, 1, 1),
    "seasonal_order": (1, 1, 1, 12),
    "enforce_stationarity": False,
    "enforce_invertibility": False,
}

# XGBoost Model Hyperparameters
XGBOOST_CONFIG = {
    "n_estimators": 100,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
}

# Feature Engineering Lags and Windows
LAG_FEATURES = [1, 2, 3, 6, 12]
ROLLING_WINDOWS = [3, 6, 12]

# Optional Local LLM (Ollama) Settings
OLLAMA_API_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:1.5b"
OLLAMA_TIMEOUT = 15
