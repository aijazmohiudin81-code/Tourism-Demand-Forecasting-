# Technical Requirements Document (TRD)

## Project Title: Tourism Demand Forecasting
- **Project Type**: TY (Third Year) College Project
- **Domain**: Data Science / Machine Learning / Predictive Analytics
- **Document Version**: 1.0

---

## 1. System Architecture
The application is structured into a modular multi-tier architecture:
- **Presentation Layer**: Streamlit web dashboard (`app.py`) with Plotly interactive charts.
- **Application Logic Layer**: Core Python modules (`src/`) for validation, preprocessing, feature engineering, and evaluation.
- **Modeling Layer**: SARIMA (`statsmodels.tsa.statespace.sarimax.SARIMAX`) and XGBoost (`xgboost.XGBRegressor` / `sklearn.ensemble.HistGradientBoostingRegressor`).
- **Persistence Layer**: SQLite database (`database/tourism.db`) and Joblib model serializations (`models/`).
- **AI Narrative Layer**: Local Ollama HTTP API serving `qwen2.5:1.5b` with intelligent rule-based fallback.

---

## 2. Database Schema (SQLite)
The application maintains three relational tables in `database/tourism.db`:

### `datasets`
| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | INTEGER PRIMARY KEY AUTOINCREMENT | Unique dataset identifier |
| `filename` | TEXT NOT NULL | Original filename uploaded |
| `upload_date`| DATETIME NOT NULL | Timestamp of record creation |
| `record_count`| INTEGER NOT NULL | Total valid observations |

### `forecasts`
| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | INTEGER PRIMARY KEY AUTOINCREMENT | Prediction record ID |
| `model_name` | TEXT NOT NULL | Forecasting model used |
| `forecast_date`| DATE NOT NULL | Date corresponding to prediction |
| `predicted_value`| REAL NOT NULL | Forecasted tourist volume |
| `created_at` | DATETIME NOT NULL | Timestamp of forecast run |

### `model_metrics`
| Column | Type | Description |
| :--- | :--- | :--- |
| `id` | INTEGER PRIMARY KEY AUTOINCREMENT | Metric record ID |
| `model_name` | TEXT NOT NULL | Evaluated model name |
| `mae` | REAL NOT NULL | Mean Absolute Error |
| `rmse` | REAL NOT NULL | Root Mean Squared Error |
| `mape` | REAL NOT NULL | Mean Absolute Percentage Error (%) |
| `recorded_at`| DATETIME | Timestamp of evaluation |

---

## 3. Mathematical Specifications

### SARIMA Structure
$$\text{SARIMA}(p, d, q) \times (P, D, Q)_s$$
- Autoregressive order: $p=1$
- Differencing order: $d=1$
- Moving-average order: $q=1$
- Seasonal orders: $P=1, D=1, Q=1, s=12$

### XGBoost Feature Matrix
For target $y_t = \text{Tourism\_Demand}_t$:
- **Lags**: $y_{t-1}, y_{t-2}, y_{t-3}, y_{t-6}, y_{t-12}$
- **Rolling Windows**: $\text{Mean}_{3}, \text{Mean}_{6}, \text{Mean}_{12}, \text{Std}_{3}, \text{Std}_{12}$ computed on $y_{t-1}$ to prevent lookahead leakage.
- **Calendar Signals**: $\sin(2\pi m/12), \cos(2\pi m/12), \text{Quarter}, \text{Year}$.

### Evaluation Formulas
- **Mean Absolute Error (MAE)**:
  $$\text{MAE} = \frac{1}{n} \sum_{i=1}^n |y_i - \hat{y}_i|$$
- **Root Mean Squared Error (RMSE)**:
  $$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2}$$
- **Mean Absolute Percentage Error (MAPE)**:
  $$\text{MAPE} = \frac{100\%}{n} \sum_{i=1}^n \left|\frac{y_i - \hat{y}_i}{y_i}\right|$$
