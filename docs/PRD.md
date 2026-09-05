# Product Requirements Document (PRD)

## Project Title: Tourism Demand Forecasting
- **Project Type**: TY (Third Year) College Project
- **Domain**: Data Science / Machine Learning / Tourism Analytics
- **Priority**: Academic MVP
- **Cost Constraint**: 100% Free and Open-Source

---

## 1. Problem Statement & Objective
### Problem Statement
Tourism demand changes because of seasonality, holidays, economic conditions, weather, travel trends, and unexpected events. Traditional or manual estimation methods may not adequately capture these patterns.
The project will develop a Tourism Demand Forecasting system that analyzes historical tourism data and predicts future tourism demand using time-series forecasting and machine-learning techniques.

### Objective
The primary objective is to build a simple, laptop-friendly system that:
- Analyzes historical tourism demand.
- Identifies trends and seasonal patterns.
- Forecasts future tourist arrivals/visits.
- Compares forecasting performance.
- Displays results through an interactive dashboard.
- Provides understandable insights for tourism planning.

---

## 2. Target Users
| User | Purpose |
| :--- | :--- |
| **Tourism Authorities** | Demand and destination planning |
| **Hotels & Hospitality** | Capacity and staffing planning |
| **Travel Agencies** | Understanding future demand |
| **Transportation Providers**| Capacity and fleet allocation |
| **Tourism Analysts** | Data analysis and forecasting |
| **Students / Researchers** | Academic experimentation |

---

## 3. Key Functional Features
- **FR-01 — Dataset Upload**: Upload tourism dataset in CSV format.
- **FR-02 — Data Validation**: Check missing values, duplicate records, invalid dates, and incorrect data types.
- **FR-03 — Data Preprocessing**: Clean, sort, interpolate missing observations, and format time series.
- **FR-04 — Exploratory Data Analysis**: Display demand trends, monthly/yearly patterns, and seasonal variations.
- **FR-05 — Forecasting**: Generate future demand predictions across 1 to 12-month horizons.
- **FR-06 — Model Evaluation**: Calculate MAE, RMSE, and MAPE.
- **FR-07 — Visualization**: Present actual vs predicted charts and forecast timelines.
- **FR-08 — Model Comparison**: Side-by-side performance benchmarks.
- **FR-09 — Export**: Download results as CSV and summary reports.
- **FR-10 — AI Explanation**: Optional local LLM (Qwen2.5-1.5B via Ollama) provides natural-language narrative summaries.

---

## 4. MVP Scope
### Must Have:
- CSV dataset upload
- Data validation & preprocessing
- EDA dashboard & trend visualizations
- SARIMA and XGBoost models
- MAE, RMSE, MAPE evaluation
- Actual vs predicted charts & forecast tables
- CSV export

### Optional:
- Qwen2.5-1.5B + Ollama local natural-language insights.
