# Functional Requirements Document (FRD)

## Project Title: Tourism Demand Forecasting
- **Project Type**: TY (Third Year) College Project
- **Domain**: Data Science / Machine Learning
- **Document Version**: 1.0
- **Status**: Complete

---

## 1. Functional Requirements Matrix

| Requirement ID | Name | Description | Priority |
| :--- | :--- | :--- | :--- |
| **FR-001** | Dataset Upload | Allow users to upload tourism datasets in CSV format. | High |
| **FR-002** | Dataset Validation | Check required columns (`Date`, `Tourism_Demand`), data types, missing records, and format. | High |
| **FR-003** | Data Preprocessing | Handle missing values, duplicate dates, format timestamps, and detect outliers. | High |
| **FR-004** | Data Storage | Persist dataset metadata, forecasts, and metrics in SQLite (`database/tourism.db`). | Medium |
| **FR-005** | Historical Demand Visualization | Display historical tourism demand using interactive line and bar charts. | High |
| **FR-006** | Trend Analysis | Quantitatively classify trend as Increasing, Decreasing, Stable, or Fluctuating. | High |
| **FR-007** | Seasonality Analysis | Identify high-demand peak months and lean trough months. | High |
| **FR-008** | Statistical Summary | Provide mean, median, min, max, std, skewness, and observation counts. | Medium |
| **FR-009** | Model Selection | Provide SARIMA (baseline) and XGBoost (ML) models. | High |
| **FR-010** | SARIMA Forecasting | Seasonal ARIMA modeling with confidence intervals. | High |
| **FR-011** | XGBoost Forecasting | Feature-based gradient boosting using lag and rolling features. | High |
| **FR-012** | Forecast Horizon | Allow user to choose 1, 3, 6, or 12-month projections. | Medium |
| **FR-013** | Generate Forecast | Output projected values, confidence bands, and dates. | High |
| **FR-014** | Calculate MAE | Compute Mean Absolute Error on hold-out test set. | High |
| **FR-015** | Calculate RMSE | Compute Root Mean Squared Error on hold-out test set. | High |
| **FR-016** | Calculate MAPE | Compute Mean Absolute Percentage Error on hold-out test set. | High |
| **FR-017** | Model Comparison | Side-by-side comparison table ranking models by MAE. | High |
| **FR-018** | Interactive Dashboard | Streamlit multi-page interface connecting all modules. | High |
| **FR-019** | Actual vs Forecast Chart | Visually contrast actual observations with predictions. | High |
| **FR-020** | Interactive Filters | Quick dataset switcher, model selector, horizon controls. | Medium |
| **FR-021** | Export Forecast Data | Download forecast predictions as CSV. | Medium |
| **FR-022** | Generate Summary Report | Create markdown executive summary report. | Low/Optional |
| **FR-023** | AI Explanation | Query local Ollama Qwen2.5-1.5B with rule-based fallback. | Optional |
| **FR-024** | Invalid Dataset Handling | Display clear errors when required columns are missing. | High |
| **FR-025** | Missing Data Handling | Apply automated interpolation/ffill to clean data. | High |
| **FR-026** | Insufficient Data Handling | Alert user when observations are below minimum threshold. | High |
| **FR-027** | Model Failure Protection | Graceful fallbacks so model training never crashes the UI. | High |
| **FR-028** | Dataset Protection | Store files locally without sending data to third-party clouds. | High |

---

## 2. Functional Acceptance Criteria
1. Valid CSV files can be uploaded and validated without crashing.
2. Invalid formats trigger helpful, human-readable error notices.
3. Preprocessing automatically handles irregular dates and gaps.
4. Historical demand trends and seasonal peaks are clearly presented.
5. SARIMA and XGBoost produce valid multi-step forecasts with confidence bounds.
6. MAE, RMSE, and MAPE are accurately computed on chronological test splits.
7. Forecast outputs can be downloaded as CSV.
