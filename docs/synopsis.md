# Project Synopsis: Tourism Demand Forecasting in Jammu & Kashmir (J&K)

## 1. Project Overview
- **Project Title**: Tourism Demand Forecasting System for Jammu & Kashmir (J&K)
- **Project Type**: Third Year (TY) Academic College Data Science / ML Project
- **Domain**: Predictive Analytics / Time-Series Machine Learning
- **Target Geography**: Jammu & Kashmir Circuit (Srinagar, Gulmarg, Pahalgam, Katra)
- **Technology Stack**: Python, Streamlit, Statsmodels (SARIMA), XGBoost, Scikit-learn, Plotly, SQLite, Ollama (Qwen2.5-1.5B)
- **Deployment Cost**: 100% Free and Open-Source (Local Laptop Deployable)

---

## 2. Abstract
Tourism is the economic lifeblood of Jammu & Kashmir (J&K), generating vital livelihood for hoteliers, shikara operators, guides, and handicrafts artisans. However, tourist traffic in J&K is highly sensitive to climatic variations, distinct seasonal festivals, school holidays in mainland India, and unique religious pilgrimages. The region experiences distinct demand waves: early spring bloom (Tulip Festival in Srinagar), summer vacation migration from the North Indian plains (May-June), the Amarnath Yatra pilgrimage (July-August), golden Chinar autumns (October), and winter snow sports in Gulmarg (December-February).

This project develops an end-to-end predictive analytics system designed to model, analyze, and forecast monthly tourist arrivals in Jammu & Kashmir. The system implements statistical benchmark models (**SARIMA**) alongside feature-based machine learning (**XGBoost**) using calendar indicators, past historical lags ($t-1, t-2, t-12$), rolling averages, and climatic factors (temperature, snowfall). Models are evaluated using chronological hold-out splits on Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and Mean Absolute Percentage Error (MAPE). Results are served through an interactive **Streamlit dashboard** equipped with Plotly visualizations, SQLite database persistence, CSV export capabilities, and an automated local AI narrative interpretation engine powered by **Ollama (Qwen2.5-1.5B)**.

---

## 3. Problem Statement
Accurate tourism demand forecasting is critical for the Jammu & Kashmir Tourism Development Corporation (JKTDC), hotel associations, traffic management authorities, and transport providers. Unpredicted influxes cause severe bottlenecks (e.g., Gulmarg Gondola queue surges, highway congestion on NH-44, Dal Lake houseboat saturation), whereas off-season troughs lead to idle infrastructure and revenue shortfalls. Existing heuristic methods fail to capture multi-faceted seasonal dynamics and non-linear interactions across weather and calendar events.

---

## 4. Key Project Objectives
1. **Automated Data Validation**: Validate schema constraints (`Date`, `Tourism_Demand`), check temporal continuity, and verify data integrity.
2. **Robust Preprocessing**: Handle missing values via time-series interpolation, deduplicate identical timestamps, and tag statistical outliers using the IQR technique.
3. **Exploratory Data Analysis (EDA)**: Quantitatively assess long-term growth trajectories (regression slope) and analyze monthly seasonality cycles.
4. **Feature Engineering**: Generate time-series predictors (lags, rolling stats, cyclical trigonometric signals) without lookahead data leakage.
5. **Dual Forecasting Engine**: Fit seasonal statistical models (**SARIMA**) and machine-learning regressors (**XGBoost**) to forecast 1 to 12 months ahead with 95% confidence intervals.
6. **Rigorous Chronological Benchmarking**: Evaluate models on chronological hold-out periods using MAE, RMSE, and MAPE metrics.
7. **Interactive Dashboard & Persistence**: Deliver an intuitive web UI via Streamlit and store metadata, predictions, and benchmarks in SQLite (`tourism.db`).
8. **Automated AI Narrative**: Provide natural-language forecast interpretation via a locally running LLM (Qwen2.5-1.5B via Ollama) with offline rule-based fallback.

---

## 5. System Methodology & Development Flow
```text
J&K Tourism Dataset → Preprocessing & IQR Outlier Tagging → EDA & Seasonality Decomposition 
→ SARIMA / XGBoost Training → Chronological Hold-out Evaluation → Multi-Horizon Projections 
→ Streamlit Dashboard & SQLite Storage → Narrative Insights & CSV Export
```

---

## 6. Hardware & Software Requirements
- **Hardware**: Dual or Quad-Core CPU, 8 GB RAM minimum (16 GB recommended), 10 GB free disk space.
- **Software**: Python 3.9+, Streamlit, Pandas, NumPy, Scikit-learn, Statsmodels, XGBoost, Plotly, SQLite3, and optional Ollama runtime.
