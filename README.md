# 🏔️ Tourism Demand Forecasting: Jammu & Kashmir (J&K)

**Live Demo:** https://jk-tourism-forecasting.streamlit.app

> **Third Year (TY) College Data Science / Machine Learning Project**  
> An end-to-end time-series forecasting, benchmarking, and exploratory analytics platform for **Jammu & Kashmir Tourism**, developed using **Python**, **Streamlit**, **SARIMA**, **XGBoost**, and **SQLite**.

---

## 📌 1. Project Introduction
Tourism is the backbone of the economy of Jammu & Kashmir (J&K). However, arrivals fluctuate dramatically based on seasonal weather patterns, winter snowfall in Gulmarg, the spring Tulip Festival in Srinagar, the summer vacation peak across the Kashmir Valley, and the annual Amarnath Yatra pilgrimage in July and August.

This project delivers a complete, laptop-deployable forecasting application that enables tourism planners, hospitality managers, and administrative authorities to forecast future tourist footfall across 1, 3, 6, and 12-month horizons, benchmark statistical vs machine learning algorithms, and view automated AI narrative summaries.

---

## ✨ 2. Key Features
- **Interactive Multi-Page Streamlit Web Dashboard**: Sleek, responsive interface with sidebar navigation and circuit filters (Srinagar, Gulmarg, Pahalgam, Katra, All J&K).
- **Automated Validation & Preprocessing**: Real-time schema validation against FRD-002, linear interpolation for missing values, and IQR outlier detection.
- **J&K Exploratory Data Analysis (EDA)**: Interactive Plotly line charts with 12-month moving average trendlines, seasonal bar charts, and YoY growth tables.
- **Advanced Feature Engineering**: Cyclical sine/cosine trigonometric month features, past historical lags ($t-1, t-2, t-3, t-6, t-12$), rolling statistical metrics, and temperature/snowfall lags without data leakage.
- **Dual Forecasting Engine**:
  - **SARIMA**: Seasonal AutoRegressive Integrated Moving Average $\text{SARIMA}(1,1,1)(1,1,1)_{12}$ with 95% confidence intervals.
  - **XGBoost**: Gradient Boosted Decision Trees featuring recursive multi-step forecasting and feature importance analysis.
- **Strict Chronological Hold-out Benchmarking**: Evaluates models on hold-out test periods to ensure realistic, leak-free accuracy comparisons using MAE, RMSE, and MAPE.
- **SQLite Database Persistence**: Stores dataset uploads, prediction runs, and performance benchmarks in `database/tourism.db`.
- **Export & AI Narrative Summary**: Download projections in CSV format, generate comprehensive markdown summary reports, and view natural-language insights via local Ollama (Qwen2.5-1.5B).

---

## 🗂️ 3. Project Directory Structure
```text
Tourism-Demand-Forecasting/
│
├── app.py                      # Main Streamlit web application
├── requirements.txt            # Python dependencies
├── README.md                   # Comprehensive project documentation
├── .gitignore                  # Git exclusion rules
├── config.py                   # Centralized configuration & parameters
│
├── data/
│   ├── raw/                    # Raw historical J&K datasets (2017 - 2024)
│   │   └── tourism_data.csv
│   ├── processed/              # Cleaned & transformed datasets
│   │   └── processed_tourism_data.csv
│   └── sample/                 # Lightweight 2-year sample dataset
│       └── sample_tourism_data.csv
│
├── notebooks/                  # Academic Jupyter Notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_sarima_model.ipynb
│   ├── 04_xgboost_model.ipynb
│   └── 05_model_comparison.ipynb
│
├── src/                        # Modular Python backend package
│   ├── __init__.py
│   ├── data_loader.py          # Data ingestion utilities
│   ├── data_validation.py      # Schema & data quality validation
│   ├── preprocessing.py        # Cleaning, sorting & imputation
│   ├── eda.py                  # Statistical & seasonal aggregations
│   ├── feature_engineering.py  # Time-series lags & rolling features
│   ├── forecasting.py          # Master forecasting orchestrator
│   ├── sarima_model.py         # SARIMA model pipeline
│   ├── xgboost_model.py        # XGBoost model pipeline
│   ├── evaluation.py           # MAE, RMSE, MAPE metrics
│   ├── visualization.py        # Interactive Plotly chart builders
│   └── utils.py                # SQLite database, reports & local LLM
│
├── models/                     # Saved serialized model artifacts
│   ├── sarima/sarima_model.pkl
│   └── xgboost/xgboost_model.pkl
│
├── database/                   # SQLite database storage
│   └── tourism.db
│
├── outputs/                    # Output deliverables
│   ├── forecasts/forecast_results.csv
│   ├── figures/                # Static high-res chart exports
│   │   ├── demand_trend.png
│   │   ├── seasonal_analysis.png
│   │   └── actual_vs_forecast.png
│   └── reports/forecasting_report.md
│
├── tests/                      # Automated unit test suite (17 Passing Tests)
│   ├── __init__.py
│   ├── test_data_validation.py
│   ├── test_preprocessing.py
│   ├── test_forecasting.py
│   └── test_evaluation.py
│
├── docs/                       # Academic submission documentation
│   ├── synopsis.md
│   ├── PRD.md
│   ├── FRD.md
│   ├── TRD.md
│   ├── architecture.md
│   └── user_manual.md
│
└── assets/                     # Presentation assets & screenshots
    ├── images/
    └── screenshots/
```

---

## 🚀 4. Installation & Setup Instructions

```bash
# 1. Navigate to the project directory
cd /Users/aijaz/.gemini/antigravity/scratch/Tourism-Demand-Forecasting

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate    # On Windows: venv\Scripts\activate

# 3. Install required dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit dashboard
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### Running Unit Tests
```bash
python3 -m unittest discover -s tests -p "test_*.py"
```
