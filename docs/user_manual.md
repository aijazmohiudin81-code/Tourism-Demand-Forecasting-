# User Manual: Tourism Demand Forecasting System

## 1. System Requirements & Prerequisites
- **Operating System**: macOS, Windows 10/11, or Linux
- **Python**: Version 3.9 or higher installed
- **Memory**: Minimum 8 GB RAM (16 GB recommended)
- **Disk Space**: At least 1 GB free space

---

## 2. Quick-Start Installation & Execution

### Step 1: Open Terminal & Navigate to Project Directory
```bash
cd /Users/aijaz/.gemini/antigravity/scratch/Tourism-Demand-Forecasting
```

### Step 2: Create and Activate Virtual Environment
On macOS / Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```
On Windows:
```cmd
python -m venv venv
venv\Scripts\activate
```

### Step 3: Install Required Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application
```bash
streamlit run app.py
```
The application will automatically open in your default web browser at `http://localhost:8501`.

---

## 3. Dashboard Navigation & Usage Guide

### Page 1 — Data Upload & Validation
- **Selecting Datasets**: Use the sidebar radio buttons to toggle between the **Standard Historical Dataset (8 Yrs)**, **Lightweight Sample (2 Yrs)**, or upload your own CSV file.
- **Validation**: Review the validation summary cards (Record count, Column count, Validation status, Missing values).
- **Preview**: Inspect the raw dataset preview table and column datatypes.

### Page 2 — Exploratory Data Analysis (EDA)
- **Top Metrics**: View instantaneous metrics including Average Monthly Demand, Trend Direction, Peak Month, and Lean Month.
- **Demand Trend Tab**: Inspect historical monthly arrivals plotted alongside a 12-month moving average.
- **Seasonality Tab**: Examine the bar chart of average demand across calendar months to identify seasonal swings.
- **Yearly Growth Tab**: Review annual demand totals and Year-over-Year (YoY) percentage changes.

### Page 3 — Forecasting Engine
- **Configuring Projections**: Select your desired model (**SARIMA** or **XGBoost**) and choose a forecast horizon (**1, 3, 6, or 12 months**).
- **Generating Predictions**: Click **🚀 Run Forecast**.
- **Interactive Visualization**: Hover over the interactive graph to view monthly estimates bounded by 95% confidence intervals.
- **Projection Table**: Inspect exact numerical figures for each projected future month.

### Page 4 — Model Evaluation & Comparison
- **Benchmark Table**: Compare SARIMA and XGBoost across MAE, RMSE, and MAPE metrics on chronological hold-out data.
- **Actual vs Predicted**: Visually compare how closely each model tracks real historical trends.
- **Metric Comparison Chart**: Inspect grouped bar charts illustrating relative error magnitudes.

### Page 5 — Results Export & AI Report
- **Download CSV**: Click **📥 Download Forecast CSV** to export future projections for Excel or downstream reporting.
- **AI Narrative Summary**: Review the automatically generated natural-language explanation highlighting trajectory, peak timing, and business recommendations.
- **Project Report**: Download or print the comprehensive Markdown project summary.

---

## 4. Running Automated Tests
To run the automated test suite and verify system correctness:
```bash
python3 -m unittest discover -s tests -p "test_*.py"
```
Or using pytest:
```bash
pytest tests/ -v
```

---

## 5. Optional: Setting Up Local Ollama AI
To enable local generative AI explanations:
1. Download Ollama from [https://ollama.com](https://ollama.com).
2. In terminal, pull the lightweight model:
   ```bash
   ollama pull qwen2.5:1.5b
   ```
3. Start the Ollama server:
   ```bash
   ollama serve
   ```
If Ollama is not running, the application will automatically fall back to its built-in rule-based explanation engine with zero disruption.
