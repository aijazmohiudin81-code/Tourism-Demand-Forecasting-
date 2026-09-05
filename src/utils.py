"""
Utilities Module
Handles SQLite database persistence, CSV/report generation, and optional local LLM
(Ollama + Qwen2.5-1.5B) narrative explanations specifically tailored for Jammu & Kashmir (J&K).
"""

from typing import Dict, Any, List, Optional
from pathlib import Path
from datetime import datetime
import sqlite3
import json
import urllib.request
import urllib.error
import pandas as pd
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DB_PATH, OLLAMA_API_URL, OLLAMA_MODEL, OLLAMA_TIMEOUT, REPORTS_DIR, FORECASTS_DIR


# ==========================================
# 1. SQLite Database Management (TRD Sec 16)
# ==========================================

def init_database(db_path: Path = DB_PATH):
    """
    Initialize SQLite database tables if they don't already exist.
    Tables: datasets, forecasts, model_metrics.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS datasets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            upload_date DATETIME NOT NULL,
            record_count INTEGER NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS forecasts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_name TEXT NOT NULL,
            forecast_date DATE NOT NULL,
            predicted_value REAL NOT NULL,
            created_at DATETIME NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS model_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_name TEXT NOT NULL,
            mae REAL NOT NULL,
            rmse REAL NOT NULL,
            mape REAL NOT NULL,
            recorded_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()


def save_dataset_record(filename: str, record_count: int, db_path: Path = DB_PATH) -> int:
    """Save metadata of an uploaded/processed dataset."""
    init_database(db_path)
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO datasets (filename, upload_date, record_count) VALUES (?, ?, ?)",
        (filename, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), record_count)
    )
    dataset_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return dataset_id


def save_forecast_records(forecast_df: pd.DataFrame, model_name: str, db_path: Path = DB_PATH):
    """Store generated forecast predictions into SQLite."""
    init_database(db_path)
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for _, row in forecast_df.iterrows():
        f_date = str(row["Date"])[:10]
        val = float(row["Predicted_Demand"])
        cursor.execute(
            "INSERT INTO forecasts (model_name, forecast_date, predicted_value, created_at) VALUES (?, ?, ?, ?)",
            (model_name, f_date, val, now_str)
        )

    conn.commit()
    conn.close()


def save_metric_records(metrics_df: pd.DataFrame, db_path: Path = DB_PATH):
    """Store evaluated model metrics (MAE, RMSE, MAPE) into SQLite."""
    init_database(db_path)
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    for _, row in metrics_df.iterrows():
        cursor.execute(
            "INSERT INTO model_metrics (model_name, mae, rmse, mape) VALUES (?, ?, ?, ?)",
            (str(row["Model"]), float(row["MAE"]), float(row["RMSE"]), float(row.get("MAPE (%)", row.get("MAPE", 0.0))))
        )

    conn.commit()
    conn.close()


def fetch_database_history(db_path: Path = DB_PATH) -> Dict[str, pd.DataFrame]:
    """Retrieve saved data from SQLite tables."""
    init_database(db_path)
    conn = sqlite3.connect(str(db_path))
    datasets_df = pd.read_sql_query("SELECT * FROM datasets ORDER BY id DESC LIMIT 10", conn)
    forecasts_df = pd.read_sql_query("SELECT * FROM forecasts ORDER BY id DESC LIMIT 50", conn)
    metrics_df = pd.read_sql_query("SELECT * FROM model_metrics ORDER BY id DESC LIMIT 10", conn)
    conn.close()
    return {
        "datasets": datasets_df,
        "forecasts": forecasts_df,
        "metrics": metrics_df
    }


# ==========================================
# 2. Report & Export Helpers (FR-021, FR-022)
# ==========================================

def export_forecast_csv(forecast_df: pd.DataFrame, output_path: Optional[Path] = None) -> Path:
    """Save forecast results to CSV format."""
    target_path = Path(output_path or (FORECASTS_DIR / "forecast_results.csv"))
    target_path.parent.mkdir(parents=True, exist_ok=True)
    forecast_df.to_csv(target_path, index=False)
    return target_path


def generate_summary_report_markdown(
    dataset_summary: Dict[str, Any],
    trend_summary: Dict[str, Any],
    season_summary: Dict[str, Any],
    metrics_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    model_name: str
) -> str:
    """Generate an executive Markdown summary report for Jammu & Kashmir Tourism."""
    date_now = datetime.now().strftime("%B %d, %Y")

    report = f"""# Tourism Demand Forecasting: Jammu & Kashmir (J&K)
**Executive Summary Report**  
**Date Generated**: {date_now}  
**Selected Forecasting Engine**: {model_name}  
**Territory / Circuit**: Jammu & Kashmir (Srinagar, Gulmarg, Pahalgam, Katra)

---

## 1. J&K Tourism Historical Overview
- **Total Historical Observations**: {dataset_summary.get('count', 'N/A')} months
- **Average Monthly Tourist Volume**: {int(dataset_summary.get('mean', 0)):,} visitors
- **Standard Deviation**: {int(dataset_summary.get('std', 0)):,}
- **Recorded Tourist Range**: Min {int(dataset_summary.get('min', 0)):,} — Max {int(dataset_summary.get('max', 0)):,} visitors/month

## 2. Trend & Seasonality Insights
- **Demand Trend**: {trend_summary.get('trend_direction', 'N/A')} (Slope: {trend_summary.get('slope', 'N/A')}, Overall Change: {trend_summary.get('overall_pct_change', 'N/A')}%)
- **Peak Influx Month**: {season_summary.get('peak_month', 'N/A')} (Avg Demand: {int(season_summary.get('peak_demand_mean', 0)):,})
- **Lean Off-Season Month**: {season_summary.get('trough_month', 'N/A')} (Avg Demand: {int(season_summary.get('trough_demand_mean', 0)):,})
- **Key Seasonal Triggers**: Tulip Festival bloom (April), Summer heatwave migration to Kashmir (May-June), Amarnath Yatra pilgrimage (July), and Gulmarg skiing/snow tourism (Dec-Feb).

## 3. Model Performance Comparison
Evaluated using chronological hold-out backtesting (last 12 months hold-out):

| Model | MAE | RMSE | MAPE (%) |
| :--- | :--- | :--- | :--- |
"""
    for _, row in metrics_df.iterrows():
        m_name = row.get("Model", "Unknown")
        mae_v = row.get("MAE", 0.0)
        rmse_v = row.get("RMSE", 0.0)
        mape_v = row.get("MAPE (%)", row.get("MAPE", 0.0))
        report += f"| {m_name} | {mae_v} | {rmse_v} | {mape_v}% |\n"

    report += f"""
## 4. Projected Future Demand ({len(forecast_df)} Months Ahead)

| Month | Projected Tourist Volume | 95% Lower CI | 95% Upper CI |
| :--- | :--- | :--- | :--- |
"""
    for _, row in forecast_df.iterrows():
        f_dt = row.get("Date", "")
        f_pred = row.get("Predicted_Demand", 0)
        f_low = row.get("Lower_CI", 0)
        f_up = row.get("Upper_CI", 0)
        report += f"| {f_dt} | {int(f_pred):,} | {int(f_low):,} | {int(f_up):,} |\n"

    report += """
---
*Report generated by Tourism Demand Forecasting System for Jammu & Kashmir (J&K).*
"""
    return report


# ==========================================
# 3. Local LLM Explanation for J&K (FR-023)
# ==========================================

def get_rule_based_explanation(
    model_name: str,
    trend_dir: str,
    peak_month: str,
    trough_month: str,
    forecast_df: pd.DataFrame
) -> str:
    """Rule-based domain explanation tailored specifically for Jammu & Kashmir tourism."""
    avg_pred = forecast_df["Predicted_Demand"].mean() if not forecast_df.empty else 0
    start_pred = forecast_df["Predicted_Demand"].iloc[0] if not forecast_df.empty else 0
    end_pred = forecast_df["Predicted_Demand"].iloc[-1] if not forecast_df.empty else 0
    pct_future_change = ((end_pred - start_pred) / start_pred) * 100 if start_pred > 0 else 0

    direction_text = "robust expansion" if pct_future_change > 2 else ("seasonal adjustment" if pct_future_change < -2 else "stable flow")

    explanation = (
        f"**Automated Forecasting Insight: Jammu & Kashmir ({model_name})**:\n\n"
        f"1. **Demand Trajectory**: Historical tourist footfall in Jammu & Kashmir shows an **{trend_dir.lower()}** pattern. "
        f"Over the upcoming {len(forecast_df)}-month forecasting horizon, arrivals are projected to show {direction_text}, "
        f"averaging approximately **{int(avg_pred):,} visitors per month** across key tourist hubs (Srinagar, Gulmarg, Pahalgam).\n\n"
        f"2. **Seasonal Peaks & Festivals**: Demand surges intensely during **{peak_month}**, driven by early spring blooms "
        f"(Srinagar Tulip Festival), summer valley vacationers, and winter skiing carnivals in Gulmarg. "
        f"Conversely, **{trough_month}** represents the shoulder period before pre-winter and festival holidays.\n\n"
        f"3. **Hospitality & Administrative Planning**: The J&K Tourism Development Corporation (JKTDC) and local hotel associations "
        f"should optimize room inventory on Dal Lake houseboats, bolster Shikara and Gondola fleet capacity in Gulmarg ahead of {peak_month}, "
        f"and introduce shoulder-season discount packages during {trough_month}."
    )
    return explanation


def generate_llm_explanation(
    model_name: str,
    trend_info: Dict[str, Any],
    season_info: Dict[str, Any],
    forecast_df: pd.DataFrame
) -> str:
    """Query local Ollama instance running Qwen2.5-1.5B with fallback for J&K."""
    trend_dir = trend_info.get("trend_direction", "Stable")
    peak_month = season_info.get("peak_month", "May")
    trough_month = season_info.get("trough_month", "November")

    prompt = (
        f"You are an expert tourism analytics advisor for Jammu & Kashmir Tourism Department. "
        f"Provide a concise 3-bullet executive interpretation of the tourism demand forecast:\n"
        f"- Territory: Jammu & Kashmir (Srinagar, Gulmarg, Pahalgam, Katra)\n"
        f"- Forecasting Model: {model_name}\n"
        f"- Historical Trend: {trend_dir}\n"
        f"- Projected Peak Month: {peak_month}\n"
        f"- Shoulder Trough Month: {trough_month}\n"
        f"- Predicted {len(forecast_df)}-month range: from {forecast_df['Predicted_Demand'].iloc[0]:.0f} to {forecast_df['Predicted_Demand'].iloc[-1]:.0f}\n"
        f"Highlight implications for Gulmarg gondola/hotels, Dal Lake houseboats, and seasonal logistics."
    )

    try:
        req_data = json.dumps({
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            OLLAMA_API_URL,
            data=req_data,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT) as response:
            if response.status == 200:
                resp_json = json.loads(response.read().decode("utf-8"))
                explanation = resp_json.get("response", "").strip()
                if explanation:
                    return f"**AI Explanation (Local {OLLAMA_MODEL} - J&K Tourism)**:\n\n{explanation}"
    except Exception:
        pass

    return get_rule_based_explanation(model_name, trend_dir, peak_month, trough_month, forecast_df)
