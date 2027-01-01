"""
Tourism Demand Forecasting - Jammu & Kashmir (J&K)
Interactive Streamlit Web Dashboard
Main entry point connecting Data Upload, J&K Historical EDA, SARIMA & XGBoost Forecasting,
Hold-out Model Evaluation, and Export / AI Narrative Reports.
"""

from pathlib import Path
import sys
import pandas as pd
import numpy as np

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.append(str(PROJECT_ROOT))

from config import (
    DATE_COLUMN,
    TARGET_COLUMN,
    DEFAULT_FORECAST_HORIZONS,
    REGION_NAME,
    DESTINATIONS
)
from src.data_loader import load_csv_data, load_raw_dataset, load_sample_dataset
from src.data_validation import validate_dataset
from src.preprocessing import preprocess_data
from src.eda import compute_statistical_summary, analyze_trend, analyze_seasonality, get_yearly_demand_summary
from src.forecasting import ForecastingController
from src.visualization import (
    plot_demand_trend,
    plot_seasonal_analysis,
    plot_actual_vs_predicted,
    plot_future_forecast,
    plot_model_comparison_bar
)
from src.utils import (
    save_dataset_record,
    save_forecast_records,
    save_metric_records,
    generate_summary_report_markdown,
    generate_llm_explanation
)

try:
    import streamlit as st
except ImportError:
    print("Streamlit is required to run this app. Install with: pip install streamlit")
    sys.exit(1)


# Page Configuration
st.set_page_config(
    page_title="J&K Tourism Demand Forecasting",
    page_icon="🏔️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0b3c5d;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #555555;
        margin-bottom: 1.5rem;
    }
    .card {
        border-radius: 8px;
        padding: 1.2rem;
        background-color: #f4f8fa;
        color: #1a1a1a;
        border: 1px solid #dbe6ec;
        margin-bottom: 1rem;
        line-height: 1.6;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: bold;
        color: #17b978;
    }
    .badge {
        background-color: #e2f0d9;
        color: #385723;
        padding: 4px 10px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


# Initialize Session State
if "raw_df" not in st.session_state:
    try:
        st.session_state.raw_df = load_raw_dataset()
    except Exception:
        st.session_state.raw_df = None

if "controller" not in st.session_state:
    st.session_state.controller = None

if "comparison_df" not in st.session_state:
    st.session_state.comparison_df = None

if "test_plot_df" not in st.session_state:
    st.session_state.test_plot_df = None

if "latest_forecast" not in st.session_state:
    st.session_state.latest_forecast = None


# Sidebar Navigation & Filter Controls
st.sidebar.image("https://img.icons8.com/color/96/mountain.png", width=65)
st.sidebar.title("J&K Tourism Forecaster")
st.sidebar.caption("Jammu & Kashmir Time-Series ML System")

page = st.sidebar.radio(
    "Navigation",
    [
        "1. Data Upload & Validation",
        "2. J&K Historical Analysis (EDA)",
        "3. Forecasting Engine (SARIMA & XGBoost)",
        "4. Model Evaluation & Benchmarks",
        "5. Export & AI Report"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📍 Destination Filter")
selected_destination = st.sidebar.selectbox("Filter Circuit", DESTINATIONS)

st.sidebar.markdown("### 📂 Data Source")
data_source_choice = st.sidebar.radio(
    "Active Data Source",
    ["J&K Historical Dataset (8 Yrs, 2017-2024)", "Lightweight Sample (Last 2 Yrs)", "Upload Custom CSV"]
)

if data_source_choice == "J&K Historical Dataset (8 Yrs, 2017-2024)":
    if st.session_state.raw_df is None or len(st.session_state.raw_df) != 96:
        st.session_state.raw_df = load_raw_dataset()
        st.session_state.controller = None
elif data_source_choice == "Lightweight Sample (Last 2 Yrs)":
    st.session_state.raw_df = load_sample_dataset()
    st.session_state.controller = None


# Filter dataset if destination selected
def get_filtered_data():
    df = st.session_state.raw_df
    if df is None:
        return None
    if selected_destination != "All J&K" and "Destination" in df.columns:
        sub_df = df[df["Destination"] == selected_destination]
        return sub_df if not sub_df.empty else df
    return df


# ==========================================
# PAGE 1: DATA UPLOAD & VALIDATION
# ==========================================
if page == "1. Data Upload & Validation":
    st.markdown('<div class="main-header">📂 J&K Tourism Dataset Upload & Validation</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sub-header">Upload custom tourism data or inspect the loaded Jammu & Kashmir dataset.</div>', unsafe_allow_html=True)

    if data_source_choice == "Upload Custom CSV":
        uploaded_file = st.file_uploader("Choose a tourism CSV file", type=["csv"])
        if uploaded_file is not None:
            try:
                st.session_state.raw_df = load_csv_data(uploaded_file)
                st.session_state.controller = None
                st.success(f"Successfully loaded '{uploaded_file.name}' with {len(st.session_state.raw_df)} records.")
            except Exception as ex:
                st.error(f"Error loading file: {str(ex)}")

    active_df = get_filtered_data()
    if active_df is not None:
        val_report = validate_dataset(active_df)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Monthly Records", len(active_df))
        col2.metric("Features / Attributes", len(active_df.columns))
        col3.metric("Validation Status", "PASSED ✅" if val_report["is_valid"] else "FAILED ❌")
        col4.metric("Circuit Coverage", selected_destination)

        if not val_report["is_valid"]:
            st.error("Validation Errors Encountered:")
            for err in val_report["errors"]:
                st.markdown(f"- ⚠️ {err}")
        else:
            st.success("✅ Dataset adheres to all required schema constraints and is ready for time-series forecasting.")

        if val_report["warnings"]:
            with st.expander("Validation Notices & Data Observations"):
                for w in val_report["warnings"]:
                    st.info(f"ℹ️ {w}")

        st.subheader("Raw Dataset Preview (Jammu & Kashmir)")
        st.dataframe(active_df.head(10), use_container_width=True)

        with st.expander("Column Specifications & Data Types"):
            col_types = pd.DataFrame({"Column": active_df.columns, "Type": [str(t) for t in active_df.dtypes]})
            st.dataframe(col_types, use_container_width=True)
    else:
        st.info("Please select or upload a dataset using the sidebar.")


# ==========================================
# PAGE 2: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================
elif page == "2. J&K Historical Analysis (EDA)":
    st.markdown('<div class="main-header">🏔️ Jammu & Kashmir Historical Tourism Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Analyze arrival trends, season-wise influx (Tulip, Summer, Amarnath, Winter Ski), and historical shifts.</div>', unsafe_allow_html=True)

    active_df = get_filtered_data()
    if active_df is not None:
        clean_df, meta = preprocess_data(active_df)
        stats = compute_statistical_summary(clean_df)
        trend = analyze_trend(clean_df)
        season = analyze_seasonality(clean_df)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Average Monthly Tourists", f"{int(stats.get('mean', 0)):,} visitors")
        col2.metric("Overall Trajectory", trend.get("trend_direction", "Stable"))
        col3.metric("Peak Influx Month", season.get("peak_month", "N/A"))
        col4.metric("Lean Shoulder Month", season.get("trough_month", "N/A"))

        tab1, tab2, tab3 = st.tabs(["Arrival Timeline & Moving Average", "Seasonality Dynamics", "Year-on-Year Growth"])

        with tab1:
            st.subheader("Historical Demand Timeline (2017 - 2024)")
            fig_trend = plot_demand_trend(clean_df)
            if fig_trend:
                st.plotly_chart(fig_trend, use_container_width=True)
            st.caption(f"Historical Trend: **{trend.get('trend_direction')}** | Regression Slope: **+{trend.get('slope')} tourists/month** | Net Post-Pandemic Growth: **+{trend.get('overall_pct_change')}%**")

        with tab2:
            st.subheader("Monthly Seasonality Pattern in J&K")
            fig_season = plot_seasonal_analysis(clean_df)
            if fig_season:
                st.plotly_chart(fig_season, use_container_width=True)
            st.info(
                f"💡 **Key Seasonal Triggers in J&K**:\n"
                f"- **April (Tulip Festival)**: Asia's largest Tulip Garden opens in Srinagar.\n"
                f"- **May - June (Summer Peak)**: Massive influx escaping hot plains of North India to Gulmarg, Pahalgam, and Dal Lake.\n"
                f"- **July (Amarnath Yatra)**: Major pilgrimage traffic through Baltal & Pahalgam circuits.\n"
                f"- **December - February (Winter Snow Tourism)**: Gondola rides, skiing carnivals, and heavy snowfall in Gulmarg."
            )

        with tab3:
            st.subheader("Annual Tourist Arrivals Summary")
            yearly_summary = get_yearly_demand_summary(clean_df)
            st.dataframe(yearly_summary, use_container_width=True)
    else:
        st.warning("Please load a dataset in Page 1 first.")


# ==========================================
# PAGE 3: FORECASTING ENGINE
# ==========================================
elif page == "3. Forecasting Engine (SARIMA & XGBoost)":
    st.markdown('<div class="main-header">🔮 J&K Forecasting Engine</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Project future tourist arrivals using statistical SARIMA or Machine-Learning XGBoost models.</div>', unsafe_allow_html=True)

    active_df = get_filtered_data()
    if active_df is not None:
        clean_df, _ = preprocess_data(active_df)

        if st.session_state.controller is None:
            st.session_state.controller = ForecastingController(clean_df)

        col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 2, 1])
        selected_model = col_ctrl1.selectbox("Select Forecasting Model", ["SARIMA", "XGBoost"])
        selected_horizon = col_ctrl2.selectbox("Forecast Horizon (Months Ahead)", DEFAULT_FORECAST_HORIZONS, index=3)

        if col_ctrl3.button("🚀 Run Forecast", use_container_width=True):
            with st.spinner(f"Computing {selected_horizon}-month projection for J&K using {selected_model}..."):
                if st.session_state.comparison_df is None:
                    comp_df, test_df = st.session_state.controller.train_and_evaluate()
                    st.session_state.comparison_df = comp_df
                    st.session_state.test_plot_df = test_df
                    save_metric_records(comp_df)

                forecast_res = st.session_state.controller.generate_future_forecast(selected_model, selected_horizon)
                st.session_state.latest_forecast = forecast_res
                save_forecast_records(forecast_res, selected_model)
                st.success(f"Forecast successfully computed for the next {selected_horizon} months!")

        if st.session_state.latest_forecast is not None:
            f_df = st.session_state.latest_forecast
            st.subheader(f"Future Tourist Arrivals Projections ({selected_model})")
            fig_future = plot_future_forecast(clean_df, f_df)
            if fig_future:
                st.plotly_chart(fig_future, use_container_width=True)

            col_a, col_b = st.columns([3, 2])
            with col_a:
                st.subheader("Monthly Forecast Schedule")
                st.dataframe(f_df, use_container_width=True)
            with col_b:
                st.subheader("Forecast Insights")
                st.metric("Total Projected Tourist Footfall", f"{int(f_df['Predicted_Demand'].sum()):,} tourists")
                st.metric("Peak Projected Month", f_df.loc[f_df['Predicted_Demand'].idxmax()]['Date'])
                st.metric("Peak Projected Volume", f"{int(f_df['Predicted_Demand'].max()):,} tourists")
    else:
        st.warning("Please load a dataset in Page 1 first.")


# ==========================================
# PAGE 4: MODEL EVALUATION & BENCHMARKS
# ==========================================
elif page == "4. Model Evaluation & Benchmarks":
    st.markdown('<div class="main-header">🎯 Model Benchmarking & Validation</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Rigorous chronological hold-out evaluation (last 12 months) comparing SARIMA vs XGBoost.</div>', unsafe_allow_html=True)

    active_df = get_filtered_data()
    if active_df is not None:
        clean_df, _ = preprocess_data(active_df)

        if st.session_state.controller is None:
            st.session_state.controller = ForecastingController(clean_df)

        if st.session_state.comparison_df is None:
            with st.spinner("Training models on historical period and evaluating on hold-out set..."):
                comp_df, test_df = st.session_state.controller.train_and_evaluate()
                st.session_state.comparison_df = comp_df
                st.session_state.test_plot_df = test_df
                save_metric_records(comp_df)

        comp_df = st.session_state.comparison_df
        test_df = st.session_state.test_plot_df

        st.subheader("Performance Metrics Comparison (Chronological Test Split)")
        st.dataframe(comp_df.style.highlight_min(subset=["MAE", "RMSE", "MAPE (%)"], color="#d4edda"), use_container_width=True)

        best_model = comp_df.iloc[0]["Model"]
        st.success(f"🏆 Top performing algorithm on J&K hold-out test data: **{best_model}** (Lowest MAE: {comp_df.iloc[0]['MAE']})")

        tab_eval1, tab_eval2 = st.tabs(["Actual vs Predicted Curves", "Metric Comparison Bar Chart"])

        with tab_eval1:
            st.subheader("Hold-out Test Observations vs Model Predictions")
            fig_act_pred = plot_actual_vs_predicted(test_df)
            if fig_act_pred:
                st.plotly_chart(fig_act_pred, use_container_width=True)

        with tab_eval2:
            st.subheader("Side-by-Side Error Metrics")
            fig_bar = plot_model_comparison_bar(comp_df)
            if fig_bar:
                st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.warning("Please load a dataset in Page 1 first.")


# ==========================================
# PAGE 5: EXPORT & AI REPORT
# ==========================================
elif page == "5. Export & AI Report":
    st.markdown('<div class="main-header">📑 J&K Tourism Forecast Report & Export</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Download projected datasets, view automated AI narrative summaries, and generate reports.</div>', unsafe_allow_html=True)

    active_df = get_filtered_data()
    if active_df is not None and st.session_state.latest_forecast is not None:
        clean_df, _ = preprocess_data(active_df)
        f_df = st.session_state.latest_forecast
        comp_df = st.session_state.comparison_df
        model_name = f_df["Model"].iloc[0]

        stats = compute_statistical_summary(clean_df)
        trend = analyze_trend(clean_df)
        season = analyze_seasonality(clean_df)

        st.subheader("1. Download Predictions")
        csv_data = f_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download J&K Forecast CSV",
            data=csv_data,
            file_name=f"jk_tourism_forecast_{model_name.lower()}.csv",
            mime="text/csv"
        )

        st.markdown("---")
        st.subheader("2. AI Narrative Forecast Summary (Local Ollama / Qwen2.5-1.5B)")
        with st.spinner("Synthesizing J&K tourism domain interpretation..."):
            explanation_text = generate_llm_explanation(model_name, trend, season, f_df)
        st.markdown(f'<div class="card">{explanation_text}</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.subheader("3. Comprehensive Academic Project Report")
        report_text = generate_summary_report_markdown(stats, trend, season, comp_df, f_df, model_name)
        st.markdown(report_text)

        st.download_button(
            label="📥 Download Full Report (.md)",
            data=report_text.encode("utf-8"),
            file_name="JK_Tourism_Demand_Forecasting_Report.md",
            mime="text/markdown"
        )
    else:
        st.info("Please generate a forecast in Page 3 before exporting reports.")
