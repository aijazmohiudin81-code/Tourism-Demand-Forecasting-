"""
Visualization Module
Generates interactive Plotly charts for demand trends, seasonal patterns,
actual vs predicted comparisons, forecast projections, and model evaluations.
"""

from typing import Optional, List
import pandas as pd
import numpy as np

# Safe import of plotly with graceful error handling
try:
    import plotly.graph_objects as go
    import plotly.express as px
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


def plot_demand_trend(df: pd.DataFrame, date_col: str = "Date", target_col: str = "Tourism_Demand"):
    """Plot historical demand time series with rolling trendline (FR-005)."""
    if not HAS_PLOTLY:
        return None

    fig = go.Figure()
    # Historical observations
    fig.add_trace(go.Scatter(
        x=df[date_col],
        y=df[target_col],
        mode="lines+markers",
        name="Actual Demand",
        line=dict(color="#1f77b4", width=2.5),
        marker=dict(size=4)
    ))

    # 12-month moving average
    if len(df) >= 12:
        rolling_avg = df[target_col].rolling(window=12, min_periods=3).mean()
        fig.add_trace(go.Scatter(
            x=df[date_col],
            y=rolling_avg,
            mode="lines",
            name="12-Month Moving Average (Trend)",
            line=dict(color="#ff7f0e", width=2, dash="dash")
        ))

    fig.update_layout(
        title="Historical Tourism Demand Trend",
        xaxis_title="Timeline",
        yaxis_title="Tourist Arrivals / Demand",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def plot_seasonal_analysis(df: pd.DataFrame, date_col: str = "Date", target_col: str = "Tourism_Demand"):
    """Plot seasonal monthly patterns and distributions (FR-007)."""
    if not HAS_PLOTLY:
        return None

    df_copy = df.copy()
    df_copy[date_col] = pd.to_datetime(df_copy[date_col])
    df_copy["Month"] = df_copy[date_col].dt.month
    df_copy["Month_Name"] = df_copy[date_col].dt.strftime("%b")
    df_copy["Year"] = df_copy[date_col].dt.year.astype(str)

    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly_avg = df_copy.groupby(["Month", "Month_Name"])[target_col].mean().reset_index()
    monthly_avg["Month_Name"] = pd.Categorical(monthly_avg["Month_Name"], categories=month_order, ordered=True)
    monthly_avg = monthly_avg.sort_values("Month").reset_index(drop=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=monthly_avg["Month_Name"],
        y=monthly_avg[target_col],
        name="Average Monthly Demand",
        marker=dict(
            color=monthly_avg[target_col],
            colorscale="Blues",
            showscale=True,
            colorbar=dict(title="Demand")
        )
    ))

    fig.update_layout(
        title="Seasonal Pattern: Average Tourism Demand by Month",
        xaxis_title="Month",
        yaxis_title="Average Tourists",
        template="plotly_white"
    )
    return fig


def plot_actual_vs_predicted(test_plot_df: pd.DataFrame):
    """
    Plot actual test data alongside SARIMA and XGBoost predictions (FR-019).
    """
    if not HAS_PLOTLY:
        return None

    fig = go.Figure()

    # Actual Observations
    fig.add_trace(go.Scatter(
        x=test_plot_df["Date"],
        y=test_plot_df["Actual"],
        mode="lines+markers",
        name="Actual Observations",
        line=dict(color="#2ca02c", width=3),
        marker=dict(size=7, symbol="circle")
    ))

    # SARIMA
    if "SARIMA" in test_plot_df.columns:
        fig.add_trace(go.Scatter(
            x=test_plot_df["Date"],
            y=test_plot_df["SARIMA"],
            mode="lines+markers",
            name="SARIMA Prediction",
            line=dict(color="#1f77b4", width=2, dash="dash"),
            marker=dict(size=5, symbol="diamond")
        ))

    # XGBoost
    if "XGBoost" in test_plot_df.columns:
        fig.add_trace(go.Scatter(
            x=test_plot_df["Date"],
            y=test_plot_df["XGBoost"],
            mode="lines+markers",
            name="XGBoost Prediction",
            line=dict(color="#d62728", width=2, dash="dot"),
            marker=dict(size=5, symbol="square")
        ))

    fig.update_layout(
        title="Model Evaluation: Actual vs Predicted Demand (Hold-out Test Period)",
        xaxis_title="Date",
        yaxis_title="Tourist Arrivals",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def plot_future_forecast(hist_df: pd.DataFrame, forecast_df: pd.DataFrame, date_col: str = "Date", target_col: str = "Tourism_Demand"):
    """
    Plot historical observations seamlessly joined with future forecasts and confidence bounds.
    """
    if not HAS_PLOTLY:
        return None

    fig = go.Figure()

    # Show recent historical demand (last 24 months for clean readability)
    recent_hist = hist_df.tail(24).copy()
    fig.add_trace(go.Scatter(
        x=recent_hist[date_col],
        y=recent_hist[target_col],
        mode="lines+markers",
        name="Historical Actual",
        line=dict(color="#333333", width=2.5)
    ))

    # Confidence Interval Shading
    if "Upper_CI" in forecast_df.columns and "Lower_CI" in forecast_df.columns:
        fig.add_trace(go.Scatter(
            x=forecast_df["Date"],
            y=forecast_df["Upper_CI"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip"
        ))
        fig.add_trace(go.Scatter(
            x=forecast_df["Date"],
            y=forecast_df["Lower_CI"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(31, 119, 180, 0.18)",
            name="95% Confidence Interval"
        ))

    # Forecast Line
    model_label = forecast_df["Model"].iloc[0] if "Model" in forecast_df else "Forecast"
    fig.add_trace(go.Scatter(
        x=forecast_df["Date"],
        y=forecast_df["Predicted_Demand"],
        mode="lines+markers",
        name=f"{model_label} Future Forecast",
        line=dict(color="#1f77b4", width=3, dash="solid"),
        marker=dict(size=7, color="#1f77b4")
    ))

    fig.update_layout(
        title=f"Future Tourism Demand Projections ({model_label})",
        xaxis_title="Timeline",
        yaxis_title="Projected Tourist Demand",
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def plot_model_comparison_bar(comp_df: pd.DataFrame):
    """Plot side-by-side bar chart of evaluation metrics (FR-017)."""
    if not HAS_PLOTLY:
        return None

    metrics = ["MAE", "RMSE", "MAPE (%)"]
    available_metrics = [m for m in metrics if m in comp_df.columns]

    fig = go.Figure()
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    for i, metric in enumerate(available_metrics):
        fig.add_trace(go.Bar(
            name=metric,
            x=comp_df["Model"],
            y=comp_df[metric],
            text=comp_df[metric].round(2),
            textposition="auto",
            marker_color=colors[i % len(colors)]
        ))

    fig.update_layout(
        title="Model Performance Comparison (Lower is Better)",
        barmode="group",
        xaxis_title="Model",
        yaxis_title="Error Metric Value",
        template="plotly_white"
    )
    return fig
