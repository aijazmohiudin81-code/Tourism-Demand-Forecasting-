# System Architecture Document

## 1. High-Level Architecture Overview

```mermaid
graph TD
    User([👤 User / Student]) -->|Interacts| UI[🖥️ Streamlit Frontend Dashboard]
    
    subgraph UI_Pages [Streamlit Pages]
        P1[Page 1: Upload & Validation]
        P2[Page 2: EDA & Seasonality]
        P3[Page 3: Forecasting Models]
        P4[Page 4: Model Evaluation]
        P5[Page 5: Export & Reports]
    end
    
    UI --> UI_Pages

    subgraph Backend_Logic [Python Core Engine - src/]
        Loader[data_loader.py]
        Validator[data_validation.py]
        Preprocess[preprocessing.py]
        EDA[eda.py]
        FE[feature_engineering.py]
        SARIMA[sarima_model.py]
        XGB[xgboost_model.py]
        Controller[forecasting.py]
        Eval[evaluation.py]
        Viz[visualization.py]
        Utils[utils.py]
    end

    UI_Pages --> Backend_Logic

    subgraph Persistence [Storage & Database]
        DB[(tourism.db - SQLite)]
        ModelsDir[models/*.pkl]
        OutputsDir[outputs/forecasts/ & figures/]
    end

    Backend_Logic --> Persistence

    subgraph AI_Layer [Optional AI Layer]
        Ollama[🦙 Ollama Local REST API]
        Qwen[Model: Qwen2.5-1.5B]
        Ollama --> Qwen
    end

    Utils -.->|Optional HTTP| Ollama
```

---

## 2. Core Development & Data Lifecycle

The end-to-end operational pipeline progresses systematically:

1. **Dataset Ingestion**: `data_loader.py` ingests raw CSV.
2. **Schema & Quality Validation**: `data_validation.py` enforces mandatory fields (`Date`, `Tourism_Demand`), verifies non-negativity, temporal frequency, and checks row volume against $N \ge 12$ threshold.
3. **Data Cleaning & Standardization**: `preprocessing.py` standardizes date timestamps, handles duplicate dates by grouping, applies linear/forward interpolation for missing intervals, and tags statistical outliers via IQR.
4. **Exploratory Data Analysis**: `eda.py` computes summary measures (mean, median, standard deviation, skewness) and determines trend direction via regression slopes.
5. **Feature Engineering**: `feature_engineering.py` derives cyclical trigonometric features ($\sin/\cos$), lag predictors ($t-1, t-2, t-12$), and rolling window statistics without lookahead bias.
6. **Chronological Model Training**: `forecasting.py` partitions data into a chronological training set and hold-out test set (last 12 months). Fits SARIMA and XGBoost.
7. **Model Evaluation & Benchmarking**: `evaluation.py` calculates MAE, RMSE, and MAPE metrics on hold-out data.
8. **Future Projections**: Re-fits the model on the full historical series to generate $h$-step forecasts (1, 3, 6, 12 months) with confidence bands.
9. **Interactive UI & Export**: `visualization.py` and `app.py` render interactive charts, log predictions to SQLite, export CSVs, and trigger narrative explanations.
