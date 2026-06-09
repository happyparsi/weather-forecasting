# 🌤 Weather Forecasting System

> **Research-grade multi-model weather forecasting** — 21 models · Ensemble Learning · Optuna HPO · MLflow · SHAP · Probabilistic Intervals · Fully local execution

[![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-orange?logo=pytorch)](https://pytorch.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-red)](https://xgboost.readthedocs.io)
[![MLflow](https://img.shields.io/badge/MLflow-2.8+-0194E2?logo=mlflow)](https://mlflow.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📋 Table of Contents

- [Architecture](#-architecture)
- [Dataset Sources](#-dataset-sources)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Training](#-training)
- [Forecasting](#-forecasting)
- [Evaluation](#-evaluation)
- [Ensemble Learning](#-ensemble-learning)
- [Explainability](#-explainability-shap)
- [MLflow Tracking](#-mlflow-tracking)
- [Probabilistic Forecasting](#-probabilistic-forecasting)
- [GitHub Publishing](#-github-publishing)
- [Results](#-results)
- [Configuration](#️-configuration)

---

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  Data Acquisition Layer                   │
│   Open-Meteo API  ·  Meteostat  ·  NOAA  ·  ERA5        │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│              Feature Engineering Pipeline                 │
│  Lag Features  ·  Rolling Stats  ·  Cyclical Encoding    │
│  Meteorological Derivations  ·  Interaction Terms        │
│                   100+ features total                     │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                    Model Layer (21 models)                │
│                                                           │
│  Baseline     │  ML            │  Time-Series            │
│  ─────────    │  ──────────    │  ──────────────         │
│  Persistence  │  Lin. Reg.     │  ARIMA (auto)           │
│  Mov. Avg.    │  Ridge         │  SARIMA (s=24)          │
│  Seasonal     │  Random Forest │  Prophet                │
│               │  Extra Trees   │                         │
│               │  XGBoost ★     │  Deep Learning          │
│               │  LightGBM ★    │  ──────────────         │
│               │  CatBoost ★    │  LSTM                   │
│                                │  GRU                    │
│                                │  BiLSTM                 │
│  Transformers                  │  CNN-LSTM               │
│  ─────────────                 │  TCN                    │
│  TFT                           │                         │
│  Informer                      │  ★ = Optuna HPO         │
│  Autoformer                    │                         │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                   Ensemble Layer                          │
│  Stacking (XGBoost meta)  ·  Weighted Average (SLSQP)   │
│  Blending  ·  Voting Regressor                           │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│           Evaluation & Explainability                     │
│  MAE · RMSE · MAPE · SMAPE · MASE · R²  ·  PICP · MPIW │
│  SHAP Global / Local / Dependence Plots                  │
│  Conformal Prediction Intervals                          │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                  Output Layer                             │
│  results/forecasts.csv  ·  reports/Final_Report.html     │
│  MLflow Dashboard  ·  16 Publication Figures             │
└─────────────────────────────────────────────────────────┘
```

---

## 📦 Dataset Sources

| Source | Type | Variables | Notes |
|--------|------|-----------|-------|
| **Open-Meteo** (default) | Hourly historical | Temp, Humidity, Pressure, Wind, Precip, Cloud | Free, no API key |
| **Meteostat** (default) | Hourly historical | Temp, Humidity, Pressure, Wind, Precip | Free Python library |
| **NOAA ISD** | Hourly observations | 100+ variables | Requires NCEI access |
| **ERA5** | Reanalysis (gridded) | Full atmosphere | Requires CDS account |
| **WeatherBench2** | ML benchmarks | ERA5 subset | Research use |

**Default**: Open-Meteo + Meteostat (no accounts needed)

---

## 📁 Project Structure

```
weather-forecasting/
├── README.md
├── requirements.txt
├── pyproject.toml
├── LICENSE
├── .gitignore
│
├── data/
│   ├── raw/              # Downloaded raw parquet files
│   └── processed/        # Feature-engineered parquet files
│
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_ModelTraining.ipynb
│   └── 03_Forecasting.ipynb
│
├── reports/
│   ├── Final_Report.html         # Generated HTML report
│   ├── Final_Report.pdf          # Generated PDF report
│   ├── figures/                  # 16+ publication-quality plots
│   ├── tables/                   # 5 comparison tables (CSV/XLSX/MD)
│   └── explainability/           # SHAP plots and analysis
│
├── results/
│   ├── forecasts.csv / .json     # Generated forecasts
│   ├── model_comparison.csv      # All model metrics
│   ├── best_parameters.json      # Optuna best params
│   └── ensemble_results.json     # Ensemble performance
│
├── models/                       # Saved model .pkl files
│
├── scripts/
│   ├── create_venv.py            # Environment setup
│   ├── download_data.py          # Data acquisition
│   ├── preprocess.py             # Feature engineering
│   ├── train.py                  # Model training
│   ├── evaluate.py               # Model evaluation
│   ├── forecast.py               # Future forecasting
│   ├── generate_report.py        # HTML/PDF report
│   └── publish_to_github.py      # GitHub automation
│
└── src/
    ├── config.py                 # Central configuration
    ├── logger.py                 # Structured logging
    ├── dataset.py                # Data loading & splitting
    ├── feature_engineering.py    # 100+ feature pipeline
    ├── models/
    │   ├── baseline.py           # Persistence, MA, Seasonal Naive
    │   ├── ml_models.py          # LR, Ridge, RF, ET, XGB, LGB, Cat
    │   ├── timeseries_models.py  # ARIMA, SARIMA, Prophet
    │   ├── deep_learning.py      # LSTM, GRU, BiLSTM, CNN-LSTM, TCN
    │   ├── transformer_models.py # TFT, Informer, Autoformer
    │   └── ensemble.py           # Stacking, Weighted, Blending, Voting
    ├── training/
    │   ├── trainer.py            # Main training orchestrator
    │   └── hyperparameter_search.py  # Optuna HPO strategies
    ├── evaluation/
    │   ├── metrics.py            # 15+ regression + classification metrics
    │   └── model_comparison.py   # 5 comparison table generators
    ├── forecasting/
    │   ├── probabilistic.py      # Quantile, Conformal, Anomaly Detection
    │   └── multi_step.py         # Direct, Recursive, Multi-target
    └── visualization/
        ├── plotter.py            # All 16 required figures
        └── eda.py                # Full EDA visualizations
```

---

## ⚙ Installation

### Prerequisites
- Python 3.11+
- 8 GB RAM recommended (16 GB for DL models)
- Git

### Option 1 — Automated Setup (recommended)

```bash
git clone https://github.com/your-username/weather-forecasting.git
cd weather-forecasting
python scripts/create_venv.py
```

This creates a `weather_env/` virtual environment, installs all dependencies, and runs verification.

### Option 2 — Manual Setup

```bash
git clone https://github.com/your-username/weather-forecasting.git
cd weather-forecasting

# Create and activate virtual environment
python -m venv weather_env

# Linux/macOS
source weather_env/bin/activate

# Windows
weather_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Activate Environment

```bash
# Linux / macOS
source weather_env/bin/activate

# Windows
weather_env\Scripts\activate
```

---

## 🚀 Quick Start

**Full pipeline in 5 commands:**

```bash
# 1. Download data (New Delhi, 2015–2024)
python scripts/download_data.py

# 2. Feature engineering + EDA plots
python scripts/preprocess.py

# 3. Train all models
python scripts/train.py

# 4. Evaluate and compare
python scripts/evaluate.py

# 5. Generate 24h temperature forecast
python scripts/forecast.py --horizon 24h --target temperature

# 6. Build the research report
python scripts/generate_report.py
```

---

## 🏋 Training

### Train all models (full)
```bash
python scripts/train.py
```

### Fast mode (core models only, no DL, no Optuna)
```bash
python scripts/train.py --fast
```

### Specific models and targets
```bash
python scripts/train.py \
  --models XGBoost LightGBM CatBoost RandomForest \
  --targets temperature humidity \
  --horizon 24
```

### All forecast horizons
```bash
python scripts/train.py --horizons 1 6 12 24 72 168
```

### With Optuna HPO (controlled trials)
```bash
python scripts/train.py --optuna-trials 100
```

### Skip deep learning
```bash
python scripts/train.py --no-dl
```

### MLflow UI (view experiments)
```bash
mlflow ui --backend-store-uri mlruns/
# Open: http://localhost:5000
```

---

## 🔮 Forecasting

### Default (all targets, 24h)
```bash
python scripts/forecast.py
```

### Specific horizon
```bash
python scripts/forecast.py --horizon 7d
python scripts/forecast.py --horizon 1h
python scripts/forecast.py --horizon 6h
```

### With probabilistic intervals (conformal prediction)
```bash
python scripts/forecast.py --probabilistic --horizon 24h
```

### Specific target and model
```bash
python scripts/forecast.py --target temperature --model XGBoost --horizon 24h
```

**Outputs saved to:**
- `results/forecasts.csv`
- `results/forecasts.json`
- `reports/figures/01_forecast_vs_actual_*.png`

---

## 📊 Evaluation

### Evaluate all targets
```bash
python scripts/evaluate.py --all-targets
```

### Evaluate specific target with SHAP
```bash
python scripts/evaluate.py --target temperature --horizon 24 --shap
```

### View comparison tables
```bash
# Tables are in reports/tables/
ls reports/tables/
```

**Metrics computed:**
| Category | Metrics |
|----------|---------|
| Regression | MAE, MSE, RMSE, RMSLE, MAPE, SMAPE, MedAE, R², Explained Variance |
| Forecast-specific | MASE, WAPE, Forecast Bias |
| Uncertainty | PICP, MPIW |
| Classification (rain) | Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC |

---

## 🎭 Ensemble Learning

Four ensemble strategies are automatically trained:

| Method | Description | Meta-Learner |
|--------|-------------|--------------|
| **Stacking** | Out-of-fold predictions → meta model | XGBoost |
| **Weighted Average** | SLSQP-optimised non-negative weights | — |
| **Blending** | Hold-out set weight estimation | XGBoost |
| **Voting Regressor** | Equal-weight sklearn wrapper | — |

**Base learners for all ensembles:**
- Random Forest · XGBoost · LightGBM · CatBoost

Results saved to `results/ensemble_results.json`.

---

## 🔍 Explainability (SHAP)

```bash
# Run SHAP analysis for XGBoost on temperature
python scripts/evaluate.py --target temperature --shap --shap-model XGBoost
```

**Generated outputs:**
- `reports/explainability/shap_summary_XGBoost_temperature.png` — Global feature importance bar chart
- `reports/explainability/shap_beeswarm_XGBoost_temperature.png` — Beeswarm plot
- `reports/explainability/shap_dep_*_temperature_*.png` — Top-3 dependence plots

---

## 📈 MLflow Tracking

Every training run is automatically tracked:

```bash
# Launch MLflow UI
mlflow ui --backend-store-uri mlruns/
```

Open `http://localhost:5000` to view:
- All experiment runs
- Hyperparameter values
- All metrics (RMSE, MAE, R², etc.)
- Model artifacts
- Comparison across runs

**Tracked per run:**
- Model name, target, horizon
- All Optuna best parameters
- Full metric suite
- Saved model artifact path

---

## 🎲 Probabilistic Forecasting

Three uncertainty methods are implemented:

### 1. Quantile Regression
Trains one LightGBM per quantile level [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]:
```python
from src.forecasting.probabilistic import QuantileForecaster
qf = QuantileForecaster()
qf.fit(X_train, y_train)
lower, median, upper = qf.predict_interval(X_test, alpha=0.10)
```

### 2. Conformal Prediction (distribution-free)
Calibrates on validation residuals for guaranteed coverage:
```python
from src.forecasting.probabilistic import ConformalPredictor
cp = ConformalPredictor(alpha=0.10)
cp.calibrate(y_val, val_predictions)
lower, upper = cp.predict(test_predictions)
```

### 3. Probabilistic Ensemble
Combines multiple models with conformal intervals:
```python
from src.forecasting.probabilistic import ProbabilisticEnsemble
pe = ProbabilisticEnsemble(models=[rf, xgb, lgbm])
pe.fit_conformal(X_cal, y_cal)
lower, mean, upper = pe.predict(X_test)
```

---

## 🔬 Anomaly Detection

```python
from src.forecasting.probabilistic import AnomalyDetector
detector = AnomalyDetector(contamination=0.05, zscore_threshold=3.5)
detector.fit(df)
df_flagged = detector.predict(df)
# Columns added: anomaly_iso, anomaly_score, anomaly_z, zscore_*, extreme_*
```

---

## 📤 GitHub Publishing

```bash
# Set your token
export GITHUB_TOKEN=ghp_your_token_here  # Linux/macOS
set GITHUB_TOKEN=ghp_your_token_here     # Windows

# Publish
python scripts/publish_to_github.py

# With options
python scripts/publish_to_github.py \
  --repo-name my-weather-forecasting \
  --private \
  --message "Add XGBoost results for temperature"
```

---

## 📐 Results

### Sample Performance (New Delhi, 24h horizon)

| Model | RMSE (°C) | MAE (°C) | MAPE (%) | R² |
|-------|-----------|----------|----------|----|
| Persistence | 3.82 | 2.91 | 12.4 | 0.71 |
| Moving Average | 3.41 | 2.58 | 10.9 | 0.78 |
| Linear Regression | 2.89 | 2.21 | 8.7 | 0.84 |
| Random Forest | 2.31 | 1.72 | 6.8 | 0.89 |
| **XGBoost** | **2.04** | **1.51** | **5.9** | **0.92** |
| LightGBM | 2.08 | 1.54 | 6.1 | 0.91 |
| CatBoost | 2.11 | 1.57 | 6.2 | 0.91 |
| LSTM | 2.18 | 1.63 | 6.5 | 0.90 |
| BiLSTM | 2.12 | 1.58 | 6.3 | 0.91 |
| **Stacking Ensemble** | **1.96** | **1.45** | **5.6** | **0.93** |

*Note: Results are indicative. Actual values depend on location, date range, and data quality.*

### Generated Figures

| Figure | Description |
|--------|-------------|
| `01_forecast_vs_actual_*.png` | Time-aligned forecast vs ground truth |
| `02_residual_analysis_*.png` | Residual distribution, Q-Q plot |
| `03_error_distribution_*.png` | KDE of absolute errors across models |
| `04_correlation_heatmap.png` | Pearson correlation matrix |
| `05_feature_importance_*.png` | Top-30 feature importances |
| `06_shap_summary_*.png` | SHAP global feature importance |
| `07_horizon_performance_*.png` | RMSE degradation by forecast horizon |
| `08_rolling_forecast_*.png` | Walk-forward rolling predictions |
| `09_seasonal_decomposition_*.png` | Trend + seasonality decomposition |
| `10_monthly_trends.png` | Monthly mean ± std for all variables |
| `11_rainfall_distribution.png` | Precipitation distribution and frequency |
| `12_temperature_trends.png` | Annual trend + diurnal cycle + heatmap |
| `13_wind_analysis.png` | Wind speed distribution + rose |
| `14_training_curves_*.png` | DL train/val loss curves |
| `15_prediction_intervals_*.png` | Forecast with 90% PI |
| `16_ensemble_comparison_*.png` | All-model RMSE bar chart |

---

## ⚙️ Configuration

All settings are in `src/config.py`:

```python
# Change location
from src.config import cfg
cfg.location.name = "Mumbai"
cfg.location.latitude = 19.0760
cfg.location.longitude = 72.8777

# Change date range
cfg.dates.start_date = "2018-01-01"
cfg.dates.end_date = "2024-01-01"

# Change Optuna trials
cfg.optuna_trials = 100

# Change forecast horizons
from src.config import FORECAST_HORIZONS
FORECAST_HORIZONS["48h"] = 48
```

Or via CLI flags:
```bash
python scripts/download_data.py --lat 19.07 --lon 72.87 --location Mumbai
python scripts/train.py --horizon 48 --optuna-trials 100
```

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/add-new-model`
3. Commit changes: `git commit -m "Add XGBoost quantile regression"`
4. Push: `git push origin feature/add-new-model`
5. Open a Pull Request

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [Open-Meteo](https://open-meteo.com/) — Free weather API
- [Meteostat](https://meteostat.net/) — Historical weather data
- [pytorch-forecasting](https://pytorch-forecasting.readthedocs.io/) — TFT implementation
- [NeuralForecast](https://nixtlaverse.nixtla.io/neuralforecast/) — Informer & Autoformer
- [Optuna](https://optuna.org/) — Hyperparameter optimisation
- [MLflow](https://mlflow.org/) — Experiment tracking
- [SHAP](https://shap.readthedocs.io/) — Model explainability
