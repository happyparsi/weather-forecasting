"""
Central configuration for the Weather Forecasting System.
All constants, paths, model parameters, and feature definitions live here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ── Project Root ──────────────────────────────────────────────────────────────
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = ROOT_DIR / "models"
RESULTS_DIR: Path = ROOT_DIR / "results"
REPORTS_DIR: Path = ROOT_DIR / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
TABLES_DIR: Path = REPORTS_DIR / "tables"
EXPLAINABILITY_DIR: Path = REPORTS_DIR / "explainability"
SCRIPTS_DIR: Path = ROOT_DIR / "scripts"
SRC_DIR: Path = ROOT_DIR / "src"
MLRUNS_DIR: Path = ROOT_DIR / "mlruns"
LOGS_DIR: Path = ROOT_DIR / "logs"

# Ensure directories exist
for _d in [
    RAW_DIR, PROCESSED_DIR, MODELS_DIR, RESULTS_DIR,
    FIGURES_DIR, TABLES_DIR, EXPLAINABILITY_DIR, LOGS_DIR,
]:
    _d.mkdir(parents=True, exist_ok=True)


# ── Default Location ──────────────────────────────────────────────────────────
@dataclass
class LocationConfig:
    name: str = "New Delhi"
    latitude: float = 28.6139
    longitude: float = 77.2090
    altitude: float = 216.0
    timezone: str = "Asia/Kolkata"


# ── Date Range ────────────────────────────────────────────────────────────────
@dataclass
class DateConfig:
    start_date: str = "2015-01-01"
    end_date: str = "2024-12-31"


# ── Target Variables ──────────────────────────────────────────────────────────
REGRESSION_TARGETS: List[str] = [
    "temperature",
    "humidity",
    "pressure",
    "wind_speed",
    "precipitation",
]

CLASSIFICATION_TARGETS: List[str] = [
    "rain_flag",  # binary: 0/1
]

ALL_TARGETS: List[str] = REGRESSION_TARGETS + CLASSIFICATION_TARGETS

# ── Forecast Horizons ─────────────────────────────────────────────────────────
FORECAST_HORIZONS: Dict[str, int] = {
    "1h": 1,
    "6h": 6,
    "12h": 12,
    "24h": 24,
    "3d": 72,
    "7d": 168,
}

DEFAULT_HORIZON: str = "24h"

# ── Raw Column Mapping (Meteostat → internal names) ───────────────────────────
METEOSTAT_COL_MAP: Dict[str, str] = {
    "temp": "temperature",
    "rhum": "humidity",
    "pres": "pressure",
    "wspd": "wind_speed",
    "wdir": "wind_direction",
    "prcp": "precipitation",
    "snow": "snow",
    "coco": "weather_code",
}

OPENMETEO_COL_MAP: Dict[str, str] = {
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "surface_pressure": "pressure",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_direction",
    "precipitation": "precipitation",
    "weather_code": "weather_code",
}

# ── Feature Engineering ───────────────────────────────────────────────────────
LAG_PERIODS: List[int] = [1, 3, 6, 12, 24, 48]
ROLLING_WINDOWS: List[int] = [3, 6, 12, 24, 48]

CYCLICAL_FEATURES: Dict[str, int] = {
    "hour": 24,
    "day_of_week": 7,
    "month": 12,
    "day_of_year": 365,
}

INTERACTION_PAIRS: List[Tuple[str, str]] = [
    ("humidity", "temperature"),
    ("pressure", "temperature"),
    ("wind_speed", "precipitation"),
]

# ── Sequence Length for Deep Learning ────────────────────────────────────────
SEQUENCE_LENGTH: int = 48  # hours of history for DL models

# ── Train / Validation / Test Split ──────────────────────────────────────────
TRAIN_RATIO: float = 0.70
VAL_RATIO: float = 0.15
TEST_RATIO: float = 0.15
N_SPLITS_CV: int = 5

# ── Model Hyperparameter Search Ranges ───────────────────────────────────────
OPTUNA_N_TRIALS: int = 50
OPTUNA_TIMEOUT: int = 3600  # seconds

RANDOM_FOREST_PARAM_SPACE: Dict = {
    "n_estimators": (100, 600),
    "max_depth": (4, 20),
    "min_samples_split": (2, 20),
    "min_samples_leaf": (1, 10),
    "max_features": ["sqrt", "log2", 0.5, 0.7],
}

XGBOOST_PARAM_SPACE: Dict = {
    "n_estimators": (100, 800),
    "max_depth": (3, 12),
    "learning_rate": (1e-3, 0.3),
    "subsample": (0.6, 1.0),
    "colsample_bytree": (0.6, 1.0),
    "reg_alpha": (0.0, 10.0),
    "reg_lambda": (0.0, 10.0),
}

LGBM_PARAM_SPACE: Dict = {
    "n_estimators": (100, 800),
    "max_depth": (3, 12),
    "learning_rate": (1e-3, 0.3),
    "num_leaves": (20, 300),
    "subsample": (0.6, 1.0),
    "colsample_bytree": (0.6, 1.0),
    "reg_alpha": (0.0, 10.0),
    "reg_lambda": (0.0, 10.0),
}

CATBOOST_PARAM_SPACE: Dict = {
    "iterations": (100, 600),
    "depth": (4, 10),
    "learning_rate": (1e-3, 0.3),
    "l2_leaf_reg": (1.0, 10.0),
    "subsample": (0.6, 1.0),
}

LSTM_PARAM_SPACE: Dict = {
    "hidden_size": (32, 256),
    "num_layers": (1, 4),
    "dropout": (0.0, 0.5),
    "learning_rate": (1e-4, 1e-2),
    "batch_size": [32, 64, 128],
}

# ── Deep Learning Training ────────────────────────────────────────────────────
DL_MAX_EPOCHS: int = 100
DL_PATIENCE: int = 15
DL_BATCH_SIZE: int = 64
DL_LEARNING_RATE: float = 1e-3
DL_WEIGHT_DECAY: float = 1e-5

# ── Quantile Regression ───────────────────────────────────────────────────────
QUANTILES: List[float] = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
PREDICTION_INTERVAL_ALPHA: float = 0.10  # 90% PI

# ── Visualization ─────────────────────────────────────────────────────────────
FIGURE_DPI: int = 150
FIGURE_FORMAT: str = "png"
COLOR_PALETTE: str = "husl"
STYLE: str = "seaborn-v0_8-whitegrid"

PLOT_COLORS: Dict[str, str] = {
    "actual": "#2196F3",
    "predicted": "#FF5722",
    "residual": "#9C27B0",
    "confidence": "#4CAF50",
    "baseline": "#9E9E9E",
}

# ── MLflow ────────────────────────────────────────────────────────────────────
MLFLOW_EXPERIMENT_NAME: str = "weather-forecasting"
MLFLOW_TRACKING_URI: str = f"sqlite:///{MLRUNS_DIR / 'mlflow.db'}"

# ── Random Seed ───────────────────────────────────────────────────────────────
RANDOM_SEED: int = 42

# ── Weather Code Mapping (WMO) ────────────────────────────────────────────────
WEATHER_CODE_MAP: Dict[int, str] = {
    0: "Clear Sky",
    1: "Mainly Clear",
    2: "Partly Cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing Rime Fog",
    51: "Light Drizzle",
    53: "Moderate Drizzle",
    55: "Dense Drizzle",
    61: "Slight Rain",
    63: "Moderate Rain",
    65: "Heavy Rain",
    71: "Slight Snow",
    73: "Moderate Snow",
    75: "Heavy Snow",
    80: "Slight Showers",
    81: "Moderate Showers",
    82: "Violent Showers",
    95: "Thunderstorm",
    96: "Thunderstorm with Hail",
    99: "Thunderstorm with Heavy Hail",
}

# ── Anomaly Detection ─────────────────────────────────────────────────────────
ANOMALY_ZSCORE_THRESHOLD: float = 3.5
EXTREME_PERCENTILE: float = 99.0

# ── Global Configuration Instance ────────────────────────────────────────────
@dataclass
class Config:
    location: LocationConfig = field(default_factory=LocationConfig)
    dates: DateConfig = field(default_factory=DateConfig)
    random_seed: int = RANDOM_SEED
    n_jobs: int = -1
    verbose: int = 1

    # Paths
    raw_dir: Path = RAW_DIR
    processed_dir: Path = PROCESSED_DIR
    models_dir: Path = MODELS_DIR
    results_dir: Path = RESULTS_DIR
    figures_dir: Path = FIGURES_DIR
    tables_dir: Path = TABLES_DIR
    explainability_dir: Path = EXPLAINABILITY_DIR

    # MLflow
    mlflow_experiment: str = MLFLOW_EXPERIMENT_NAME
    mlflow_uri: str = MLFLOW_TRACKING_URI

    # Training
    train_ratio: float = TRAIN_RATIO
    val_ratio: float = VAL_RATIO
    test_ratio: float = TEST_RATIO
    n_splits_cv: int = N_SPLITS_CV
    sequence_length: int = SEQUENCE_LENGTH

    # Optuna
    optuna_trials: int = OPTUNA_N_TRIALS
    optuna_timeout: int = OPTUNA_TIMEOUT


# Singleton
cfg = Config()
