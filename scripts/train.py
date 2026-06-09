#!/usr/bin/env python3
"""
Weather Forecasting System — Training Script.

Trains all 21 models (baseline + ML + time-series + deep learning + transformers)
across all targets and forecast horizons with Optuna HPO and MLflow tracking.

Usage
-----
    python scripts/train.py
    python scripts/train.py --horizon 24 --target temperature
    python scripts/train.py --models XGBoost LightGBM CatBoost --no-optuna
    python scripts/train.py --horizon 1 6 12 24 72 168 --fast
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.config import FORECAST_HORIZONS, REGRESSION_TARGETS, cfg
from src.dataset import (
    WeatherSequenceDataset,
    get_X_y,
    load_featured_data,
    temporal_split,
)
from src.evaluation.metrics import WeatherMetrics
from src.feature_engineering import scale_features
from src.logger import get_logger
from src.models.ensemble import WeatherEnsemble
from src.training.trainer import ModelTrainer
from src.visualization.plotter import WeatherPlotter

log = get_logger("weather.train")

# Models available for CLI selection
ALL_ML_MODELS = [
    "Persistence", "MovingAverage", "SeasonalNaive",
    "LinearRegression", "RidgeRegression",
    "RandomForest", "ExtraTrees",
    "XGBoost", "LightGBM", "CatBoost",
]
ALL_DL_MODELS = ["LSTM", "GRU", "BiLSTM", "CNN-LSTM", "TCN"]
FAST_MODELS = ["Persistence", "LinearRegression", "RandomForest", "XGBoost", "LightGBM"]


def train_deep_learning(
    df: pd.DataFrame,
    target: str,
    horizon: int,
    models: list,
) -> dict:
    """Train deep learning models and return {model_name: trained_model}."""
    try:
        import torch
        from src.models.deep_learning import LSTMModel, GRUModel, BiLSTMModel, CNNLSTMModel, TCNModel
        TORCH_AVAILABLE = True
    except ImportError:
        log.warning("PyTorch not available — skipping DL models.")
        return {}

    train_df, val_df, test_df = temporal_split(df)
    X_tr, y_tr = get_X_y(train_df, target, horizon=horizon)
    X_vl, y_vl = get_X_y(val_df, target, horizon=horizon)
    X_te, y_te = get_X_y(test_df, target, horizon=horizon)

    feature_cols = [c for c in X_tr.columns if X_tr[c].notna().any()]
    X_tr = X_tr[feature_cols].fillna(0).values.astype(np.float32)
    X_vl = X_vl[feature_cols].fillna(0).values.astype(np.float32)
    X_te = X_te[feature_cols].fillna(0).values.astype(np.float32)
    y_tr, y_vl, y_te = y_tr.values.astype(np.float32), y_vl.values.astype(np.float32), y_te.values.astype(np.float32)

    # Scale
    X_tr, X_vl, X_te, scaler = scale_features(X_tr, X_vl, X_te)

    from src.dataset import WeatherSequenceDataset
    train_loader, val_loader, test_loader = WeatherSequenceDataset.build_loaders(
        X_tr, y_tr, X_vl, y_vl, X_te, y_te,
        seq_len=cfg.sequence_length, batch_size=64,
    )

    dl_registry = {
        "LSTM": LSTMModel,
        "GRU": GRUModel,
        "BiLSTM": BiLSTMModel,
        "CNN-LSTM": CNNLSTMModel,
        "TCN": TCNModel,
    }

    trained = {}
    metrics = WeatherMetrics()

    for model_name in models:
        if model_name not in dl_registry:
            continue
        log.info(f"Training {model_name} → {target}, h={horizon}h …")
        try:
            wrapper = dl_registry[model_name](input_size=X_tr.shape[1])
            wrapper.fit(train_loader, val_loader, max_epochs=50, patience=10)
            preds = wrapper.predict(test_loader)
            n = min(len(preds), len(y_te))
            metrics.evaluate(model_name, target, horizon, y_te[:n], preds[:n], y_train=y_tr)
            trained[model_name] = wrapper
            log.info(f"  {model_name} ✓")
        except Exception as e:
            log.warning(f"  {model_name} failed: {e}")

    return trained


def train_ensemble(
    df: pd.DataFrame,
    target: str,
    horizon: int,
) -> WeatherEnsemble:
    """Fit the full ensemble stack."""
    log.info(f"\nTraining Ensemble → {target}, h={horizon}h …")
    train_df, val_df, test_df = temporal_split(df)
    X_tr, y_tr = get_X_y(train_df, target, horizon=horizon)
    X_vl, y_vl = get_X_y(val_df, target, horizon=horizon)

    feature_cols = [c for c in X_tr.columns if X_tr[c].notna().any()]
    X_tr = X_tr[feature_cols].fillna(0).values
    y_tr = y_tr.values
    X_vl = X_vl[feature_cols].fillna(0).values
    y_vl = y_vl.values

    ensemble = WeatherEnsemble()
    try:
        ensemble.fit_all(X_tr, y_tr, X_vl, y_vl)
        log.info("  Ensemble fitted ✓")
    except Exception as e:
        log.warning(f"  Ensemble fitting failed: {e}")
    return ensemble


def main(args: argparse.Namespace) -> None:
    log.info("=" * 70)
    log.info("  Weather Forecasting System — Training")
    log.info("=" * 70)

    # Load feature data
    df = load_featured_data()
    log.info(f"Feature data: {df.shape[0]:,} rows × {df.shape[1]} columns")

    # Determine what to train
    targets = args.targets or REGRESSION_TARGETS
    horizons = [int(h) for h in args.horizons] if args.horizons else [args.horizon]
    models = args.models or (FAST_MODELS if args.fast else ALL_ML_MODELS)
    run_optuna = not args.no_optuna and not args.fast

    log.info(f"Targets  : {targets}")
    log.info(f"Horizons : {horizons}h")
    log.info(f"Models   : {models}")
    log.info(f"Optuna   : {run_optuna}")

    plotter = WeatherPlotter()
    all_results = {}

    for horizon in horizons:
        log.info(f"\n{'─'*60}")
        log.info(f"  Horizon: {horizon}h")
        log.info(f"{'─'*60}")

        trainer = ModelTrainer(
            df=df,
            targets=targets,
            horizon=horizon,
            run_optuna=run_optuna,
            n_optuna_trials=args.optuna_trials,
            models_to_train=models,
        )
        trained = trainer.train_all()
        all_results[horizon] = trained

        # ── Deep Learning ─────────────────────────────────────────────
        if not args.no_dl and not args.fast:
            dl_models_to_train = args.dl_models or ALL_DL_MODELS
            for target in targets:
                dl_trained = train_deep_learning(df, target, horizon, dl_models_to_train)

        # ── Ensemble ──────────────────────────────────────────────────
        if not args.no_ensemble and not args.fast:
            for target in targets:
                ensemble = train_ensemble(df, target, horizon)

        # ── Visualizations ────────────────────────────────────────────
        metrics_df = trainer.metrics.to_dataframe()
        for target in targets:
            try:
                plotter.plot_ensemble_comparison(metrics_df, target=target)
            except Exception as e:
                log.warning(f"Visualization error ({target}): {e}")

    log.info("\n" + "═" * 70)
    log.info("  Training Complete!")
    log.info("  Results saved to: results/")
    log.info("  MLflow UI: mlflow ui --backend-store-uri mlruns/")
    log.info("═" * 70 + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train weather forecasting models.")
    p.add_argument("--horizon", type=int, default=24,
                   help="Primary forecast horizon in hours (default: 24)")
    p.add_argument("--horizons", nargs="+", default=None,
                   help="Multiple horizons to train (e.g. 1 6 12 24 72 168)")
    p.add_argument("--targets", nargs="+", default=None,
                   help="Target variables (default: all regression targets)")
    p.add_argument("--models", nargs="+", default=None,
                   help="ML models to train (default: all)")
    p.add_argument("--dl-models", nargs="+", default=None,
                   help="DL models to train (default: all)")
    p.add_argument("--no-optuna", action="store_true",
                   help="Disable Optuna HPO")
    p.add_argument("--no-dl", action="store_true",
                   help="Skip deep learning models")
    p.add_argument("--no-ensemble", action="store_true",
                   help="Skip ensemble training")
    p.add_argument("--fast", action="store_true",
                   help="Fast mode: small models, no Optuna, no DL")
    p.add_argument("--optuna-trials", type=int, default=30,
                   help="Number of Optuna trials (default: 30)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
