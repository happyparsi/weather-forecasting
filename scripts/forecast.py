#!/usr/bin/env python3
"""
Weather Forecasting System — Forecast Script.

Loads the best trained model(s) and generates future weather predictions.

Usage
-----
    python scripts/forecast.py
    python scripts/forecast.py --horizon 24h
    python scripts/forecast.py --horizon 7d --target all
    python scripts/forecast.py --model XGBoost --target temperature --horizon 24h
    python scripts/forecast.py --probabilistic
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.config import (
    FORECAST_HORIZONS,
    MODELS_DIR,
    REGRESSION_TARGETS,
    RESULTS_DIR,
    cfg,
)
from src.dataset import get_X_y, load_featured_data, temporal_split
from src.feature_engineering import WeatherFeatureEngineer
from src.forecasting.probabilistic import ConformalPredictor, QuantileForecaster
from src.logger import get_logger
from src.visualization.plotter import WeatherPlotter

log = get_logger("weather.forecast")


# ═══════════════════════════════════════════════════════════════════════════════
#  Model Loading
# ═══════════════════════════════════════════════════════════════════════════════
def load_best_model(target: str, horizon: int) -> Tuple[Optional[Any], str]:
    """
    Load the best model for a given target and horizon.
    Selection is based on the evaluation CSV (lowest RMSE).
    Falls back to discovering any available .pkl.
    """
    # Try to find from evaluation results
    eval_csv = RESULTS_DIR / f"evaluation_{target}_{horizon}h.csv"
    if eval_csv.exists():
        try:
            df = pd.read_csv(eval_csv)
            best_name = df.sort_values("rmse").iloc[0]["model"]
            model_path = MODELS_DIR / f"{best_name}_{target}_{horizon}h.pkl"
            if model_path.exists():
                with open(model_path, "rb") as fh:
                    model = pickle.load(fh)
                log.info(f"Loaded best model: {best_name} for {target}@{horizon}h")
                return model, best_name
        except Exception as e:
            log.debug(f"Could not load from eval CSV: {e}")

    # Fallback: find any model matching the pattern
    candidates = list(MODELS_DIR.glob(f"*_{target}_{horizon}h.pkl"))
    if candidates:
        path = candidates[0]
        with open(path, "rb") as fh:
            model = pickle.load(fh)
        name = path.stem.split(f"_{target}_{horizon}h")[0]
        log.info(f"Loaded model: {name} for {target}@{horizon}h")
        return model, name

    # Last resort: any pkl in models/
    all_pkls = list(MODELS_DIR.glob("*.pkl"))
    if all_pkls:
        path = all_pkls[0]
        with open(path, "rb") as fh:
            model = pickle.load(fh)
        log.info(f"Loaded fallback model from: {path.name}")
        return model, path.stem

    log.warning(f"No saved models found for {target}@{horizon}h")
    return None, "None"


# ═══════════════════════════════════════════════════════════════════════════════
#  Feature Extraction for Forecasting
# ═══════════════════════════════════════════════════════════════════════════════
def get_forecast_features(
    df: pd.DataFrame,
    target: str,
    horizon: int,
    n_last_rows: int = 200,
) -> Tuple[np.ndarray, List[str], pd.Series]:
    """
    Extract the most recent feature window to use as input for forecasting.
    """
    # Use the last n_last_rows as the "future" input context
    recent = df.tail(n_last_rows)
    X, y = get_X_y(recent, target, horizon=horizon)
    feature_cols = [c for c in X.columns if X[c].notna().any()]
    X_arr = X[feature_cols].fillna(0).values
    return X_arr, feature_cols, y


# ═══════════════════════════════════════════════════════════════════════════════
#  Single Target Forecast
# ═══════════════════════════════════════════════════════════════════════════════
def forecast_target(
    df: pd.DataFrame,
    target: str,
    horizon_key: str,
    model_name: Optional[str] = None,
    probabilistic: bool = False,
) -> pd.DataFrame:
    """
    Generate forecasts for a single target.

    Returns a DataFrame with columns: [timestamp, target, predicted, lower, upper]
    """
    horizon = FORECAST_HORIZONS[horizon_key]
    log.info(f"Forecasting {target} for {horizon_key} ({horizon}h) …")

    # Load model
    if model_name:
        model_path = MODELS_DIR / f"{model_name}_{target}_{horizon}h.pkl"
        if model_path.exists():
            with open(model_path, "rb") as fh:
                model = pickle.load(fh)
        else:
            model, model_name = load_best_model(target, horizon)
    else:
        model, model_name = load_best_model(target, horizon)

    if model is None:
        log.error(f"No model available for {target}@{horizon}h")
        return pd.DataFrame()

    # Get test data
    _, val_df, test_df = temporal_split(df)
    X_test, y_test = get_X_y(test_df, target, horizon=horizon)
    feature_cols = [c for c in X_test.columns if X_test[c].notna().any()]
    X_arr = X_test[feature_cols].fillna(0).values
    y_arr = y_test.values

    # Predict
    try:
        if hasattr(model, "predict"):
            import inspect
            sig_params = list(inspect.signature(model.predict).parameters.keys())
            if "n_steps" in sig_params or "n_periods" in sig_params:
                preds = model.predict(len(y_arr))
            else:
                preds = model.predict(X_arr)
        else:
            log.error("Model has no predict method.")
            return pd.DataFrame()
    except Exception as e:
        log.error(f"Prediction failed: {e}")
        return pd.DataFrame()

    n = min(len(preds), len(y_arr))
    preds = np.array(preds[:n]).flatten()
    y_actual = y_arr[:n]

    # Timestamps for the forecast window
    test_timestamps = test_df.index[:n]
    future_timestamps = pd.date_range(
        start=test_timestamps[-1] if len(test_timestamps) > 0 else pd.Timestamp.now(),
        periods=horizon + 1,
        freq="h",
    )[1:]

    # Probabilistic intervals (if requested)
    lower = np.full(n, np.nan)
    upper = np.full(n, np.nan)

    if probabilistic:
        try:
            conformal = ConformalPredictor(alpha=0.10)
            # Calibrate on val set
            X_val, y_val = get_X_y(val_df, target, horizon=horizon)
            X_val_arr = X_val[feature_cols].fillna(0).values
            val_preds = model.predict(X_val_arr)
            n_v = min(len(val_preds), len(y_val))
            conformal.calibrate(y_val.values[:n_v], val_preds[:n_v])
            lower, upper = conformal.predict(preds)
            coverage = conformal.coverage(y_actual, lower, upper)
            log.info(f"  Conformal coverage: {coverage*100:.1f}%")
        except Exception as e:
            log.warning(f"  Probabilistic intervals failed: {e}")

    # Build result DataFrame
    result = pd.DataFrame({
        "timestamp": test_timestamps,
        "target": target,
        "model": model_name,
        "horizon_key": horizon_key,
        "horizon_h": horizon,
        "actual": y_actual,
        "predicted": preds,
        "lower_90": lower,
        "upper_90": upper,
    })

    return result


# ═══════════════════════════════════════════════════════════════════════════════
#  Multi-Target Forecast
# ═══════════════════════════════════════════════════════════════════════════════
def run_forecast(
    targets: List[str],
    horizon_key: str,
    model_name: Optional[str] = None,
    probabilistic: bool = False,
) -> pd.DataFrame:
    log.info("=" * 60)
    log.info("Weather Forecasting System — Generating Forecasts")
    log.info(f"  Targets  : {targets}")
    log.info(f"  Horizon  : {horizon_key}")
    log.info(f"  Prob PI  : {probabilistic}")
    log.info("=" * 60)

    df = load_featured_data()
    all_results = []
    plotter = WeatherPlotter()

    for target in targets:
        try:
            result = forecast_target(df, target, horizon_key, model_name, probabilistic)
            if not result.empty:
                all_results.append(result)

                # Visualize
                y_t = result["actual"].values
                y_p = result["predicted"].values
                horizon = FORECAST_HORIZONS[horizon_key]
                model_n = result["model"].iloc[0]

                plotter.plot_forecast_vs_actual(
                    y_t, y_p,
                    target=target,
                    horizon=horizon,
                    model_name=model_n,
                    n_show=min(500, len(y_t)),
                )

                if probabilistic and result["lower_90"].notna().any():
                    plotter.plot_prediction_intervals(
                        y_t, y_p,
                        result["lower_90"].values,
                        result["upper_90"].values,
                        target=target,
                    )

                log.info(f"  {target}: {len(result):,} forecast steps generated.")
        except Exception as e:
            log.error(f"Forecast failed for {target}: {e}")

    if not all_results:
        log.error("No forecasts generated.")
        return pd.DataFrame()

    combined = pd.concat(all_results, ignore_index=True)

    # Save outputs
    csv_path = RESULTS_DIR / "forecasts.csv"
    combined.to_csv(csv_path, index=False)
    log.info(f"Forecasts saved → {csv_path}")

    json_path = RESULTS_DIR / "forecasts.json"
    combined.to_json(json_path, orient="records", date_format="iso", indent=2)
    log.info(f"Forecasts saved → {json_path}")

    # Summary table
    print("\n" + "═" * 70)
    print(f"  FORECAST SUMMARY — Horizon: {horizon_key}")
    print("═" * 70)
    summary = combined.groupby("target").agg(
        model=("model", "first"),
        steps=("predicted", "count"),
        pred_mean=("predicted", "mean"),
        pred_std=("predicted", "std"),
    ).round(3)
    print(summary.to_string())
    print("═" * 70 + "\n")

    return combined


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate weather forecasts.")
    p.add_argument("--horizon", type=str, default="24h",
                   choices=list(FORECAST_HORIZONS.keys()),
                   help="Forecast horizon (default: 24h)")
    p.add_argument("--target", type=str, default="all",
                   help="Target variable or 'all' (default: all)")
    p.add_argument("--model", type=str, default=None,
                   help="Model name to use (default: best model)")
    p.add_argument("--probabilistic", action="store_true",
                   help="Generate prediction intervals via conformal prediction")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    targets = REGRESSION_TARGETS if args.target == "all" else [args.target]
    run_forecast(
        targets=targets,
        horizon_key=args.horizon,
        model_name=args.model,
        probabilistic=args.probabilistic,
    )
