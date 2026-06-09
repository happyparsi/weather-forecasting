"""
Multi-Step and Multi-Target Forecasting Module.

Implements:
  • Direct multi-step: train one model per horizon (fastest, most accurate)
  • Recursive multi-step: feed predictions back as inputs
  • Multi-output: predict all targets simultaneously (MultiOutputRegressor)
  • Sequence-to-Sequence: encoder-decoder for DL models
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.multioutput import MultiOutputRegressor

from src.config import FORECAST_HORIZONS, MODELS_DIR, REGRESSION_TARGETS
from src.dataset import get_X_y, temporal_split
from src.evaluation.metrics import compute_all_metrics
from src.logger import get_logger

log = get_logger("weather.multistep")


# ═══════════════════════════════════════════════════════════════════════════════
#  Direct Multi-Step Forecaster
# ═══════════════════════════════════════════════════════════════════════════════
class DirectMultiStepForecaster:
    """
    Trains one independent model per horizon step.
    Most accurate strategy — avoids error accumulation.

    Parameters
    ----------
    base_model_cls : Callable that returns a sklearn-compatible model instance.
    horizons       : List of forecast horizons in hours.
    target         : Target variable name.
    """

    def __init__(
        self,
        base_model_cls: Any,
        horizons: List[int],
        target: str = "temperature",
        model_kwargs: Optional[Dict] = None,
    ) -> None:
        self.base_model_cls = base_model_cls
        self.horizons = sorted(horizons)
        self.target = target
        self.model_kwargs = model_kwargs or {}
        self.models: Dict[int, Any] = {}
        self._feature_cols: List[str] = []

    def fit(self, df: pd.DataFrame) -> "DirectMultiStepForecaster":
        """Fit one model per horizon."""
        log.info(
            f"DirectMultiStep: fitting {len(self.horizons)} models "
            f"for target={self.target} …"
        )
        train_df, val_df, _ = temporal_split(df)
        combined = pd.concat([train_df, val_df])

        for h in self.horizons:
            X, y = get_X_y(combined, self.target, horizon=h)
            if X.empty or y.empty:
                continue

            if not self._feature_cols:
                self._feature_cols = [c for c in X.columns if X[c].notna().any()]

            X_arr = X[self._feature_cols].fillna(0).values
            y_arr = y.values

            model = self.base_model_cls(**self.model_kwargs)
            model.fit(X_arr, y_arr)
            self.models[h] = model
            log.info(f"  h={h}h fitted ✓")

        return self

    def predict(self, X: np.ndarray) -> Dict[int, np.ndarray]:
        """Return dict of {horizon: predictions}."""
        return {h: model.predict(X) for h, model in self.models.items()}

    def evaluate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Evaluate all horizon models on the test split."""
        _, _, test_df = temporal_split(df)
        records = []

        for h, model in self.models.items():
            X_test, y_test = get_X_y(test_df, self.target, horizon=h)
            if X_test.empty:
                continue

            X_arr = X_test[self._feature_cols].fillna(0).values
            y_arr = y_test.values
            preds = model.predict(X_arr)
            n = min(len(preds), len(y_arr))
            metrics = compute_all_metrics(y_arr[:n], preds[:n])
            records.append({"horizon_h": h, "model": self.base_model_cls.__name__, **metrics})

        return pd.DataFrame(records).sort_values("horizon_h")

    def save(self, out_dir: Path = MODELS_DIR) -> None:
        path = out_dir / f"direct_multistep_{self.target}.pkl"
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        log.info(f"DirectMultiStepForecaster saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Recursive Multi-Step Forecaster
# ═══════════════════════════════════════════════════════════════════════════════
class RecursiveMultiStepForecaster:
    """
    Trains a single 1-step-ahead model, then feeds predictions
    back as lag features for subsequent steps.

    Simpler to train but accumulates error over longer horizons.
    """

    def __init__(
        self,
        base_model: Any,
        target: str = "temperature",
        lag_features: Optional[List[str]] = None,
    ) -> None:
        self.base_model = base_model
        self.target = target
        # Lag feature column names to update during recursive prediction
        self.lag_features = lag_features or [
            f"{target}_lag_1h", f"{target}_lag_3h",
            f"{target}_lag_6h", f"{target}_lag_12h",
            f"{target}_lag_24h",
        ]
        self._feature_cols: List[str] = []

    def fit(self, df: pd.DataFrame) -> "RecursiveMultiStepForecaster":
        train_df, val_df, _ = temporal_split(df)
        X, y = get_X_y(train_df, self.target, horizon=1)
        self._feature_cols = [c for c in X.columns if X[c].notna().any()]
        X_arr = X[self._feature_cols].fillna(0).values
        y_arr = y.values

        self.base_model.fit(X_arr, y_arr)
        log.info(f"RecursiveMultiStep: model fitted (target={self.target})")
        return self

    def predict(self, X_start: np.ndarray, n_steps: int) -> np.ndarray:
        """
        Starting from the last known feature vector, predict n_steps ahead
        by updating lag features recursively.

        Parameters
        ----------
        X_start : [1, n_features] array — the most recent feature row.
        n_steps : Number of steps to forecast.
        """
        X_curr = X_start.copy().astype(float)
        preds = []

        for step in range(n_steps):
            pred = float(self.base_model.predict(X_curr)[0])
            preds.append(pred)

            # Update lag features if present in feature list
            for lag_name in self.lag_features:
                if lag_name in self._feature_cols:
                    col_idx = self._feature_cols.index(lag_name)
                    # Parse lag value from column name
                    try:
                        lag_h = int(lag_name.split("_lag_")[1].replace("h", ""))
                        if step >= lag_h - 1:
                            X_curr[0, col_idx] = preds[step - lag_h + 1] if step - lag_h + 1 >= 0 else pred
                    except (IndexError, ValueError):
                        pass

        return np.array(preds)


# ═══════════════════════════════════════════════════════════════════════════════
#  Multi-Target (Multi-Output) Forecaster
# ═══════════════════════════════════════════════════════════════════════════════
class MultiTargetForecaster:
    """
    Predicts all regression targets simultaneously using MultiOutputRegressor.
    Efficient when targets are correlated (temperature, humidity, pressure, etc.).
    """

    def __init__(
        self,
        base_model: Any,
        targets: Optional[List[str]] = None,
        horizon: int = 24,
    ) -> None:
        self.targets = targets or REGRESSION_TARGETS
        self.horizon = horizon
        self.multi_model = MultiOutputRegressor(
            estimator=base_model,
            n_jobs=-1,
        )
        self._feature_cols: List[str] = []

    def fit(self, df: pd.DataFrame) -> "MultiTargetForecaster":
        train_df, _, _ = temporal_split(df)

        # Build feature matrix using the first target for feature selection
        X, _ = get_X_y(train_df, self.targets[0], horizon=self.horizon)
        self._feature_cols = [c for c in X.columns if X[c].notna().any()]

        X_arr = train_df[self._feature_cols].fillna(0).values

        # Build multi-output target matrix
        y_list = []
        for t in self.targets:
            _, y = get_X_y(train_df, t, horizon=self.horizon)
            y_list.append(y.values)

        # Align lengths
        min_len = min(len(X_arr), min(len(yi) for yi in y_list))
        Y = np.column_stack([yi[:min_len] for yi in y_list])
        X_arr = X_arr[:min_len]

        self.multi_model.fit(X_arr, Y)
        log.info(
            f"MultiTargetForecaster fitted: "
            f"{len(self.targets)} targets × h={self.horizon}h"
        )
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame with one column per target."""
        X_arr = df[self._feature_cols].fillna(0).values
        Y_pred = self.multi_model.predict(X_arr)
        return pd.DataFrame(Y_pred, columns=self.targets, index=df.index[:len(Y_pred)])

    def evaluate(self, df: pd.DataFrame) -> pd.DataFrame:
        _, _, test_df = temporal_split(df)
        pred_df = self.predict(test_df)
        records = []
        for t in self.targets:
            _, y_true = get_X_y(test_df, t, horizon=self.horizon)
            n = min(len(pred_df), len(y_true))
            metrics = compute_all_metrics(y_true.values[:n], pred_df[t].values[:n])
            records.append({"target": t, "horizon_h": self.horizon, **metrics})
        return pd.DataFrame(records)

    def save(self, out_dir: Path = MODELS_DIR) -> None:
        path = out_dir / f"multi_target_h{self.horizon}.pkl"
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        log.info(f"MultiTargetForecaster saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Horizon Performance Analyser
# ═══════════════════════════════════════════════════════════════════════════════
class HorizonPerformanceAnalyser:
    """
    Evaluates a model across multiple forecast horizons and tracks
    how prediction accuracy degrades with horizon length.
    """

    def __init__(self, model: Any, target: str = "temperature") -> None:
        self.model = model
        self.target = target
        self.results: Dict[int, Dict] = {}

    def evaluate_all_horizons(
        self,
        df: pd.DataFrame,
        horizons: Optional[List[int]] = None,
    ) -> pd.DataFrame:
        if horizons is None:
            horizons = list(FORECAST_HORIZONS.values())

        _, _, test_df = temporal_split(df)

        for h in horizons:
            X_test, y_test = get_X_y(test_df, self.target, horizon=h)
            if X_test.empty:
                continue

            feat_cols = [c for c in X_test.columns if X_test[c].notna().any()]
            X_arr = X_test[feat_cols].fillna(0).values
            y_arr = y_test.values

            try:
                preds = self.model.predict(X_arr)
                n = min(len(preds), len(y_arr))
                metrics = compute_all_metrics(y_arr[:n], preds[:n])
                self.results[h] = metrics
            except Exception as e:
                log.warning(f"Horizon h={h} evaluation failed: {e}")

        df_out = pd.DataFrame(self.results).T
        df_out.index.name = "horizon_h"
        return df_out.reset_index()

    def plot_degradation(self, metrics_df: pd.DataFrame) -> None:
        """Save a horizon-vs-RMSE degradation plot."""
        from src.visualization.plotter import WeatherPlotter
        plotter = WeatherPlotter()
        if "horizon_h" not in metrics_df.columns:
            return
        rmse_vals = metrics_df.set_index("horizon_h")["rmse"].tolist()
        horizons = metrics_df["horizon_h"].tolist()
        model_name = getattr(self.model, "name", "Model")
        plotter.plot_horizon_performance(
            {model_name: rmse_vals},
            horizons,
            target=self.target,
        )
