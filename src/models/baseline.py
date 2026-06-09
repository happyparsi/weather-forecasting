"""
Baseline forecasting models.

  1. Persistence (last observed value)
  2. Moving Average
  3. Seasonal Naive (same hour, previous day / week)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional

from src.logger import get_logger

log = get_logger("weather.models.baseline")


class BaseForecaster:
    """Abstract base with fit / predict / name interface."""

    name: str = "BaseForecaster"

    def fit(self, y_train: pd.Series) -> "BaseForecaster":
        return self

    def predict(self, n_steps: int) -> np.ndarray:
        raise NotImplementedError

    def __repr__(self) -> str:
        return self.name


class PersistenceModel(BaseForecaster):
    """
    Naive persistence: ŷ_{t+h} = y_t for all horizons.
    The simplest possible benchmark.
    """

    name = "Persistence"

    def __init__(self, horizon: int = 1) -> None:
        self.horizon = horizon
        self._last_value: Optional[float] = None

    def fit(self, y_train: pd.Series) -> "PersistenceModel":
        self._last_value = float(y_train.iloc[-1])
        log.info(f"Persistence model fitted. Last value = {self._last_value:.4f}")
        return self

    def predict(self, n_steps: int) -> np.ndarray:
        return np.full(n_steps, self._last_value)

    def predict_series(self, y_test: pd.Series, horizon: int = 1) -> pd.Series:
        """Predict using lagged observed values from the test series."""
        return y_test.shift(horizon).bfill()


class MovingAverageModel(BaseForecaster):
    """
    Moving average: ŷ_{t+h} = mean(y_{t-w+1:t}).
    """

    name = "MovingAverage"

    def __init__(self, window: int = 24, horizon: int = 1) -> None:
        self.window = window
        self.horizon = horizon
        self._history: Optional[pd.Series] = None

    def fit(self, y_train: pd.Series) -> "MovingAverageModel":
        self._history = y_train.copy()
        log.info(f"MovingAverage fitted. window={self.window}, last_mean={y_train.iloc[-self.window:].mean():.4f}")
        return self

    def predict(self, n_steps: int) -> np.ndarray:
        if self._history is None:
            raise RuntimeError("Call fit() first.")
        preds = []
        history = list(self._history.values)
        for _ in range(n_steps):
            pred = float(np.mean(history[-self.window :]))
            preds.append(pred)
            history.append(pred)
        return np.array(preds)

    def predict_series(self, y: pd.Series) -> pd.Series:
        """Apply rolling mean on a series (for evaluation)."""
        return y.rolling(self.window, min_periods=1).mean().shift(self.horizon)


class SeasonalNaiveModel(BaseForecaster):
    """
    Seasonal naive: ŷ_{t+h} = y_{t+h-s} where s is the seasonal period.
    Default s=24 (same hour yesterday), also supports s=168 (weekly).
    """

    name = "SeasonalNaive"

    def __init__(self, seasonality: int = 24, horizon: int = 1) -> None:
        self.seasonality = seasonality
        self.horizon = horizon
        self._history: Optional[pd.Series] = None

    def fit(self, y_train: pd.Series) -> "SeasonalNaiveModel":
        self._history = y_train.copy()
        log.info(f"SeasonalNaive fitted. seasonality={self.seasonality}")
        return self

    def predict(self, n_steps: int) -> np.ndarray:
        if self._history is None:
            raise RuntimeError("Call fit() first.")
        history = list(self._history.values)
        preds = []
        for _ in range(n_steps):
            lag_idx = -(self.seasonality - self.horizon)
            pred = history[lag_idx] if abs(lag_idx) <= len(history) else history[-1]
            preds.append(float(pred))
            history.append(pred)
        return np.array(preds)

    def predict_series(self, y: pd.Series) -> pd.Series:
        """Apply seasonal lag on a series (for evaluation)."""
        return y.shift(self.seasonality)
