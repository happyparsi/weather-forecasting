"""
Classical Time-Series Models.

  11. ARIMA
  12. SARIMA
  13. Prophet (Meta)
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import MODELS_DIR
from src.logger import get_logger

warnings.filterwarnings("ignore")
log = get_logger("weather.models.timeseries")


# ═══════════════════════════════════════════════════════════════════════════════
#  ARIMA
# ═══════════════════════════════════════════════════════════════════════════════
class ARIMAModel:
    """
    Auto-ARIMA via pmdarima. Automatically selects (p, d, q) order.
    """

    name = "ARIMA"

    def __init__(
        self,
        max_p: int = 5,
        max_q: int = 5,
        max_d: int = 2,
        seasonal: bool = False,
        information_criterion: str = "aic",
        n_jobs: int = -1,
    ) -> None:
        self.max_p = max_p
        self.max_q = max_q
        self.max_d = max_d
        self.seasonal = seasonal
        self.information_criterion = information_criterion
        self.n_jobs = n_jobs
        self.model: Any = None

    def fit(self, y_train: pd.Series) -> "ARIMAModel":
        try:
            import pmdarima as pm
        except ImportError:
            log.error("pmdarima not installed: pip install pmdarima")
            return self

        log.info("Fitting Auto-ARIMA …")
        self.model = pm.auto_arima(
            y_train,
            max_p=self.max_p,
            max_q=self.max_q,
            max_d=self.max_d,
            seasonal=self.seasonal,
            information_criterion=self.information_criterion,
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
            n_jobs=self.n_jobs,
        )
        log.info(f"ARIMA order selected: {self.model.order}")
        return self

    def predict(self, n_steps: int) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() first.")
        return self.model.predict(n_periods=n_steps)

    def predict_in_sample(self) -> np.ndarray:
        return self.model.predict_in_sample()

    def save(self, dir: Path = MODELS_DIR) -> Path:
        path = dir / "arima.pkl"
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        return path


# ═══════════════════════════════════════════════════════════════════════════════
#  SARIMA
# ═══════════════════════════════════════════════════════════════════════════════
class SARIMAModel:
    """
    Seasonal ARIMA with configurable seasonal period (default m=24 for hourly).
    """

    name = "SARIMA"

    def __init__(
        self,
        order: Tuple[int, int, int] = (1, 1, 1),
        seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 24),
    ) -> None:
        self.order = order
        self.seasonal_order = seasonal_order
        self.model: Any = None
        self.fitted: Any = None

    def fit(self, y_train: pd.Series) -> "SARIMAModel":
        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX
        except ImportError:
            log.error("statsmodels not installed.")
            return self

        log.info(
            f"Fitting SARIMA{self.order}×{self.seasonal_order} "
            f"on {len(y_train):,} observations …"
        )
        self.model = SARIMAX(
            y_train,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self.fitted = self.model.fit(disp=False, maxiter=200)
        log.info(f"SARIMA fitted. AIC={self.fitted.aic:.2f}")
        return self

    def predict(self, n_steps: int) -> np.ndarray:
        if self.fitted is None:
            raise RuntimeError("Call fit() first.")
        forecast = self.fitted.get_forecast(steps=n_steps)
        return forecast.predicted_mean.values

    def confidence_intervals(self, n_steps: int, alpha: float = 0.1) -> pd.DataFrame:
        forecast = self.fitted.get_forecast(steps=n_steps)
        return forecast.conf_int(alpha=alpha)

    def save(self, dir: Path = MODELS_DIR) -> Path:
        path = dir / "sarima.pkl"
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        return path


# ═══════════════════════════════════════════════════════════════════════════════
#  Prophet
# ═══════════════════════════════════════════════════════════════════════════════
class ProphetModel:
    """
    Meta's Prophet for trend + seasonality decomposition.
    """

    name = "Prophet"

    def __init__(
        self,
        seasonality_mode: str = "multiplicative",
        changepoint_prior_scale: float = 0.05,
        seasonality_prior_scale: float = 10.0,
        yearly_seasonality: bool = True,
        weekly_seasonality: bool = True,
        daily_seasonality: bool = True,
        n_changepoints: int = 25,
        uncertainty_samples: int = 1000,
    ) -> None:
        self.seasonality_mode = seasonality_mode
        self.changepoint_prior_scale = changepoint_prior_scale
        self.seasonality_prior_scale = seasonality_prior_scale
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.n_changepoints = n_changepoints
        self.uncertainty_samples = uncertainty_samples
        self.model: Any = None

    def fit(self, y_train: pd.Series) -> "ProphetModel":
        try:
            from prophet import Prophet
        except ImportError:
            log.error("prophet not installed: pip install prophet")
            return self

        log.info("Fitting Prophet …")
        self.model = Prophet(
            seasonality_mode=self.seasonality_mode,
            changepoint_prior_scale=self.changepoint_prior_scale,
            seasonality_prior_scale=self.seasonality_prior_scale,
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
            n_changepoints=self.n_changepoints,
            uncertainty_samples=self.uncertainty_samples,
        )

        # Prophet needs a specific DataFrame format
        df = pd.DataFrame({
            "ds": y_train.index,
            "y": y_train.values,
        })
        self.model.fit(df)
        log.info("Prophet fitted.")
        return self

    def predict(self, n_steps: int, freq: str = "h") -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() first.")
        future = self.model.make_future_dataframe(periods=n_steps, freq=freq)
        forecast = self.model.predict(future)
        return forecast["yhat"].values[-n_steps:]

    def predict_with_uncertainty(self, n_steps: int, freq: str = "h") -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Call fit() first.")
        future = self.model.make_future_dataframe(periods=n_steps, freq=freq)
        forecast = self.model.predict(future)
        return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(n_steps)

    def save(self, dir: Path = MODELS_DIR) -> Path:
        path = dir / "prophet.pkl"
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        return path
