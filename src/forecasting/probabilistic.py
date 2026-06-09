"""
Bonus Research Features:

  1. Probabilistic Forecasting via Quantile Regression
  2. Weather Anomaly Detection (Isolation Forest + Z-score)
  3. Extreme Weather Event Detection
  4. Forecast Uncertainty Estimation (Conformal Prediction)
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.config import ANOMALY_ZSCORE_THRESHOLD, EXTREME_PERCENTILE, QUANTILES, RANDOM_SEED
from src.logger import get_logger

warnings.filterwarnings("ignore")
log = get_logger("weather.probabilistic")


# ═══════════════════════════════════════════════════════════════════════════════
#  Quantile Regression Forecaster
# ═══════════════════════════════════════════════════════════════════════════════
class QuantileForecaster:
    """
    Fits one LightGBM model per quantile level to produce
    prediction intervals for any regression target.

    Quantiles: [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    """

    def __init__(self, quantiles: List[float] = QUANTILES) -> None:
        self.quantiles = quantiles
        self.models: Dict[float, object] = {}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "QuantileForecaster":
        import lightgbm as lgb
        log.info(f"Fitting QuantileForecaster for {len(self.quantiles)} quantiles …")

        for q in self.quantiles:
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=63,
                random_state=RANDOM_SEED,
                verbose=-1,
            )
            callbacks = [lgb.log_evaluation(-1)]
            if X_val is not None:
                callbacks.append(lgb.early_stopping(30, verbose=False))
                eval_set = [(X_val, y_val)]
            else:
                eval_set = None

            model.fit(
                X_train, y_train,
                eval_set=eval_set,
                callbacks=callbacks,
            )
            self.models[q] = model
            log.info(f"  q={q:.2f} ✓")

        return self

    def predict_quantiles(self, X: np.ndarray) -> Dict[float, np.ndarray]:
        """Return dict of {quantile: predictions array}."""
        return {q: model.predict(X) for q, model in self.models.items()}

    def predict_interval(
        self, X: np.ndarray, alpha: float = 0.10
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns (lower, median, upper) for a (1-alpha) prediction interval.
        """
        lower_q = alpha / 2
        upper_q = 1 - alpha / 2

        # Find closest quantiles
        lower_key = min(self.models.keys(), key=lambda q: abs(q - lower_q))
        median_key = min(self.models.keys(), key=lambda q: abs(q - 0.50))
        upper_key = min(self.models.keys(), key=lambda q: abs(q - upper_q))

        lower = self.models[lower_key].predict(X)
        median = self.models[median_key].predict(X)
        upper = self.models[upper_key].predict(X)

        return lower, median, upper

    def coverage(
        self,
        y_true: np.ndarray,
        X: np.ndarray,
        alpha: float = 0.10,
    ) -> Dict[str, float]:
        lower, median, upper = self.predict_interval(X, alpha)
        coverage = float(np.mean((y_true >= lower) & (y_true <= upper)))
        mean_width = float(np.mean(upper - lower))
        return {
            "picp": coverage,
            "mpiw": mean_width,
            "target_coverage": 1 - alpha,
            "calibration_error": abs(coverage - (1 - alpha)),
        }


# ═══════════════════════════════════════════════════════════════════════════════
#  Weather Anomaly Detection
# ═══════════════════════════════════════════════════════════════════════════════
class AnomalyDetector:
    """
    Detects weather anomalies using:
      • Isolation Forest (multivariate)
      • Rolling Z-score (univariate per variable)
      • Extreme event thresholds (percentile-based)
    """

    def __init__(
        self,
        contamination: float = 0.05,
        zscore_threshold: float = ANOMALY_ZSCORE_THRESHOLD,
        extreme_percentile: float = EXTREME_PERCENTILE,
    ) -> None:
        self.contamination = contamination
        self.zscore_threshold = zscore_threshold
        self.extreme_percentile = extreme_percentile
        self.isolation_forest: Optional[IsolationForest] = None
        self.scaler = StandardScaler()
        self._fit_cols: List[str] = []

    def fit(self, df: pd.DataFrame, cols: Optional[List[str]] = None) -> "AnomalyDetector":
        use_cols = cols or [
            c for c in ["temperature", "humidity", "pressure", "wind_speed", "precipitation"]
            if c in df.columns
        ]
        self._fit_cols = use_cols
        X = df[use_cols].dropna().values
        X_scaled = self.scaler.fit_transform(X)

        self.isolation_forest = IsolationForest(
            contamination=self.contamination,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
        self.isolation_forest.fit(X_scaled)
        log.info(f"AnomalyDetector fitted on {len(X):,} samples, {len(use_cols)} features.")
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Return a DataFrame with anomaly scores and flags.

        Columns added:
          • anomaly_iso    : Isolation Forest flag (1 = anomaly)
          • anomaly_score  : Isolation Forest anomaly score (lower = more anomalous)
          • zscore_{col}   : Per-variable Z-score
          • anomaly_z      : Z-score based flag
          • extreme_{col}  : Extreme event indicator
        """
        result = df.copy()

        # Isolation Forest
        if self.isolation_forest is not None and self._fit_cols:
            avail = [c for c in self._fit_cols if c in df.columns]
            if avail:
                X = df[avail].fillna(df[avail].median()).values
                X_scaled = self.scaler.transform(X)
                scores = self.isolation_forest.score_samples(X_scaled)
                preds = self.isolation_forest.predict(X_scaled)
                result["anomaly_iso"] = (preds == -1).astype(int)
                result["anomaly_score"] = scores

        # Z-score anomalies
        z_flags = pd.Series(False, index=df.index)
        for col in self._fit_cols:
            if col not in df.columns:
                continue
            roll_mean = df[col].rolling(24 * 30, min_periods=48).mean()
            roll_std = df[col].rolling(24 * 30, min_periods=48).std()
            z = (df[col] - roll_mean) / (roll_std + 1e-9)
            result[f"zscore_{col}"] = z
            z_flags |= (np.abs(z) > self.zscore_threshold)

        result["anomaly_z"] = z_flags.astype(int)

        # Extreme events (top/bottom percentile)
        for col in self._fit_cols:
            if col not in df.columns:
                continue
            hi_thresh = np.nanpercentile(df[col], self.extreme_percentile)
            lo_thresh = np.nanpercentile(df[col], 100 - self.extreme_percentile)
            result[f"extreme_{col}"] = (
                (df[col] > hi_thresh) | (df[col] < lo_thresh)
            ).astype(int)

        return result

    def summary(self, df_flagged: pd.DataFrame) -> Dict:
        summary: Dict = {}
        for col in ["anomaly_iso", "anomaly_z"]:
            if col in df_flagged.columns:
                count = int(df_flagged[col].sum())
                pct = round(count / len(df_flagged) * 100, 2)
                summary[col] = {"count": count, "pct": pct}
        return summary


# ═══════════════════════════════════════════════════════════════════════════════
#  Conformal Prediction — Uncertainty Estimation
# ═══════════════════════════════════════════════════════════════════════════════
class ConformalPredictor:
    """
    Split Conformal Prediction for distribution-free prediction intervals.
    Uses calibration set residuals to construct guaranteed coverage intervals.
    """

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self._quantile_residual: Optional[float] = None

    def calibrate(
        self,
        y_cal: np.ndarray,
        y_cal_pred: np.ndarray,
    ) -> "ConformalPredictor":
        """
        Fit the conformal predictor on calibration residuals.
        """
        residuals = np.abs(y_cal - y_cal_pred)
        n = len(residuals)
        level = np.ceil((1 - self.alpha) * (n + 1)) / n
        level = min(level, 1.0)
        self._quantile_residual = float(np.quantile(residuals, level))
        log.info(
            f"Conformal calibration: α={self.alpha}, "
            f"q̂={self._quantile_residual:.4f}"
        )
        return self

    def predict(
        self, y_pred: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (lower, upper) symmetric conformal interval."""
        if self._quantile_residual is None:
            raise RuntimeError("Call calibrate() first.")
        lower = y_pred - self._quantile_residual
        upper = y_pred + self._quantile_residual
        return lower, upper

    def coverage(self, y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
        return float(np.mean((y_true >= lower) & (y_true <= upper)))


# ═══════════════════════════════════════════════════════════════════════════════
#  Probabilistic Ensemble
# ═══════════════════════════════════════════════════════════════════════════════
class ProbabilisticEnsemble:
    """
    Combines multiple point-forecast models with conformal prediction
    to produce calibrated ensemble prediction intervals.
    """

    def __init__(self, models: List, alpha: float = 0.10) -> None:
        self.models = models
        self.alpha = alpha
        self.conformal = ConformalPredictor(alpha=alpha)

    def fit_conformal(
        self,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
    ) -> "ProbabilisticEnsemble":
        """Calibrate using ensemble mean on calibration set."""
        ensemble_preds = np.mean(
            [m.predict(X_cal) for m in self.models if hasattr(m, "predict")],
            axis=0,
        )
        self.conformal.calibrate(y_cal, ensemble_preds)
        return self

    def predict(
        self, X: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (lower, mean, upper)."""
        all_preds = np.array([
            m.predict(X) for m in self.models if hasattr(m, "predict")
        ])
        mean_pred = np.mean(all_preds, axis=0)
        lower, upper = self.conformal.predict(mean_pred)
        return lower, mean_pred, upper
