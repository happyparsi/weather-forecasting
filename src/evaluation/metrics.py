"""
Comprehensive Evaluation Metrics for Weather Forecasting.

Regression Metrics:
  MAE, MSE, RMSE, RMSLE, MAPE, SMAPE, MedAE, ExplainedVar, R²,
  MASE, WAPE, Forecast Bias, Horizon-wise RMSE/MAE,
  PICP, MPIW (prediction interval metrics)

Classification Metrics (for rain_flag):
  Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    explained_variance_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════════════════════
#  Regression Metrics
# ═══════════════════════════════════════════════════════════════════════════════
def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_squared_error(y_true, y_pred))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Log Error. Clips negatives to 0."""
    y_true_c = np.clip(y_true, 0, None)
    y_pred_c = np.clip(y_pred, 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred_c) - np.log1p(y_true_c)) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-9) -> float:
    """Mean Absolute Percentage Error (%)."""
    mask = np.abs(y_true) > eps
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric MAPE (%)."""
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    mask = denom > 0
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100)


def medae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(median_absolute_error(y_true, y_pred))


def explained_var(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(explained_variance_score(y_true, y_pred))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(r2_score(y_true, y_pred))


def mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    m: int = 24,
) -> float:
    """
    Mean Absolute Scaled Error.
    Scaled against seasonal naive baseline (period m).
    """
    naive_errors = np.abs(np.diff(y_train, n=m))
    if naive_errors.mean() == 0:
        return float("inf")
    return float(mae(y_true, y_pred) / naive_errors.mean())


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error (%)."""
    return float(np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + 1e-9) * 100)


def forecast_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean signed error. Positive = over-forecast, negative = under-forecast."""
    return float(np.mean(y_pred - y_true))


# ═══════════════════════════════════════════════════════════════════════════════
#  Horizon-wise Metrics
# ═══════════════════════════════════════════════════════════════════════════════
def horizon_wise_rmse(
    y_true_matrix: np.ndarray,
    y_pred_matrix: np.ndarray,
) -> np.ndarray:
    """
    Compute RMSE per forecast horizon step.

    Parameters
    ----------
    y_true_matrix : [n_samples, n_horizons]
    y_pred_matrix : [n_samples, n_horizons]
    """
    return np.sqrt(np.mean((y_true_matrix - y_pred_matrix) ** 2, axis=0))


def horizon_wise_mae(
    y_true_matrix: np.ndarray,
    y_pred_matrix: np.ndarray,
) -> np.ndarray:
    return np.mean(np.abs(y_true_matrix - y_pred_matrix), axis=0)


# ═══════════════════════════════════════════════════════════════════════════════
#  Uncertainty / Interval Metrics
# ═══════════════════════════════════════════════════════════════════════════════
def picp(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Prediction Interval Coverage Probability."""
    covered = ((y_true >= lower) & (y_true <= upper)).mean()
    return float(covered)


def mpiw(lower: np.ndarray, upper: np.ndarray) -> float:
    """Mean Prediction Interval Width."""
    return float(np.mean(upper - lower))


# ═══════════════════════════════════════════════════════════════════════════════
#  Classification Metrics (Rain Flag)
# ═══════════════════════════════════════════════════════════════════════════════
def classification_metrics(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    y_pred_binary = (y_pred_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred_binary)

    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred_binary)),
        "precision": float(precision_score(y_true, y_pred_binary, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred_binary, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred_binary, zero_division=0)),
        "confusion_matrix_tn": float(cm[0, 0]),
        "confusion_matrix_fp": float(cm[0, 1]),
        "confusion_matrix_fn": float(cm[1, 0]),
        "confusion_matrix_tp": float(cm[1, 1]),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_pred_proba))
    except Exception:
        metrics["roc_auc"] = float("nan")
    try:
        metrics["pr_auc"] = float(average_precision_score(y_true, y_pred_proba))
    except Exception:
        metrics["pr_auc"] = float("nan")

    return metrics


# ═══════════════════════════════════════════════════════════════════════════════
#  Master Evaluation Function
# ═══════════════════════════════════════════════════════════════════════════════
def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: Optional[np.ndarray] = None,
    lower: Optional[np.ndarray] = None,
    upper: Optional[np.ndarray] = None,
    m: int = 24,
) -> Dict[str, float]:
    """
    Compute the full set of regression metrics.

    Parameters
    ----------
    y_true  : Ground truth values.
    y_pred  : Predicted values.
    y_train : Training series (needed for MASE).
    lower   : Lower prediction interval (optional).
    upper   : Upper prediction interval (optional).
    m       : Seasonal period for MASE (default 24 hours).
    """
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[mask], y_pred[mask]

    metrics: Dict[str, float] = {
        "mae": mae(y_true, y_pred),
        "mse": mse(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "rmsle": rmsle(y_true, y_pred),
        "mape": mape(y_true, y_pred),
        "smape": smape(y_true, y_pred),
        "medae": medae(y_true, y_pred),
        "explained_variance": explained_var(y_true, y_pred),
        "r2": r2(y_true, y_pred),
        "wape": wape(y_true, y_pred),
        "forecast_bias": forecast_bias(y_true, y_pred),
    }

    if y_train is not None and len(y_train) > m:
        metrics["mase"] = mase(y_true, y_pred, y_train, m)

    if lower is not None and upper is not None:
        metrics["picp"] = picp(y_true, lower, upper)
        metrics["mpiw"] = mpiw(lower, upper)

    return metrics


# ═══════════════════════════════════════════════════════════════════════════════
#  WeatherMetrics Class (OOP Wrapper)
# ═══════════════════════════════════════════════════════════════════════════════
class WeatherMetrics:
    """Collects and stores metrics across models and horizons."""

    def __init__(self) -> None:
        self.records: List[Dict] = []

    def evaluate(
        self,
        model_name: str,
        target: str,
        horizon: int,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_train: Optional[np.ndarray] = None,
        lower: Optional[np.ndarray] = None,
        upper: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        metrics = compute_all_metrics(y_true, y_pred, y_train, lower, upper)
        record = {
            "model": model_name,
            "target": target,
            "horizon_h": horizon,
            **metrics,
        }
        self.records.append(record)
        return metrics

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    def best_model_per_target(self, metric: str = "rmse") -> pd.DataFrame:
        df = self.to_dataframe()
        return df.loc[df.groupby("target")[metric].idxmin()]

    def summary_table(self) -> pd.DataFrame:
        df = self.to_dataframe()
        pivot = df.pivot_table(
            values=["rmse", "mae", "mape", "r2"],
            index=["model"],
            columns=["target"],
            aggfunc="mean",
        ).round(4)
        return pivot

    def save(self, path) -> None:
        import json
        records_serialisable = []
        for r in self.records:
            row = {}
            for k, v in r.items():
                try:
                    row[k] = float(v) if not isinstance(v, str) else v
                except Exception:
                    row[k] = str(v)
            records_serialisable.append(row)
        with open(path, "w") as fh:
            json.dump(records_serialisable, fh, indent=2)
