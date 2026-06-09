"""
Traditional Machine Learning Models for Weather Forecasting.

Implements a unified sklearn-compatible interface for:
  4. Linear Regression
  5. Ridge Regression
  6. Random Forest
  7. Extra Trees
  8. XGBoost
  9. LightGBM
  10. CatBoost
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, RANDOM_SEED
from src.logger import get_logger

log = get_logger("weather.models.ml")

# ── Lazy imports for optional heavy deps ──────────────────────────────────────
def _xgb():
    import xgboost as xgb
    return xgb

def _lgb():
    import lightgbm as lgb
    return lgb

def _cat():
    import catboost as cb
    return cb


# ═══════════════════════════════════════════════════════════════════════════════
#  Base ML Model
# ═══════════════════════════════════════════════════════════════════════════════
class BaseMLModel:
    """Common fit / predict / save / load interface."""

    name: str = "BaseML"
    model: Any = None

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "BaseMLModel":
        self.model.fit(X, y, **kwargs)
        log.info(f"{self.name} fitted on {len(X):,} samples.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def save(self, name: Optional[str] = None, dir: Path = MODELS_DIR) -> Path:
        fname = name or self.name.lower().replace(" ", "_")
        path = dir / f"{fname}.pkl"
        with open(path, "wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        log.info(f"Model saved → {path}")
        return path

    @classmethod
    def load(cls, path: Path) -> "BaseMLModel":
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        log.info(f"Model loaded from {path}")
        return obj

    def feature_importances(self, feature_names: List[str]) -> pd.Series:
        if hasattr(self.model, "feature_importances_"):
            return pd.Series(
                self.model.feature_importances_, index=feature_names
            ).sort_values(ascending=False)
        elif hasattr(self.model, "coef_"):
            return pd.Series(
                np.abs(self.model.coef_), index=feature_names
            ).sort_values(ascending=False)
        return pd.Series(dtype=float)

    def __repr__(self) -> str:
        return self.name


# ═══════════════════════════════════════════════════════════════════════════════
#  Linear Regression
# ═══════════════════════════════════════════════════════════════════════════════
class LinearRegressionModel(BaseMLModel):
    """Ordinary Least Squares with feature scaling."""

    name = "LinearRegression"

    def __init__(self) -> None:
        self.model = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LinearRegression(n_jobs=-1)),
        ])


# ═══════════════════════════════════════════════════════════════════════════════
#  Ridge Regression
# ═══════════════════════════════════════════════════════════════════════════════
class RidgeRegressionModel(BaseMLModel):
    """Ridge (L2-regularised) Regression."""

    name = "RidgeRegression"

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.model = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha, random_state=RANDOM_SEED)),
        ])


# ═══════════════════════════════════════════════════════════════════════════════
#  Random Forest
# ═══════════════════════════════════════════════════════════════════════════════
class RandomForestModel(BaseMLModel):
    """Random Forest Regressor."""

    name = "RandomForest"

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: Optional[int] = None,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        max_features: str = "sqrt",
        n_jobs: int = -1,
        **kwargs,
    ) -> None:
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=RANDOM_SEED,
            n_jobs=n_jobs,
            **kwargs,
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  Extra Trees
# ═══════════════════════════════════════════════════════════════════════════════
class ExtraTreesModel(BaseMLModel):
    """Extremely Randomised Trees Regressor."""

    name = "ExtraTrees"

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: Optional[int] = None,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        max_features: str = "sqrt",
        n_jobs: int = -1,
        **kwargs,
    ) -> None:
        self.model = ExtraTreesRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=RANDOM_SEED,
            n_jobs=n_jobs,
            **kwargs,
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  XGBoost
# ═══════════════════════════════════════════════════════════════════════════════
class XGBoostModel(BaseMLModel):
    """XGBoost Gradient Boosted Trees."""

    name = "XGBoost"

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        n_jobs: int = -1,
        early_stopping_rounds: Optional[int] = 50,
        **kwargs,
    ) -> None:
        xgb = _xgb()
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=RANDOM_SEED,
            n_jobs=n_jobs,
            early_stopping_rounds=early_stopping_rounds,
            eval_metric="rmse",
            verbosity=0,
            **kwargs,
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "XGBoostModel":
        eval_set = [(X_val, y_val)] if X_val is not None else None
        self.model.fit(
            X, y,
            eval_set=eval_set,
            verbose=False,
        )
        log.info(f"XGBoost fitted. Best iteration: {self.model.best_iteration}")
        return self


# ═══════════════════════════════════════════════════════════════════════════════
#  LightGBM
# ═══════════════════════════════════════════════════════════════════════════════
class LightGBMModel(BaseMLModel):
    """LightGBM Gradient Boosted Trees."""

    name = "LightGBM"

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int = -1,
        num_leaves: int = 63,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        n_jobs: int = -1,
        **kwargs,
    ) -> None:
        lgb = _lgb()
        self.model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            num_leaves=num_leaves,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=RANDOM_SEED,
            n_jobs=n_jobs,
            verbose=-1,
            **kwargs,
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "LightGBMModel":
        callbacks = [_lgb().early_stopping(50, verbose=False), _lgb().log_evaluation(-1)]
        eval_set = [(X_val, y_val)] if X_val is not None else None
        self.model.fit(
            X, y,
            eval_set=eval_set,
            callbacks=callbacks,
        )
        log.info(f"LightGBM fitted. Best iteration: {self.model.best_iteration_}")
        return self


# ═══════════════════════════════════════════════════════════════════════════════
#  CatBoost
# ═══════════════════════════════════════════════════════════════════════════════
class CatBoostModel(BaseMLModel):
    """CatBoost Gradient Boosted Trees."""

    name = "CatBoost"

    def __init__(
        self,
        iterations: int = 500,
        depth: int = 6,
        learning_rate: float = 0.05,
        l2_leaf_reg: float = 3.0,
        subsample: float = 0.8,
        **kwargs,
    ) -> None:
        cb = _cat()
        self.model = cb.CatBoostRegressor(
            iterations=iterations,
            depth=depth,
            learning_rate=learning_rate,
            l2_leaf_reg=l2_leaf_reg,
            subsample=subsample,
            random_seed=RANDOM_SEED,
            verbose=False,
            **kwargs,
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "CatBoostModel":
        eval_set = (X_val, y_val) if X_val is not None else None
        self.model.fit(
            X, y,
            eval_set=eval_set,
            early_stopping_rounds=50,
            verbose=False,
        )
        log.info(f"CatBoost fitted. Best iteration: {self.model.best_iteration_}")
        return self
