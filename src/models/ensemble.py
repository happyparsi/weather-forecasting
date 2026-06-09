"""
Ensemble Methods for Weather Forecasting.

Level 1 Base Learners:
  • Random Forest, XGBoost, LightGBM, CatBoost

Level 2 Meta-Learner:
  • XGBoost (stacking)

Additional:
  • Weighted Average Ensemble (optimised weights via scipy)
  • Blending Ensemble (held-out set for weight estimation)
  • Voting Regressor
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import VotingRegressor
from sklearn.model_selection import cross_val_predict

from src.config import MODELS_DIR, RANDOM_SEED, RESULTS_DIR
from src.logger import get_logger

log = get_logger("weather.models.ensemble")


# ═══════════════════════════════════════════════════════════════════════════════
#  Stacking Ensemble
# ═══════════════════════════════════════════════════════════════════════════════
class StackingEnsemble:
    """
    2-level stacking:
      L1: RandomForest, XGBoost, LightGBM, CatBoost
      L2: XGBoost meta-learner trained on out-of-fold predictions
    """

    name = "StackingEnsemble"

    def __init__(
        self,
        base_learners: Optional[List[Any]] = None,
        meta_learner: Optional[Any] = None,
        n_folds: int = 5,
    ) -> None:
        self.n_folds = n_folds
        self.oof_predictions: Optional[np.ndarray] = None
        self.test_predictions: Optional[np.ndarray] = None

        # Build default learners if not supplied
        if base_learners is None:
            from src.models.ml_models import (
                CatBoostModel, LightGBMModel, RandomForestModel, XGBoostModel,
            )
            self.base_learners = [
                RandomForestModel(n_estimators=200),
                XGBoostModel(n_estimators=200),
                LightGBMModel(n_estimators=200),
                CatBoostModel(iterations=200),
            ]
        else:
            self.base_learners = base_learners

        if meta_learner is None:
            import xgboost as xgb
            self.meta_learner = xgb.XGBRegressor(
                n_estimators=300,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                random_state=RANDOM_SEED,
                verbosity=0,
            )
        else:
            self.meta_learner = meta_learner

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "StackingEnsemble":
        """
        Fit base learners via out-of-fold cross-validation,
        then train the meta-learner on OOF predictions.
        """
        from sklearn.model_selection import KFold

        log.info(f"Fitting Stacking Ensemble with {len(self.base_learners)} base learners …")
        n_samples = len(X_train)
        n_learners = len(self.base_learners)

        oof_matrix = np.zeros((n_samples, n_learners))
        kf = KFold(n_splits=self.n_folds, shuffle=False)

        for learner_idx, learner in enumerate(self.base_learners):
            log.info(f"  OOF for {learner.name} …")
            for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X_train)):
                X_tr, X_vl = X_train[tr_idx], X_train[val_idx]
                y_tr = y_train[tr_idx]

                # Fit base learner on fold
                try:
                    if hasattr(learner, "fit") and "X_val" in learner.fit.__code__.co_varnames:
                        learner.fit(X_tr, y_tr, X_val=X_vl, y_val=y_train[val_idx])
                    else:
                        learner.fit(X_tr, y_tr)
                    oof_matrix[val_idx, learner_idx] = learner.predict(X_vl)
                except Exception as e:
                    log.warning(f"    Fold {fold_idx} failed for {learner.name}: {e}")
                    oof_matrix[val_idx, learner_idx] = np.nan

            # Refit on all training data
            learner.fit(X_train, y_train)

        self.oof_predictions = oof_matrix
        self.fitted_base = self.base_learners

        # Train meta-learner on OOF predictions
        log.info("Training meta-learner on OOF predictions …")
        valid_mask = ~np.isnan(oof_matrix).any(axis=1)
        self.meta_learner.fit(oof_matrix[valid_mask], y_train[valid_mask])
        log.info("Stacking Ensemble fitted.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate stacked predictions."""
        n_learners = len(self.fitted_base)
        base_preds = np.column_stack([
            learner.predict(X) for learner in self.fitted_base
        ])
        return self.meta_learner.predict(base_preds)

    def save(self, dir: Path = MODELS_DIR) -> Path:
        path = dir / "stacking_ensemble.pkl"
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        log.info(f"StackingEnsemble saved → {path}")
        return path


# ═══════════════════════════════════════════════════════════════════════════════
#  Weighted Average Ensemble
# ═══════════════════════════════════════════════════════════════════════════════
class WeightedAverageEnsemble:
    """
    Learns optimal combination weights that minimise RMSE on validation set.
    Weights are constrained to sum to 1 and be non-negative.
    """

    name = "WeightedAverage"

    def __init__(self, models: Optional[List[Any]] = None) -> None:
        self.models = models or []
        self.weights_: Optional[np.ndarray] = None

    def add_model(self, model: Any) -> None:
        self.models.append(model)

    def _rmse(self, weights: np.ndarray, preds_matrix: np.ndarray, y_true: np.ndarray) -> float:
        combined = np.dot(preds_matrix, weights)
        return float(np.sqrt(np.mean((combined - y_true) ** 2)))

    def fit(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> "WeightedAverageEnsemble":
        """Optimise weights on a validation set."""
        n = len(self.models)
        preds_matrix = np.column_stack([m.predict(X_val) for m in self.models])

        # Uniform initialisation
        w0 = np.ones(n) / n
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
        bounds = [(0.0, 1.0)] * n

        result = minimize(
            self._rmse,
            w0,
            args=(preds_matrix, y_val),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000},
        )
        self.weights_ = result.x
        log.info(
            f"WeightedAverage optimal weights: "
            + ", ".join(
                f"{m.name}={w:.4f}" for m, w in zip(self.models, self.weights_)
            )
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("Call fit() first.")
        preds_matrix = np.column_stack([m.predict(X) for m in self.models])
        return np.dot(preds_matrix, self.weights_)

    def save(self, dir: Path = MODELS_DIR) -> Path:
        path = dir / "weighted_ensemble.pkl"
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        return path


# ═══════════════════════════════════════════════════════════════════════════════
#  Blending Ensemble
# ═══════════════════════════════════════════════════════════════════════════════
class BlendingEnsemble:
    """
    Blending: train base models on X_train, learn blender on X_blend (hold-out).
    """

    name = "BlendingEnsemble"

    def __init__(self, models: Optional[List[Any]] = None) -> None:
        self.models = models or []
        self.blender: Any = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_blend: np.ndarray,
        y_blend: np.ndarray,
    ) -> "BlendingEnsemble":
        import xgboost as xgb

        log.info("Fitting Blending Ensemble …")
        for m in self.models:
            m.fit(X_train, y_train)

        blend_preds = np.column_stack([m.predict(X_blend) for m in self.models])
        self.blender = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            random_state=RANDOM_SEED,
            verbosity=0,
        )
        self.blender.fit(blend_preds, y_blend)
        log.info("Blending Ensemble fitted.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        base_preds = np.column_stack([m.predict(X) for m in self.models])
        return self.blender.predict(base_preds)

    def save(self, dir: Path = MODELS_DIR) -> Path:
        path = dir / "blending_ensemble.pkl"
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        return path


# ═══════════════════════════════════════════════════════════════════════════════
#  Voting Regressor Ensemble
# ═══════════════════════════════════════════════════════════════════════════════
class VotingEnsemble:
    """Sklearn VotingRegressor wrapper."""

    name = "VotingRegressor"

    def __init__(self, models: Optional[List[Any]] = None) -> None:
        self.models = models or []
        self.voter: Optional[VotingRegressor] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "VotingEnsemble":
        sklearn_models = [
            (m.name, m.model if hasattr(m, "model") else m)
            for m in self.models
        ]
        self.voter = VotingRegressor(estimators=sklearn_models, n_jobs=-1)
        self.voter.fit(X, y)
        log.info("VotingRegressor fitted.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.voter.predict(X)

    def save(self, dir: Path = MODELS_DIR) -> Path:
        path = dir / "voting_ensemble.pkl"
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        return path


# ═══════════════════════════════════════════════════════════════════════════════
#  Master Ensemble Coordinator
# ═══════════════════════════════════════════════════════════════════════════════
class WeatherEnsemble:
    """
    Coordinates all ensemble methods and saves results.
    """

    def __init__(self) -> None:
        self.stacking = StackingEnsemble()
        self.weighted: Optional[WeightedAverageEnsemble] = None
        self.blending: Optional[BlendingEnsemble] = None
        self.results: Dict[str, Dict] = {}

    def fit_all(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> None:
        """Fit stacking, weighted, and blending ensembles."""
        from src.models.ml_models import (
            CatBoostModel, LightGBMModel, RandomForestModel, XGBoostModel,
        )

        base_models = [
            RandomForestModel(n_estimators=200),
            XGBoostModel(n_estimators=200),
            LightGBMModel(n_estimators=200),
            CatBoostModel(iterations=200),
        ]

        # Fit all base models first
        log.info("Fitting base models for ensemble …")
        for m in base_models:
            try:
                m.fit(X_train, y_train)
                log.info(f"  {m.name} ✓")
            except Exception as e:
                log.warning(f"  {m.name} failed: {e}")

        # Weighted Average
        self.weighted = WeightedAverageEnsemble(models=list(base_models))
        self.weighted.fit(X_val, y_val)

        # Blending (50/50 split of train)
        mid = len(X_train) // 2
        self.blending = BlendingEnsemble(models=list(base_models))
        self.blending.fit(X_train[:mid], y_train[:mid], X_train[mid:], y_train[mid:])

        # Stacking
        self.stacking.base_learners = list(base_models)
        self.stacking.fitted_base = list(base_models)
        # Train meta on val preds
        val_preds_matrix = np.column_stack([m.predict(X_val) for m in base_models])
        import xgboost as xgb
        self.stacking.meta_learner = xgb.XGBRegressor(
            n_estimators=200, max_depth=4, random_state=RANDOM_SEED, verbosity=0
        )
        self.stacking.meta_learner.fit(val_preds_matrix, y_val)

        log.info("All ensembles fitted.")

    def predict_all(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """Generate predictions from all ensemble methods."""
        return {
            "stacking": self.stacking.predict(X),
            "weighted": self.weighted.predict(X) if self.weighted else np.array([]),
            "blending": self.blending.predict(X) if self.blending else np.array([]),
        }

    def save_results(self, results: Dict, path: Optional[Path] = None) -> None:
        p = path or RESULTS_DIR / "ensemble_results.json"
        with open(p, "w") as fh:
            json.dump(results, fh, indent=2, default=str)
        log.info(f"Ensemble results saved → {p}")
