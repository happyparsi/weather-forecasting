"""
Dedicated Hyperparameter Search Module.

Implements:
  • Single-objective Bayesian Optimisation (minimise RMSE)
  • Multi-objective Optimisation (minimise RMSE + training time)
  • Cross-Validation based search
  • Study persistence and resumption
  • Optuna Dashboard integration
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import optuna
from optuna.samplers import NSGAIISampler, TPESampler
from optuna.pruners import MedianPruner
from sklearn.model_selection import TimeSeriesSplit

from src.config import (
    CATBOOST_PARAM_SPACE,
    LGBM_PARAM_SPACE,
    RANDOM_FOREST_PARAM_SPACE,
    RANDOM_SEED,
    RESULTS_DIR,
    XGBOOST_PARAM_SPACE,
)
from src.logger import get_logger

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
log = get_logger("weather.hpo")


# ═══════════════════════════════════════════════════════════════════════════════
#  Single-Objective Objectives
# ═══════════════════════════════════════════════════════════════════════════════

def random_forest_objective(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Callable:
    """Optuna objective for Random Forest."""
    def objective(trial: optuna.Trial) -> float:
        from sklearn.ensemble import RandomForestRegressor

        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", *RANDOM_FOREST_PARAM_SPACE["n_estimators"]
            ),
            "max_depth": trial.suggest_int(
                "max_depth", *RANDOM_FOREST_PARAM_SPACE["max_depth"]
            ),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", *RANDOM_FOREST_PARAM_SPACE["min_samples_split"]
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", *RANDOM_FOREST_PARAM_SPACE["min_samples_leaf"]
            ),
            "max_features": trial.suggest_categorical(
                "max_features", RANDOM_FOREST_PARAM_SPACE["max_features"]
            ),
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
        }

        model = RandomForestRegressor(**params)
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        return float(np.sqrt(np.mean((preds - y_val) ** 2)))

    return objective


def xgboost_cv_objective(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
) -> Callable:
    """TimeSeriesSplit cross-validation objective for XGBoost."""
    def objective(trial: optuna.Trial) -> float:
        import xgboost as xgb

        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", *XGBOOST_PARAM_SPACE["n_estimators"]
            ),
            "max_depth": trial.suggest_int(
                "max_depth", *XGBOOST_PARAM_SPACE["max_depth"]
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", *XGBOOST_PARAM_SPACE["learning_rate"], log=True
            ),
            "subsample": trial.suggest_float(
                "subsample", *XGBOOST_PARAM_SPACE["subsample"]
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", *XGBOOST_PARAM_SPACE["colsample_bytree"]
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", *XGBOOST_PARAM_SPACE["reg_alpha"]
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", *XGBOOST_PARAM_SPACE["reg_lambda"]
            ),
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
            "verbosity": 0,
        }

        tscv = TimeSeriesSplit(n_splits=n_splits, gap=24)
        cv_scores = []

        for fold, (tr_idx, val_idx) in enumerate(tscv.split(X)):
            X_tr, X_vl = X[tr_idx], X[val_idx]
            y_tr, y_vl = y[tr_idx], y[val_idx]

            model = xgb.XGBRegressor(**params)
            model.fit(X_tr, y_tr,
                      eval_set=[(X_vl, y_vl)],
                      early_stopping_rounds=30,
                      verbose=False)

            preds = model.predict(X_vl)
            rmse = float(np.sqrt(np.mean((preds - y_vl) ** 2)))
            cv_scores.append(rmse)

            # Pruning: check intermediate value after each fold
            trial.report(rmse, fold)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        return float(np.mean(cv_scores))

    return objective


def lightgbm_cv_objective(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
) -> Callable:
    """TimeSeriesSplit cross-validation objective for LightGBM."""
    def objective(trial: optuna.Trial) -> float:
        import lightgbm as lgb

        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", *LGBM_PARAM_SPACE["n_estimators"]
            ),
            "max_depth": trial.suggest_int(
                "max_depth", *LGBM_PARAM_SPACE["max_depth"]
            ),
            "num_leaves": trial.suggest_int(
                "num_leaves", *LGBM_PARAM_SPACE["num_leaves"]
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", *LGBM_PARAM_SPACE["learning_rate"], log=True
            ),
            "subsample": trial.suggest_float(
                "subsample", *LGBM_PARAM_SPACE["subsample"]
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", *LGBM_PARAM_SPACE["colsample_bytree"]
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", *LGBM_PARAM_SPACE["reg_alpha"]
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", *LGBM_PARAM_SPACE["reg_lambda"]
            ),
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
            "verbose": -1,
        }

        tscv = TimeSeriesSplit(n_splits=n_splits, gap=24)
        cv_scores = []

        for fold, (tr_idx, val_idx) in enumerate(tscv.split(X)):
            X_tr, X_vl = X[tr_idx], X[val_idx]
            y_tr, y_vl = y[tr_idx], y[val_idx]

            model = lgb.LGBMRegressor(**params)
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_vl, y_vl)],
                callbacks=[
                    lgb.early_stopping(30, verbose=False),
                    lgb.log_evaluation(-1),
                ],
            )

            preds = model.predict(X_vl)
            rmse = float(np.sqrt(np.mean((preds - y_vl) ** 2)))
            cv_scores.append(rmse)

            trial.report(rmse, fold)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        return float(np.mean(cv_scores))

    return objective


# ═══════════════════════════════════════════════════════════════════════════════
#  Multi-Objective: RMSE + Training Time
# ═══════════════════════════════════════════════════════════════════════════════

def xgboost_multiobjective(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Callable:
    """
    Multi-objective: minimise (RMSE, training_time_seconds).
    Useful for deployment scenarios where latency matters.
    """
    def objective(trial: optuna.Trial) -> Tuple[float, float]:
        import xgboost as xgb

        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 500),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
            "verbosity": 0,
        }

        t0 = time.time()
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                  early_stopping_rounds=20, verbose=False)
        elapsed = time.time() - t0

        preds = model.predict(X_val)
        rmse = float(np.sqrt(np.mean((preds - y_val) ** 2)))

        return rmse, elapsed  # minimise both

    return objective


# ═══════════════════════════════════════════════════════════════════════════════
#  HPO Orchestrator
# ═══════════════════════════════════════════════════════════════════════════════

class HyperparameterOptimiser:
    """
    Runs Optuna studies for multiple models and persists results.
    Supports resuming studies from a SQLite backend.
    """

    def __init__(
        self,
        storage: Optional[str] = None,
        n_trials: int = 50,
        timeout: int = 3600,
        n_cv_splits: int = 5,
    ) -> None:
        # Use SQLite for persistence so studies can be resumed
        if storage is None:
            db_path = RESULTS_DIR / "optuna_studies.db"
            storage = f"sqlite:///{db_path}"
        self.storage = storage
        self.n_trials = n_trials
        self.timeout = timeout
        self.n_cv_splits = n_cv_splits
        self.results: Dict[str, Dict] = {}

    def _make_study(
        self,
        study_name: str,
        direction: str = "minimize",
        multi: bool = False,
    ) -> optuna.Study:
        if multi:
            return optuna.create_study(
                study_name=study_name,
                storage=self.storage,
                directions=["minimize", "minimize"],
                sampler=NSGAIISampler(seed=RANDOM_SEED),
                load_if_exists=True,
            )
        return optuna.create_study(
            study_name=study_name,
            storage=self.storage,
            direction=direction,
            sampler=TPESampler(seed=RANDOM_SEED),
            pruner=MedianPruner(n_warmup_steps=5),
            load_if_exists=True,
        )

    def optimise_xgboost_cv(
        self,
        X: np.ndarray,
        y: np.ndarray,
        study_name: str = "xgboost_cv",
    ) -> Dict:
        log.info(f"XGBoost CV HPO: {self.n_trials} trials …")
        study = self._make_study(study_name)
        objective = xgboost_cv_objective(X, y, self.n_cv_splits)
        study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout,
                       show_progress_bar=False)
        best = study.best_params
        log.info(f"XGBoost CV best RMSE={study.best_value:.4f} params={best}")
        self.results["XGBoost"] = {"params": best, "rmse": study.best_value}
        return best

    def optimise_lightgbm_cv(
        self,
        X: np.ndarray,
        y: np.ndarray,
        study_name: str = "lightgbm_cv",
    ) -> Dict:
        log.info(f"LightGBM CV HPO: {self.n_trials} trials …")
        study = self._make_study(study_name)
        objective = lightgbm_cv_objective(X, y, self.n_cv_splits)
        study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout,
                       show_progress_bar=False)
        best = study.best_params
        log.info(f"LightGBM CV best RMSE={study.best_value:.4f} params={best}")
        self.results["LightGBM"] = {"params": best, "rmse": study.best_value}
        return best

    def optimise_random_forest(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        study_name: str = "random_forest",
    ) -> Dict:
        log.info(f"Random Forest HPO: {self.n_trials} trials …")
        study = self._make_study(study_name)
        objective = random_forest_objective(X_train, y_train, X_val, y_val)
        study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout,
                       show_progress_bar=False)
        best = study.best_params
        log.info(f"RF best RMSE={study.best_value:.4f} params={best}")
        self.results["RandomForest"] = {"params": best, "rmse": study.best_value}
        return best

    def optimise_xgboost_multiobjective(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        study_name: str = "xgboost_multi",
    ) -> List[optuna.trial.FrozenTrial]:
        log.info(f"XGBoost Multi-Objective HPO: {self.n_trials} trials …")
        study = self._make_study(study_name, multi=True)
        objective = xgboost_multiobjective(X_train, y_train, X_val, y_val)
        study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout,
                       show_progress_bar=False)
        pareto = study.best_trials
        log.info(f"Pareto front size: {len(pareto)} solutions")
        return pareto

    def save_results(self) -> Path:
        import json
        p = RESULTS_DIR / "best_parameters.json"
        with open(p, "w") as fh:
            json.dump(self.results, fh, indent=2, default=str)
        log.info(f"HPO results saved → {p}")
        return p

    def print_summary(self) -> None:
        print("\n" + "═" * 60)
        print("  HYPERPARAMETER OPTIMISATION RESULTS")
        print("═" * 60)
        for model, info in self.results.items():
            print(f"\n  {model}")
            print(f"    Best RMSE : {info['rmse']:.4f}")
            print(f"    Params    : {info['params']}")
        print("═" * 60 + "\n")
