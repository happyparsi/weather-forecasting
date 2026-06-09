"""
Weather Forecasting System — Model Trainer.

Orchestrates:
  • Temporal train/val/test splits
  • Optuna Bayesian hyperparameter optimisation
  • Multi-target training loop
  • MLflow experiment tracking
  • Early stopping / checkpointing
  • Results persistence
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import mlflow
import numpy as np
import optuna
import pandas as pd
from optuna.samplers import TPESampler

from src.config import (
    CATBOOST_PARAM_SPACE,
    LGBM_PARAM_SPACE,
    MODELS_DIR,
    OPTUNA_N_TRIALS,
    OPTUNA_TIMEOUT,
    RANDOM_SEED,
    REGRESSION_TARGETS,
    RESULTS_DIR,
    XGBOOST_PARAM_SPACE,
    cfg,
)
from src.dataset import get_X_y, temporal_split
from src.evaluation.metrics import WeatherMetrics, compute_all_metrics
from src.logger import get_logger

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
log = get_logger("weather.training")


# ═══════════════════════════════════════════════════════════════════════════════
#  Optuna Objective Factories
# ═══════════════════════════════════════════════════════════════════════════════
def _xgb_objective(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Callable:
    def objective(trial: optuna.Trial) -> float:
        import xgboost as xgb
        params = {
            "n_estimators": trial.suggest_int("n_estimators", *XGBOOST_PARAM_SPACE["n_estimators"]),
            "max_depth": trial.suggest_int("max_depth", *XGBOOST_PARAM_SPACE["max_depth"]),
            "learning_rate": trial.suggest_float("learning_rate", *XGBOOST_PARAM_SPACE["learning_rate"], log=True),
            "subsample": trial.suggest_float("subsample", *XGBOOST_PARAM_SPACE["subsample"]),
            "colsample_bytree": trial.suggest_float("colsample_bytree", *XGBOOST_PARAM_SPACE["colsample_bytree"]),
            "reg_alpha": trial.suggest_float("reg_alpha", *XGBOOST_PARAM_SPACE["reg_alpha"]),
            "reg_lambda": trial.suggest_float("reg_lambda", *XGBOOST_PARAM_SPACE["reg_lambda"]),
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
            "verbosity": 0,
        }
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                  early_stopping_rounds=30, verbose=False)
        preds = model.predict(X_val)
        return float(np.sqrt(np.mean((preds - y_val) ** 2)))
    return objective


def _lgbm_objective(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Callable:
    def objective(trial: optuna.Trial) -> float:
        import lightgbm as lgb
        params = {
            "n_estimators": trial.suggest_int("n_estimators", *LGBM_PARAM_SPACE["n_estimators"]),
            "max_depth": trial.suggest_int("max_depth", *LGBM_PARAM_SPACE["max_depth"]),
            "num_leaves": trial.suggest_int("num_leaves", *LGBM_PARAM_SPACE["num_leaves"]),
            "learning_rate": trial.suggest_float("learning_rate", *LGBM_PARAM_SPACE["learning_rate"], log=True),
            "subsample": trial.suggest_float("subsample", *LGBM_PARAM_SPACE["subsample"]),
            "colsample_bytree": trial.suggest_float("colsample_bytree", *LGBM_PARAM_SPACE["colsample_bytree"]),
            "reg_alpha": trial.suggest_float("reg_alpha", *LGBM_PARAM_SPACE["reg_alpha"]),
            "reg_lambda": trial.suggest_float("reg_lambda", *LGBM_PARAM_SPACE["reg_lambda"]),
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
            "verbose": -1,
        }
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)],
        )
        preds = model.predict(X_val)
        return float(np.sqrt(np.mean((preds - y_val) ** 2)))
    return objective


def _catboost_objective(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Callable:
    def objective(trial: optuna.Trial) -> float:
        import catboost as cb
        params = {
            "iterations": trial.suggest_int("iterations", *CATBOOST_PARAM_SPACE["iterations"]),
            "depth": trial.suggest_int("depth", *CATBOOST_PARAM_SPACE["depth"]),
            "learning_rate": trial.suggest_float("learning_rate", *CATBOOST_PARAM_SPACE["learning_rate"], log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", *CATBOOST_PARAM_SPACE["l2_leaf_reg"]),
            "subsample": trial.suggest_float("subsample", *CATBOOST_PARAM_SPACE["subsample"]),
            "random_seed": RANDOM_SEED,
            "verbose": False,
        }
        model = cb.CatBoostRegressor(**params)
        model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=30,
            verbose=False,
        )
        preds = model.predict(X_val)
        return float(np.sqrt(np.mean((preds - y_val) ** 2)))
    return objective


OPTUNA_OBJECTIVES: Dict[str, Callable] = {
    "XGBoost": _xgb_objective,
    "LightGBM": _lgbm_objective,
    "CatBoost": _catboost_objective,
}


def run_optuna(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_trials: int = OPTUNA_N_TRIALS,
    timeout: int = OPTUNA_TIMEOUT,
) -> Dict:
    """Run Bayesian HPO for a given model. Returns best params dict."""
    if model_name not in OPTUNA_OBJECTIVES:
        log.info(f"No Optuna objective for {model_name} — using defaults.")
        return {}

    objective_fn = OPTUNA_OBJECTIVES[model_name](X_train, y_train, X_val, y_val)
    study = optuna.create_study(
        direction="minimize",
        sampler=TPESampler(seed=RANDOM_SEED),
        study_name=f"{model_name}_hpo",
    )
    study.optimize(objective_fn, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
    best = study.best_params
    log.info(f"{model_name} HPO done. Best RMSE={study.best_value:.4f}. Params: {best}")
    return best


# ═══════════════════════════════════════════════════════════════════════════════
#  Model Factory
# ═══════════════════════════════════════════════════════════════════════════════
def build_model(model_name: str, params: Dict = {}) -> Any:
    """Instantiate a model by name with the given hyperparameters."""
    from src.models.baseline import MovingAverageModel, PersistenceModel, SeasonalNaiveModel
    from src.models.ml_models import (
        CatBoostModel, ExtraTreesModel, LightGBMModel,
        LinearRegressionModel, RandomForestModel, RidgeRegressionModel, XGBoostModel,
    )
    from src.models.timeseries_models import ARIMAModel, ProphetModel, SARIMAModel

    registry = {
        "Persistence": PersistenceModel,
        "MovingAverage": MovingAverageModel,
        "SeasonalNaive": SeasonalNaiveModel,
        "LinearRegression": LinearRegressionModel,
        "RidgeRegression": RidgeRegressionModel,
        "RandomForest": RandomForestModel,
        "ExtraTrees": ExtraTreesModel,
        "XGBoost": XGBoostModel,
        "LightGBM": LightGBMModel,
        "CatBoost": CatBoostModel,
        "ARIMA": ARIMAModel,
        "SARIMA": SARIMAModel,
        "Prophet": ProphetModel,
    }

    if model_name not in registry:
        raise ValueError(f"Unknown model: {model_name!r}. Available: {list(registry.keys())}")

    cls = registry[model_name]
    try:
        return cls(**params)
    except TypeError:
        return cls()


# ═══════════════════════════════════════════════════════════════════════════════
#  Main Trainer Class
# ═══════════════════════════════════════════════════════════════════════════════
class ModelTrainer:
    """
    Orchestrates the full training pipeline:
      1. Temporal split
      2. Feature/target extraction
      3. Optuna HPO (for gradient boosting models)
      4. Model training
      5. MLflow logging
      6. Metric computation & storage
    """

    ML_MODELS = [
        "Persistence", "MovingAverage", "SeasonalNaive",
        "LinearRegression", "RidgeRegression",
        "RandomForest", "ExtraTrees",
        "XGBoost", "LightGBM", "CatBoost",
    ]

    TS_MODELS = ["ARIMA", "SARIMA", "Prophet"]

    def __init__(
        self,
        df: pd.DataFrame,
        targets: Optional[List[str]] = None,
        horizon: int = 24,
        run_optuna: bool = True,
        n_optuna_trials: int = OPTUNA_N_TRIALS,
        models_to_train: Optional[List[str]] = None,
    ) -> None:
        self.df = df
        self.targets = targets or REGRESSION_TARGETS
        self.horizon = horizon
        self.run_optuna_flag = run_optuna
        self.n_optuna_trials = n_optuna_trials
        self.models_to_train = models_to_train or self.ML_MODELS
        self.metrics = WeatherMetrics()
        self.best_params: Dict[str, Dict] = {}
        self.trained_models: Dict[str, Dict[str, Any]] = {}  # target → {model_name: model}

        # Set up MLflow
        mlflow.set_tracking_uri(cfg.mlflow_uri)
        mlflow.set_experiment(cfg.mlflow_experiment)

    # ── Data Preparation ──────────────────────────────────────────────────────
    def _prepare_data(
        self, target: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        train_df, val_df, test_df = temporal_split(self.df)

        X_train, y_train = get_X_y(train_df, target, horizon=self.horizon)
        X_val, y_val = get_X_y(val_df, target, horizon=self.horizon)
        X_test, y_test = get_X_y(test_df, target, horizon=self.horizon)

        # Drop columns that are all NaN
        all_cols = X_train.columns.tolist()
        valid_cols = [c for c in all_cols if X_train[c].notna().any()]
        X_train = X_train[valid_cols].fillna(0).values
        X_val = X_val[valid_cols].fillna(0).values
        X_test = X_test[valid_cols].fillna(0).values
        y_train = y_train.values
        y_val = y_val.values
        y_test = y_test.values

        self._feature_cols = valid_cols
        return X_train, y_train, X_val, y_val, X_test, y_test

    # ── Train Single Model ────────────────────────────────────────────────────
    def _train_single(
        self,
        model_name: str,
        target: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        run_id: Optional[str] = None,
    ) -> Tuple[Any, Dict[str, float]]:
        """Fit one model on one target and return (model, metrics_dict)."""
        log.info(f"  Training {model_name} → target={target}, horizon={self.horizon}h")
        t0 = time.time()

        # HPO
        best_p: Dict = {}
        if self.run_optuna_flag and model_name in OPTUNA_OBJECTIVES:
            best_p = run_optuna(
                model_name, X_train, y_train, X_val, y_val,
                n_trials=self.n_optuna_trials,
            )
            self.best_params.setdefault(target, {})[model_name] = best_p

        # Build & fit
        model = build_model(model_name, best_p)

        try:
            if model_name in ("ARIMA", "SARIMA", "Prophet"):
                # Time-series models work on the raw series
                from src.dataset import load_featured_data
                train_series = pd.Series(y_train)
                model.fit(train_series)
                preds = model.predict(len(y_test))
            elif model_name in ("Persistence", "MovingAverage", "SeasonalNaive"):
                train_series = pd.Series(y_train)
                model.fit(train_series)
                preds = model.predict(len(y_test))
            elif hasattr(model, "fit") and "X_val" in model.fit.__code__.co_varnames:
                model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
                preds = model.predict(X_test)
            else:
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
        except Exception as exc:
            log.warning(f"    {model_name} failed: {exc}")
            return None, {}

        elapsed = time.time() - t0

        # Metrics
        m = compute_all_metrics(y_test, preds, y_train=y_train)
        m["train_time_s"] = elapsed

        # MLflow logging
        with mlflow.start_run(run_name=f"{model_name}_{target}_{self.horizon}h", nested=True):
            mlflow.log_params({"model": model_name, "target": target,
                               "horizon": self.horizon, **best_p})
            mlflow.log_metrics({k: v for k, v in m.items() if isinstance(v, float)})
            # Save model artifact — always use the canonical path
            import pickle
            model_path = MODELS_DIR / f"{model_name}_{target}_{self.horizon}h.pkl"
            with open(model_path, "wb") as fh:
                pickle.dump(model, fh, protocol=pickle.HIGHEST_PROTOCOL)
            mlflow.log_artifact(str(model_path))

        self.metrics.evaluate(
            model_name=model_name,
            target=target,
            horizon=self.horizon,
            y_true=y_test,
            y_pred=preds,
            y_train=y_train,
        )

        log.info(
            f"    {model_name}: RMSE={m['rmse']:.4f} | MAE={m['mae']:.4f} | "
            f"R²={m['r2']:.4f} | {elapsed:.1f}s"
        )
        return model, m

    # ── Full Training Run ─────────────────────────────────────────────────────
    def train_all(self) -> Dict[str, Dict[str, Any]]:
        """
        Train all models across all targets.

        Returns
        -------
        Dict mapping target → {model_name → trained_model}
        """
        log.info("=" * 70)
        log.info("Starting full training pipeline …")
        log.info(f"  Targets : {self.targets}")
        log.info(f"  Models  : {self.models_to_train}")
        log.info(f"  Horizon : {self.horizon}h")
        log.info("=" * 70)

        with mlflow.start_run(run_name=f"weather_forecast_{self.horizon}h"):
            mlflow.log_param("horizon_h", self.horizon)
            mlflow.log_param("targets", str(self.targets))
            mlflow.log_param("n_models", len(self.models_to_train))

            for target in self.targets:
                log.info(f"\n── Target: {target} ──────────────────────────────")
                X_train, y_train, X_val, y_val, X_test, y_test = \
                    self._prepare_data(target)
                log.info(
                    f"  Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}"
                )

                self.trained_models[target] = {}

                for model_name in self.models_to_train:
                    model, m = self._train_single(
                        model_name, target,
                        X_train, y_train,
                        X_val, y_val,
                        X_test, y_test,
                    )
                    if model is not None:
                        self.trained_models[target][model_name] = model

        self._save_results()
        return self.trained_models

    # ── Save Results ──────────────────────────────────────────────────────────
    def _save_results(self) -> None:
        # Metrics table
        metrics_df = self.metrics.to_dataframe()
        metrics_path = RESULTS_DIR / "model_comparison.csv"
        metrics_df.to_csv(metrics_path, index=False)

        excel_path = RESULTS_DIR / "model_comparison.xlsx"
        metrics_df.to_excel(excel_path, index=False)

        md_path = RESULTS_DIR / "model_comparison.md"
        md_path.write_text(metrics_df.to_markdown(index=False))

        log.info(f"Model comparison saved → {metrics_path}")

        # Best parameters
        params_path = RESULTS_DIR / "best_parameters.json"
        with open(params_path, "w") as fh:
            json.dump(self.best_params, fh, indent=2)
        log.info(f"Best parameters saved → {params_path}")

        # Summary
        summary = self.metrics.summary_table()
        log.info("\n" + summary.to_string())
