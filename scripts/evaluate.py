#!/usr/bin/env python3
"""
Weather Forecasting System — Evaluation Script.

Loads all trained models, evaluates on held-out test set,
generates comprehensive comparison tables and visualizations.

Usage
-----
    python scripts/evaluate.py
    python scripts/evaluate.py --target temperature --horizon 24
    python scripts/evaluate.py --shap --model XGBoost
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.config import MODELS_DIR, REGRESSION_TARGETS, RESULTS_DIR, cfg
from src.dataset import get_X_y, load_featured_data, temporal_split
from src.evaluation.metrics import WeatherMetrics, compute_all_metrics, classification_metrics
from src.logger import get_logger
from src.visualization.plotter import WeatherPlotter

log = get_logger("weather.evaluate")


# ═══════════════════════════════════════════════════════════════════════════════
#  Load Models
# ═══════════════════════════════════════════════════════════════════════════════
def load_model(path: Path) -> Any:
    with open(path, "rb") as fh:
        return pickle.load(fh)


def discover_models(target: str, horizon: int) -> Dict[str, Path]:
    """Find all saved model files for a given target + horizon."""
    pattern = f"*_{target}_{horizon}h.pkl"
    found = {p.stem.split(f"_{target}_{horizon}h")[0]: p
             for p in MODELS_DIR.glob(pattern)}
    if not found:
        # Try without horizon suffix
        found = {p.stem: p for p in MODELS_DIR.glob("*.pkl")}
    log.info(f"Found {len(found)} models for target={target}, h={horizon}h")
    return found


# ═══════════════════════════════════════════════════════════════════════════════
#  SHAP Explainability
# ═══════════════════════════════════════════════════════════════════════════════
def compute_shap(model: Any, X: np.ndarray, feature_names: List[str], model_name: str, target: str) -> Optional[np.ndarray]:
    """Compute SHAP values for tree-based models."""
    try:
        import shap
        from src.config import EXPLAINABILITY_DIR

        log.info(f"Computing SHAP values for {model_name} …")
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X[:500])

        # Summary plot
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_values, X[:500],
                          feature_names=feature_names, show=False, max_display=25)
        plt.title(f"SHAP Summary — {model_name} ({target})", fontsize=12, fontweight="bold")
        plt.tight_layout()

        out = EXPLAINABILITY_DIR / f"shap_summary_{model_name}_{target}.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        log.info(f"SHAP summary saved → {out}")

        # Dependence plots for top features
        mean_abs = np.abs(shap_values).mean(0)
        top_feat_idx = mean_abs.argsort()[-3:][::-1]
        for idx in top_feat_idx:
            fname = feature_names[idx] if idx < len(feature_names) else f"feat_{idx}"
            fig2, ax2 = plt.subplots(figsize=(8, 5))
            shap.dependence_plot(idx, shap_values, X[:500],
                                 feature_names=feature_names, show=False, ax=ax2)
            plt.tight_layout()
            dep_out = EXPLAINABILITY_DIR / f"shap_dep_{model_name}_{target}_{fname}.png"
            plt.savefig(dep_out, dpi=150, bbox_inches="tight")
            plt.close()

        return shap_values
    except Exception as e:
        log.warning(f"SHAP computation failed: {e}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
#  Main Evaluation
# ═══════════════════════════════════════════════════════════════════════════════
def run_evaluation(
    target: str = "temperature",
    horizon: int = 24,
    run_shap: bool = False,
    shap_model: Optional[str] = None,
) -> pd.DataFrame:
    log.info(f"Evaluating models: target={target}, horizon={horizon}h")

    df = load_featured_data()
    _, _, test_df = temporal_split(df)
    X_test, y_test = get_X_y(test_df, target, horizon=horizon)

    feature_cols = [c for c in X_test.columns if X_test[c].notna().any()]
    X_test_arr = X_test[feature_cols].fillna(0).values
    y_test_arr = y_test.values

    _, train_df, _ = temporal_split(df)
    _, y_train_raw = get_X_y(train_df, target, horizon=horizon)
    y_train_arr = y_train_raw.values

    # Also get val for baseline comparisons
    _, val_df, _ = temporal_split(df)
    X_val, y_val = get_X_y(val_df, target, horizon=horizon)
    X_val_arr = X_val[feature_cols].fillna(0).values
    y_val_arr = y_val.values

    metrics_collector = WeatherMetrics()
    plotter = WeatherPlotter()
    all_preds: Dict[str, np.ndarray] = {}

    model_paths = discover_models(target, horizon)

    if not model_paths:
        log.warning(
            "No saved models found. Run: python scripts/train.py first."
        )
        return pd.DataFrame()

    for model_name, model_path in model_paths.items():
        log.info(f"  Evaluating: {model_name}")
        try:
            model = load_model(model_path)

            # Get predictions
            if hasattr(model, "predict") and callable(model.predict):
                # Check signature
                import inspect
                sig = inspect.signature(model.predict)
                params = list(sig.parameters.keys())

                if len(params) == 1 and params[0] in ("n_steps", "n_periods"):
                    preds = model.predict(len(y_test_arr))
                elif "test_loader" in params:
                    # DL wrapper
                    continue
                else:
                    preds = model.predict(X_test_arr)
            else:
                continue

            n = min(len(preds), len(y_test_arr))
            preds = np.array(preds[:n]).flatten()
            y_t = y_test_arr[:n]

            metrics = compute_all_metrics(y_t, preds, y_train=y_train_arr)
            metrics_collector.evaluate(model_name, target, horizon, y_t, preds, y_train_arr)
            all_preds[model_name] = preds

            log.info(
                f"    RMSE={metrics['rmse']:.4f} | "
                f"MAE={metrics['mae']:.4f} | "
                f"R²={metrics.get('r2', float('nan')):.4f}"
            )

            # Forecast vs Actual plot
            try:
                plotter.plot_forecast_vs_actual(
                    y_t, preds,
                    model_name=model_name,
                    target=target,
                    horizon=horizon,
                )
                plotter.plot_residual_analysis(y_t, preds, model_name=model_name, target=target)
            except Exception as viz_err:
                log.debug(f"    Plot error: {viz_err}")

            # SHAP
            if run_shap and (shap_model is None or model_name == shap_model):
                raw_model = getattr(model, "model", model)
                if hasattr(raw_model, "predict") and hasattr(raw_model, "feature_importances_"):
                    compute_shap(raw_model, X_test_arr[:500], feature_cols, model_name, target)

        except Exception as e:
            log.warning(f"    {model_name} evaluation failed: {e}")

    # Error distribution
    if len(all_preds) >= 2:
        plotter.plot_error_distribution(all_preds, y_test_arr[:len(list(all_preds.values())[0])], target=target)

    # Comparison table
    metrics_df = metrics_collector.to_dataframe()
    if metrics_df.empty:
        log.warning("No metrics collected.")
        return metrics_df

    # Save tables
    metrics_df.sort_values("rmse").to_csv(
        RESULTS_DIR / f"evaluation_{target}_{horizon}h.csv", index=False
    )
    metrics_df.sort_values("rmse").to_excel(
        RESULTS_DIR / f"evaluation_{target}_{horizon}h.xlsx", index=False
    )
    md_table = metrics_df.sort_values("rmse")[
        ["model", "rmse", "mae", "mape", "smape", "r2", "mase"]
    ].to_markdown(index=False)
    (RESULTS_DIR / f"evaluation_{target}_{horizon}h.md").write_text(md_table)

    # Ensemble comparison chart
    plotter.plot_ensemble_comparison(metrics_df, target=target)

    # Print summary table
    print("\n" + "═" * 80)
    print(f"  MODEL EVALUATION — {target.upper()} (horizon={horizon}h)")
    print("═" * 80)
    cols = ["model", "rmse", "mae", "mape", "r2"]
    avail_cols = [c for c in cols if c in metrics_df.columns]
    print(metrics_df.sort_values("rmse")[avail_cols].to_string(index=False))
    print("═" * 80 + "\n")

    return metrics_df


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate trained weather forecasting models.")
    p.add_argument("--target", type=str, default="temperature",
                   choices=REGRESSION_TARGETS,
                   help="Target variable to evaluate (default: temperature)")
    p.add_argument("--horizon", type=int, default=24,
                   help="Forecast horizon in hours (default: 24)")
    p.add_argument("--all-targets", action="store_true",
                   help="Evaluate all regression targets")
    p.add_argument("--shap", action="store_true",
                   help="Compute SHAP explainability")
    p.add_argument("--shap-model", type=str, default=None,
                   help="Model name for SHAP (default: best model)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    targets = REGRESSION_TARGETS if args.all_targets else [args.target]
    for target in targets:
        run_evaluation(
            target=target,
            horizon=args.horizon,
            run_shap=args.shap,
            shap_model=args.shap_model,
        )
