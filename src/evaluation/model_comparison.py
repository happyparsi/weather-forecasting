"""
Model Comparison Module.

Generates five comparison tables:
  1. Overall Model Comparison (all metrics)
  2. Horizon-wise Comparison (RMSE per forecast step)
  3. Ensemble Comparison
  4. Hyperparameter Comparison
  5. Computational Cost Comparison

Exports: CSV, Excel, Markdown
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import RESULTS_DIR, TABLES_DIR
from src.logger import get_logger

log = get_logger("weather.comparison")


# ═══════════════════════════════════════════════════════════════════════════════
#  Table 1: Overall Model Comparison
# ═══════════════════════════════════════════════════════════════════════════════
def build_overall_comparison(metrics_records: List[Dict]) -> pd.DataFrame:
    """
    Build a wide-format comparison table from a list of metric records.

    Parameters
    ----------
    metrics_records : List of dicts with keys:
        model, target, horizon_h, rmse, mae, mape, smape, r2, mase, wape, ...
    """
    df = pd.DataFrame(metrics_records)
    if df.empty:
        return df

    float_cols = ["rmse", "mae", "mape", "smape", "r2", "mase",
                  "wape", "forecast_bias", "medae", "explained_variance"]
    for c in float_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").round(4)

    # Rank within each (target, horizon_h) group by RMSE
    if "rmse" in df.columns:
        df["rank"] = df.groupby(["target", "horizon_h"])["rmse"].rank(method="min").astype(int)

    df = df.sort_values(["target", "horizon_h", "rmse"])
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  Table 2: Horizon-wise Comparison
# ═══════════════════════════════════════════════════════════════════════════════
def build_horizon_comparison(
    predictions: Dict[str, Dict[int, np.ndarray]],   # model → {horizon: preds}
    actuals:     Dict[int, np.ndarray],               # horizon → y_true
    target: str = "temperature",
) -> pd.DataFrame:
    """
    Compute RMSE/MAE for each model × horizon combination.

    Returns a pivot table: rows=model, columns=horizon, values=RMSE.
    """
    from src.evaluation.metrics import mae as _mae, rmse as _rmse

    rows = []
    for model_name, horizon_dict in predictions.items():
        for horizon, preds in horizon_dict.items():
            y_true = actuals.get(horizon, np.array([]))
            n = min(len(preds), len(y_true))
            if n == 0:
                continue
            rows.append({
                "model": model_name,
                "horizon_h": horizon,
                "rmse": round(_rmse(y_true[:n], preds[:n]), 4),
                "mae":  round(_mae(y_true[:n],  preds[:n]), 4),
            })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    pivot_rmse = df.pivot(index="model", columns="horizon_h", values="rmse")
    pivot_rmse.columns = [f"h={c}h" for c in pivot_rmse.columns]
    pivot_rmse = pivot_rmse.sort_values(pivot_rmse.columns[0])
    return pivot_rmse


# ═══════════════════════════════════════════════════════════════════════════════
#  Table 3: Ensemble Comparison
# ═══════════════════════════════════════════════════════════════════════════════
def build_ensemble_comparison(ensemble_metrics: List[Dict]) -> pd.DataFrame:
    """
    Compare ensemble methods against the best individual model.

    ensemble_metrics: list of {method, rmse, mae, mape, r2, improvement_pct}
    """
    df = pd.DataFrame(ensemble_metrics)
    if df.empty:
        return df

    for c in ["rmse", "mae", "mape", "r2"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").round(4)

    df = df.sort_values("rmse")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  Table 4: Hyperparameter Comparison
# ═══════════════════════════════════════════════════════════════════════════════
def build_hyperparameter_comparison(params_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load best_parameters.json and pivot into a readable comparison table.
    """
    p = params_path or RESULTS_DIR / "best_parameters.json"
    if not p.exists():
        return pd.DataFrame()

    with open(p) as fh:
        data = json.load(fh)

    rows = []
    for target, model_dict in data.items():
        for model_name, params in model_dict.items():
            row = {"target": target, "model": model_name}
            row.update(params)
            rows.append(row)

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
#  Table 5: Computational Cost Comparison
# ═══════════════════════════════════════════════════════════════════════════════
def build_cost_comparison(
    cost_records: Optional[List[Dict]] = None,
    metrics_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Build a computational cost table from timing data or from the
    train_time_s column of the metrics DataFrame.
    """
    if cost_records:
        df = pd.DataFrame(cost_records)
    elif metrics_df is not None and "train_time_s" in metrics_df.columns:
        df = (
            metrics_df
            .groupby("model")["train_time_s"]
            .agg(["mean", "min", "max"])
            .rename(columns={"mean": "avg_train_s", "min": "min_s", "max": "max_s"})
            .reset_index()
            .round(2)
        )
        df = df.sort_values("avg_train_s")
    else:
        df = pd.DataFrame(columns=["model", "avg_train_s", "min_s", "max_s"])

    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  Export Helper
# ═══════════════════════════════════════════════════════════════════════════════
def _export(df: pd.DataFrame, stem: str) -> None:
    """Save DataFrame as CSV, Excel, and Markdown."""
    if df.empty:
        log.warning(f"Empty DataFrame — skipping export for '{stem}'")
        return

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    csv_p = TABLES_DIR / f"{stem}.csv"
    xlsx_p = TABLES_DIR / f"{stem}.xlsx"
    md_p   = TABLES_DIR / f"{stem}.md"

    df.to_csv(csv_p, index=True)
    df.to_excel(xlsx_p, index=True)
    md_p.write_text(df.to_markdown(), encoding="utf-8")

    log.info(f"  Saved: {csv_p.name} | {xlsx_p.name} | {md_p.name}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Orchestrator
# ═══════════════════════════════════════════════════════════════════════════════
class ModelComparisonReporter:
    """Builds and exports all five comparison tables."""

    def __init__(self) -> None:
        self.tables: Dict[str, pd.DataFrame] = {}

    def load_from_csvs(self) -> "ModelComparisonReporter":
        """Auto-load metrics from all evaluation CSVs in results/."""
        records = []
        for csv_p in sorted(RESULTS_DIR.glob("evaluation_*.csv")):
            try:
                sub = pd.read_csv(csv_p)
                records.extend(sub.to_dict("records"))
            except Exception as e:
                log.warning(f"Could not load {csv_p.name}: {e}")

        if records:
            self.tables["overall"] = build_overall_comparison(records)
            log.info(f"Loaded {len(records)} metric records from CSVs.")
        return self

    def add_horizon_table(
        self,
        predictions: Dict[str, Dict[int, np.ndarray]],
        actuals: Dict[int, np.ndarray],
        target: str = "temperature",
    ) -> "ModelComparisonReporter":
        self.tables["horizon"] = build_horizon_comparison(predictions, actuals, target)
        return self

    def add_ensemble_table(self, records: List[Dict]) -> "ModelComparisonReporter":
        self.tables["ensemble"] = build_ensemble_comparison(records)
        return self

    def add_cost_table(
        self, cost_records: Optional[List[Dict]] = None
    ) -> "ModelComparisonReporter":
        overall = self.tables.get("overall")
        self.tables["cost"] = build_cost_comparison(cost_records, overall)
        return self

    def add_hyperparameter_table(self) -> "ModelComparisonReporter":
        self.tables["hyperparameters"] = build_hyperparameter_comparison()
        return self

    def export_all(self) -> None:
        log.info("Exporting comparison tables …")
        name_map = {
            "overall":        "table1_overall_model_comparison",
            "horizon":        "table2_horizon_wise_comparison",
            "ensemble":       "table3_ensemble_comparison",
            "hyperparameters":"table4_hyperparameter_comparison",
            "cost":           "table5_computational_cost",
        }
        for key, stem in name_map.items():
            if key in self.tables:
                _export(self.tables[key], stem)
        log.info(f"All tables saved to {TABLES_DIR}")

    def print_all(self) -> None:
        labels = {
            "overall":        "Table 1 — Overall Model Comparison",
            "horizon":        "Table 2 — Horizon-wise RMSE",
            "ensemble":       "Table 3 — Ensemble Comparison",
            "hyperparameters":"Table 4 — Best Hyperparameters",
            "cost":           "Table 5 — Computational Cost",
        }
        for key, label in labels.items():
            if key not in self.tables or self.tables[key].empty:
                continue
            print("\n" + "═" * 80)
            print(f"  {label}")
            print("═" * 80)
            print(self.tables[key].to_string())
