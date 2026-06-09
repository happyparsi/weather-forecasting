"""
Weather Forecasting System — Visualization Module.

Generates all 16 required publication-quality figures:
  1.  Forecast vs Actual
  2.  Residual Analysis
  3.  Error Distribution
  4.  Correlation Heatmap
  5.  Feature Importance
  6.  SHAP Analysis
  7.  Forecast Horizon Performance
  8.  Rolling Forecast Plots
  9.  Seasonal Decomposition
  10. Monthly Weather Trends
  11. Rainfall Distribution
  12. Temperature Trends
  13. Wind Pattern Analysis
  14. Training Curves
  15. Prediction Intervals
  16. Ensemble Performance Comparison

All figures are saved as PNG, SVG, and interactive HTML (Plotly).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import FIGURES_DIR, FIGURE_DPI, PLOT_COLORS, STYLE
from src.logger import get_logger

warnings.filterwarnings("ignore")
log = get_logger("weather.visualization")


# ── Global style ──────────────────────────────────────────────────────────────
try:
    plt.style.use(STYLE)
except OSError:
    plt.style.use("seaborn-v0_8-whitegrid")

sns.set_palette("husl")
FIGSIZE_WIDE = (14, 6)
FIGSIZE_SQUARE = (10, 8)
FIGSIZE_TALL = (12, 10)


def _save(fig: plt.Figure, name: str, dpi: int = FIGURE_DPI) -> None:
    """Save matplotlib figure as PNG and SVG."""
    for ext in ["png", "svg"]:
        p = FIGURES_DIR / f"{name}.{ext}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight", facecolor="white")
    log.info(f"Saved figure: {name}.png / .svg")
    plt.close(fig)


def _save_plotly(fig: go.Figure, name: str) -> None:
    """Save Plotly figure as interactive HTML."""
    p = FIGURES_DIR / f"{name}.html"
    fig.write_html(str(p), include_plotlyjs="cdn")
    log.info(f"Saved interactive: {name}.html")


class WeatherPlotter:
    """Generates all visualizations for the weather forecasting system."""

    def __init__(self, figures_dir: Path = FIGURES_DIR) -> None:
        self.out = figures_dir
        self.out.mkdir(parents=True, exist_ok=True)

    # ── 1. Forecast vs Actual ──────────────────────────────────────────────
    def plot_forecast_vs_actual(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        timestamps: Optional[pd.DatetimeIndex] = None,
        model_name: str = "Model",
        target: str = "temperature",
        horizon: int = 24,
        n_show: int = 500,
    ) -> None:
        fig, axes = plt.subplots(2, 1, figsize=FIGSIZE_WIDE, height_ratios=[3, 1])

        x = timestamps[:n_show] if timestamps is not None else np.arange(n_show)
        yt = y_true[:n_show]
        yp = y_pred[:n_show]

        axes[0].plot(x, yt, color=PLOT_COLORS["actual"], label="Actual", linewidth=1.5, alpha=0.9)
        axes[0].plot(x, yp, color=PLOT_COLORS["predicted"], label="Predicted",
                     linewidth=1.5, alpha=0.85, linestyle="--")
        axes[0].fill_between(x, yt, yp, alpha=0.15, color=PLOT_COLORS["residual"])
        axes[0].set_title(f"{model_name} — {target.title()} Forecast vs Actual (h={horizon}h)",
                          fontsize=13, fontweight="bold")
        axes[0].set_ylabel(target.title())
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        residuals = yp - yt
        axes[1].bar(range(len(residuals)), residuals, color=PLOT_COLORS["residual"], alpha=0.6)
        axes[1].axhline(0, color="black", linewidth=0.8)
        axes[1].set_ylabel("Residual")
        axes[1].set_xlabel("Time Step")

        plt.tight_layout()
        name = f"01_forecast_vs_actual_{model_name}_{target}_{horizon}h"
        _save(fig, name)

        # Plotly interactive version
        pfig = go.Figure()
        pfig.add_trace(go.Scatter(y=yt.tolist(), name="Actual",
                                  line=dict(color=PLOT_COLORS["actual"])))
        pfig.add_trace(go.Scatter(y=yp.tolist(), name="Predicted",
                                  line=dict(color=PLOT_COLORS["predicted"], dash="dash")))
        pfig.update_layout(title=f"{model_name} — {target} Forecast",
                           xaxis_title="Time Step", yaxis_title=target)
        _save_plotly(pfig, name)

    # ── 2. Residual Analysis ───────────────────────────────────────────────
    def plot_residual_analysis(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_name: str = "Model",
        target: str = "temperature",
    ) -> None:
        residuals = y_pred - y_true
        fig, axes = plt.subplots(2, 2, figsize=FIGSIZE_SQUARE)

        # Residuals over time
        axes[0, 0].plot(residuals, color=PLOT_COLORS["residual"], alpha=0.6, linewidth=0.8)
        axes[0, 0].axhline(0, color="black", linewidth=1)
        axes[0, 0].set_title("Residuals over Time")
        axes[0, 0].set_ylabel("Residual")

        # Residuals vs Predicted
        axes[0, 1].scatter(y_pred, residuals, alpha=0.3, s=8, color=PLOT_COLORS["residual"])
        axes[0, 1].axhline(0, color="black", linewidth=1)
        axes[0, 1].set_xlabel("Predicted")
        axes[0, 1].set_ylabel("Residual")
        axes[0, 1].set_title("Residuals vs Predicted")

        # Histogram
        axes[1, 0].hist(residuals, bins=60, color=PLOT_COLORS["residual"],
                        edgecolor="white", alpha=0.8)
        axes[1, 0].axvline(0, color="red", linewidth=1.5, linestyle="--")
        axes[1, 0].set_title("Residual Distribution")
        axes[1, 0].set_xlabel("Residual")

        # Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 1])
        axes[1, 1].set_title("Q-Q Plot (Normality Check)")

        fig.suptitle(f"{model_name} — Residual Analysis ({target})",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()
        _save(fig, f"02_residual_analysis_{model_name}_{target}")

    # ── 3. Error Distribution ──────────────────────────────────────────────
    def plot_error_distribution(
        self,
        results: Dict[str, np.ndarray],  # model_name → predictions
        y_true: np.ndarray,
        target: str = "temperature",
    ) -> None:
        fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_WIDE)

        for name, preds in results.items():
            errs = np.abs(preds[:len(y_true)] - y_true)
            axes[0].hist(errs, bins=50, alpha=0.5, label=name, density=True)
            sns.kdeplot(errs, ax=axes[1], label=name)

        axes[0].set_title("Absolute Error Distribution")
        axes[0].set_xlabel("Absolute Error")
        axes[0].legend(fontsize=8)

        axes[1].set_title("Error KDE Comparison")
        axes[1].set_xlabel("Absolute Error")
        axes[1].legend(fontsize=8)

        fig.suptitle(f"Error Distribution — {target.title()}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        _save(fig, f"03_error_distribution_{target}")

    # ── 4. Correlation Heatmap ─────────────────────────────────────────────
    def plot_correlation_heatmap(self, df: pd.DataFrame) -> None:
        weather_cols = [
            c for c in ["temperature", "humidity", "pressure",
                        "wind_speed", "precipitation", "dew_point",
                        "heat_index", "vapor_pressure"]
            if c in df.columns
        ]
        corr = df[weather_cols].corr()

        fig, ax = plt.subplots(figsize=FIGSIZE_SQUARE)
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(
            corr, mask=mask, annot=True, fmt=".2f",
            cmap="RdYlBu_r", center=0, ax=ax,
            linewidths=0.5, annot_kws={"size": 9},
        )
        ax.set_title("Weather Variable Correlation Matrix", fontsize=13, fontweight="bold")
        plt.tight_layout()
        _save(fig, "04_correlation_heatmap")

        # Plotly interactive
        pfig = px.imshow(
            corr, text_auto=".2f", color_continuous_scale="RdBu_r",
            title="Weather Variable Correlation Matrix"
        )
        _save_plotly(pfig, "04_correlation_heatmap")

    # ── 5. Feature Importance ──────────────────────────────────────────────
    def plot_feature_importance(
        self,
        importances: pd.Series,
        model_name: str = "XGBoost",
        target: str = "temperature",
        top_n: int = 30,
    ) -> None:
        top = importances.head(top_n).sort_values()
        fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.3)))
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top)))
        top.plot(kind="barh", ax=ax, color=colors)
        ax.set_title(f"Top {top_n} Feature Importances — {model_name} ({target})",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("Importance Score")
        plt.tight_layout()
        _save(fig, f"05_feature_importance_{model_name}_{target}")

    # ── 6. SHAP Analysis ──────────────────────────────────────────────────
    def plot_shap_analysis(
        self,
        shap_values: np.ndarray,
        X: pd.DataFrame,
        model_name: str = "XGBoost",
        target: str = "temperature",
    ) -> None:
        try:
            import shap
        except ImportError:
            log.warning("shap not installed — skipping SHAP plots.")
            return

        # Summary plot
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_values, X, show=False, plot_type="bar", max_display=20)
        plt.title(f"SHAP Feature Importance — {model_name} ({target})",
                  fontsize=13, fontweight="bold")
        plt.tight_layout()
        _save(fig, f"06_shap_summary_{model_name}_{target}")

        # Beeswarm
        fig2, ax2 = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_values, X, show=False, max_display=20)
        plt.title(f"SHAP Beeswarm — {model_name} ({target})",
                  fontsize=13, fontweight="bold")
        plt.tight_layout()
        _save(fig2, f"06_shap_beeswarm_{model_name}_{target}")

    # ── 7. Forecast Horizon Performance ───────────────────────────────────
    def plot_horizon_performance(
        self,
        horizon_rmse: Dict[str, List[float]],  # model → list of RMSE per horizon
        horizons: List[int],
        target: str = "temperature",
    ) -> None:
        fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
        for model_name, rmse_vals in horizon_rmse.items():
            ax.plot(horizons, rmse_vals[:len(horizons)], marker="o",
                    label=model_name, linewidth=2)
        ax.set_xlabel("Forecast Horizon (hours)")
        ax.set_ylabel("RMSE")
        ax.set_title(f"Forecast Error by Horizon — {target.title()}",
                     fontsize=13, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        _save(fig, f"07_horizon_performance_{target}")

    # ── 8. Rolling Forecast ────────────────────────────────────────────────
    def plot_rolling_forecast(
        self,
        y_true: pd.Series,
        rolling_preds: pd.Series,
        target: str = "temperature",
    ) -> None:
        fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
        ax.plot(y_true.index, y_true.values, label="Actual",
                color=PLOT_COLORS["actual"], linewidth=1.5)
        ax.plot(rolling_preds.index, rolling_preds.values,
                label="Rolling Forecast", color=PLOT_COLORS["predicted"],
                linewidth=1.5, linestyle="--", alpha=0.85)
        ax.set_title(f"Rolling Walk-Forward Forecast — {target.title()}",
                     fontsize=13, fontweight="bold")
        ax.set_ylabel(target.title())
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        _save(fig, f"08_rolling_forecast_{target}")

    # ── 9. Seasonal Decomposition ──────────────────────────────────────────
    def plot_seasonal_decomposition(
        self, series: pd.Series, target: str = "temperature", period: int = 24 * 7
    ) -> None:
        try:
            from statsmodels.tsa.seasonal import seasonal_decompose
        except ImportError:
            return

        # Downsample for speed — daily means
        daily = series.resample("D").mean().dropna()
        if len(daily) < 2 * 7:
            log.warning("Not enough data for seasonal decomposition.")
            return

        result = seasonal_decompose(daily, model="additive", period=7, extrapolate_trend="freq")

        fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
        components = [("Observed", result.observed), ("Trend", result.trend),
                      ("Seasonal", result.seasonal), ("Residual", result.resid)]
        for ax, (name, comp) in zip(axes, components):
            ax.plot(comp, linewidth=1.2, color=PLOT_COLORS["actual"])
            ax.set_ylabel(name)
            ax.grid(True, alpha=0.3)

        axes[0].set_title(f"Seasonal Decomposition — {target.title()} (Daily Means)",
                          fontsize=13, fontweight="bold")
        plt.tight_layout()
        _save(fig, f"09_seasonal_decomposition_{target}")

    # ── 10. Monthly Trends ─────────────────────────────────────────────────
    def plot_monthly_trends(self, df: pd.DataFrame) -> None:
        targets = [c for c in ["temperature", "humidity", "precipitation", "wind_speed"]
                   if c in df.columns]
        n = len(targets)
        fig, axes = plt.subplots(n, 1, figsize=(14, n * 3), sharex=True)
        if n == 1:
            axes = [axes]
        months = range(1, 13)
        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                       "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

        for ax, col in zip(axes, targets):
            monthly = df.groupby(df.index.month)[col].agg(["mean", "std"])
            ax.bar(months, monthly["mean"], yerr=monthly["std"],
                   color=sns.color_palette("husl", 12), alpha=0.8, width=0.6,
                   capsize=4, error_kw={"linewidth": 1})
            ax.set_xticks(months)
            ax.set_xticklabels(month_names)
            ax.set_ylabel(col.title())
            ax.grid(True, alpha=0.3, axis="y")

        axes[0].set_title("Monthly Weather Trends", fontsize=13, fontweight="bold")
        plt.tight_layout()
        _save(fig, "10_monthly_trends")

    # ── 11. Rainfall Distribution ──────────────────────────────────────────
    def plot_rainfall_distribution(self, df: pd.DataFrame) -> None:
        if "precipitation" not in df.columns:
            return
        prcp = df["precipitation"]
        prcp_nonzero = prcp[prcp > 0.1]

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        # Distribution of non-zero rainfall
        axes[0].hist(prcp_nonzero, bins=60, color=PLOT_COLORS["actual"],
                     edgecolor="white", alpha=0.8, log=True)
        axes[0].set_title("Rainfall Distribution (log scale)")
        axes[0].set_xlabel("Precipitation (mm)")
        axes[0].set_ylabel("Count (log)")

        # Monthly rainfall total
        monthly = df.groupby(df.index.month)["precipitation"].sum()
        axes[1].bar(monthly.index, monthly.values,
                    color=sns.color_palette("Blues_d", 12), alpha=0.9)
        axes[1].set_title("Total Monthly Precipitation")
        axes[1].set_xlabel("Month")
        axes[1].set_ylabel("Total Precipitation (mm)")

        # Rain/no-rain days by month
        if "rain_flag" in df.columns:
            rain_by_month = df.groupby(df.index.month)["rain_flag"].mean() * 100
            axes[2].plot(rain_by_month.index, rain_by_month.values,
                         marker="o", color=PLOT_COLORS["actual"], linewidth=2)
            axes[2].fill_between(rain_by_month.index, rain_by_month.values, alpha=0.2)
            axes[2].set_title("Probability of Rain by Month (%)")
            axes[2].set_xlabel("Month")
            axes[2].set_ylabel("Rain Probability (%)")

        fig.suptitle("Rainfall / Precipitation Analysis", fontsize=13, fontweight="bold")
        plt.tight_layout()
        _save(fig, "11_rainfall_distribution")

    # ── 12. Temperature Trends ─────────────────────────────────────────────
    def plot_temperature_trends(self, df: pd.DataFrame) -> None:
        if "temperature" not in df.columns:
            return
        fig, axes = plt.subplots(2, 2, figsize=FIGSIZE_TALL)
        temp = df["temperature"]

        # Annual trend
        annual = temp.resample("Y").mean()
        axes[0, 0].plot(annual.index, annual.values, marker="o",
                        color=PLOT_COLORS["actual"], linewidth=2)
        axes[0, 0].set_title("Annual Mean Temperature Trend")
        axes[0, 0].set_ylabel("°C")

        # Diurnal cycle
        hourly = df.groupby(df.index.hour)["temperature"].mean()
        axes[0, 1].fill_between(hourly.index, hourly.values,
                                alpha=0.6, color=PLOT_COLORS["actual"])
        axes[0, 1].plot(hourly.index, hourly.values, color=PLOT_COLORS["actual"])
        axes[0, 1].set_title("Diurnal Temperature Cycle")
        axes[0, 1].set_xlabel("Hour of Day")
        axes[0, 1].set_ylabel("Mean Temp (°C)")

        # Box plot by season
        df_copy = df.copy()
        season_map = {12: "Winter", 1: "Winter", 2: "Winter",
                      3: "Spring", 4: "Spring", 5: "Spring",
                      6: "Summer", 7: "Summer", 8: "Summer",
                      9: "Autumn", 10: "Autumn", 11: "Autumn"}
        df_copy["season"] = df_copy.index.month.map(season_map)
        order = ["Winter", "Spring", "Summer", "Autumn"]
        sns.boxplot(data=df_copy, x="season", y="temperature",
                    order=order, ax=axes[1, 0], palette="husl")
        axes[1, 0].set_title("Temperature by Season")

        # Heatmap: hour × month
        pivot = df.groupby([df.index.month, df.index.hour])["temperature"].mean().unstack()
        sns.heatmap(pivot, cmap="RdYlBu_r", ax=axes[1, 1], cbar_kws={"label": "°C"})
        axes[1, 1].set_title("Temperature Heatmap (Month × Hour)")
        axes[1, 1].set_xlabel("Hour of Day")
        axes[1, 1].set_ylabel("Month")

        fig.suptitle("Temperature Analysis", fontsize=13, fontweight="bold")
        plt.tight_layout()
        _save(fig, "12_temperature_trends")

    # ── 13. Wind Pattern Analysis ──────────────────────────────────────────
    def plot_wind_analysis(self, df: pd.DataFrame) -> None:
        if "wind_speed" not in df.columns:
            return
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        # Wind speed distribution
        axes[0].hist(df["wind_speed"].dropna(), bins=50,
                     color=PLOT_COLORS["actual"], edgecolor="white", alpha=0.8)
        axes[0].set_title("Wind Speed Distribution")
        axes[0].set_xlabel("Wind Speed (km/h)")

        # Wind speed by hour
        hourly_wind = df.groupby(df.index.hour)["wind_speed"].mean()
        axes[1].plot(hourly_wind.index, hourly_wind.values,
                     marker="o", color=PLOT_COLORS["predicted"], linewidth=2)
        axes[1].fill_between(hourly_wind.index, hourly_wind.values, alpha=0.2)
        axes[1].set_title("Mean Wind Speed by Hour")
        axes[1].set_xlabel("Hour of Day")
        axes[1].set_ylabel("Mean Speed (km/h)")

        # Wind direction rose (if available)
        if "wind_direction" in df.columns:
            wdir = df["wind_direction"].dropna()
            bins = np.arange(0, 370, 30)
            counts, _ = np.histogram(wdir, bins=bins)
            angles = np.deg2rad(bins[:-1])
            ax_polar = fig.add_axes([0.7, 0.1, 0.28, 0.8], projection="polar")
            ax_polar.bar(angles, counts, width=np.deg2rad(30),
                         alpha=0.7, color=PLOT_COLORS["actual"], align="edge")
            ax_polar.set_title("Wind Rose")
            ax_polar.set_theta_zero_location("N")
            ax_polar.set_theta_direction(-1)
            axes[2].set_visible(False)
        else:
            axes[2].hist(df["wind_speed"].dropna(), bins=30,
                         cumulative=True, density=True,
                         color=PLOT_COLORS["predicted"], alpha=0.8)
            axes[2].set_title("Wind Speed CDF")
            axes[2].set_xlabel("Wind Speed (km/h)")
            axes[2].set_ylabel("Cumulative Probability")

        fig.suptitle("Wind Pattern Analysis", fontsize=13, fontweight="bold")
        plt.tight_layout()
        _save(fig, "13_wind_analysis")

    # ── 14. Training Curves ────────────────────────────────────────────────
    def plot_training_curves(
        self,
        train_losses: List[float],
        val_losses: List[float],
        model_name: str = "LSTM",
    ) -> None:
        fig, ax = plt.subplots(figsize=(10, 5))
        epochs = range(1, len(train_losses) + 1)
        ax.plot(epochs, train_losses, label="Train Loss",
                color=PLOT_COLORS["actual"], linewidth=2)
        ax.plot(epochs, val_losses, label="Val Loss",
                color=PLOT_COLORS["predicted"], linewidth=2, linestyle="--")
        best_epoch = int(np.argmin(val_losses)) + 1
        ax.axvline(best_epoch, color="gray", linestyle=":", linewidth=1.5,
                   label=f"Best epoch ({best_epoch})")
        ax.set_title(f"{model_name} — Training Curves", fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (MSE)")
        ax.legend()
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        _save(fig, f"14_training_curves_{model_name}")

    # ── 15. Prediction Intervals ───────────────────────────────────────────
    def plot_prediction_intervals(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        target: str = "temperature",
        n_show: int = 200,
    ) -> None:
        fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
        x = np.arange(n_show)
        yt = y_true[:n_show]
        yp = y_pred[:n_show]
        lo = lower[:n_show]
        hi = upper[:n_show]

        ax.fill_between(x, lo, hi, alpha=0.25, color=PLOT_COLORS["confidence"],
                        label="90% Prediction Interval")
        ax.plot(x, yt, color=PLOT_COLORS["actual"], linewidth=1.5, label="Actual")
        ax.plot(x, yp, color=PLOT_COLORS["predicted"], linewidth=1.5,
                linestyle="--", label="Predicted")

        coverage = np.mean((yt >= lo) & (yt <= hi)) * 100
        ax.set_title(
            f"Prediction Intervals — {target.title()} (Coverage: {coverage:.1f}%)",
            fontsize=13, fontweight="bold"
        )
        ax.set_ylabel(target.title())
        ax.set_xlabel("Time Step")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        _save(fig, f"15_prediction_intervals_{target}")

    # ── 16. Ensemble Comparison ────────────────────────────────────────────
    def plot_ensemble_comparison(
        self,
        metrics_df: pd.DataFrame,
        target: str = "temperature",
        metric: str = "rmse",
    ) -> None:
        sub = metrics_df[metrics_df["target"] == target].copy()
        if sub.empty:
            return
        sub = sub.sort_values(metric)

        fig, ax = plt.subplots(figsize=(12, 6))
        colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(sub)))
        bars = ax.barh(sub["model"], sub[metric], color=colors, alpha=0.85)

        # Value labels
        for bar, val in zip(bars, sub[metric]):
            ax.text(val + max(sub[metric]) * 0.005, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=9)

        ax.set_title(f"Model Comparison — {target.title()} ({metric.upper()})",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel(metric.upper())
        ax.grid(True, axis="x", alpha=0.3)
        plt.tight_layout()
        _save(fig, f"16_ensemble_comparison_{target}_{metric}")

        # Plotly interactive
        pfig = px.bar(sub, x=metric, y="model", orientation="h",
                      title=f"Model Comparison — {target} ({metric.upper()})",
                      color=metric, color_continuous_scale="RdYlGn_r")
        _save_plotly(pfig, f"16_ensemble_comparison_{target}_{metric}")

    # ── All-in-one ─────────────────────────────────────────────────────────
    def generate_all_eda_plots(self, df: pd.DataFrame) -> None:
        """Generate all EDA plots from a feature dataframe."""
        log.info("Generating all EDA visualizations …")
        self.plot_correlation_heatmap(df)
        self.plot_monthly_trends(df)
        self.plot_rainfall_distribution(df)
        self.plot_temperature_trends(df)
        self.plot_wind_analysis(df)

        for col in ["temperature", "humidity", "precipitation", "pressure"]:
            if col in df.columns:
                self.plot_seasonal_decomposition(df[col], target=col)
        log.info("All EDA plots generated.")
