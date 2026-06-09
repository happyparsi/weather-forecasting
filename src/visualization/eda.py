"""
Exploratory Data Analysis Module.

Generates the full EDA suite:
  1.  Missing Value Analysis
  2.  Seasonal Trends
  3.  Monthly Patterns
  4.  Daily Cycles
  5.  Correlation Analysis
  6.  Weather Variable Distributions
  7.  Extreme Event Detection
  8.  Climate Trend Analysis
  9.  Autocorrelation & Partial Autocorrelation
  10. Outlier Detection visualizations
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, FIGURE_DPI, REGRESSION_TARGETS
from src.logger import get_logger

warnings.filterwarnings("ignore")
log = get_logger("weather.eda")

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    plt.style.use("ggplot")


def _savefig(fig: plt.Figure, name: str) -> None:
    for ext in ("png", "svg"):
        p = FIGURES_DIR / f"{name}.{ext}"
        fig.savefig(p, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info(f"  Saved: {name}.png")


# ═══════════════════════════════════════════════════════════════════════════════
#  1. Missing Value Analysis
# ═══════════════════════════════════════════════════════════════════════════════
def plot_missing_values(df: pd.DataFrame) -> None:
    missing = df.isnull().mean() * 100
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        log.info("No missing values to plot.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, max(4, len(missing) * 0.4)))

    # Bar chart
    colors = plt.cm.RdYlGn_r(missing.values / 100)
    missing.plot(kind="barh", ax=axes[0], color=colors)
    axes[0].set_xlabel("Missing (%)")
    axes[0].set_title("Missing Values per Feature (%)")
    axes[0].axvline(5, color="orange", linestyle="--", linewidth=1, label="5% threshold")
    axes[0].legend()

    # Heatmap of first 200 rows
    subset = df[missing.index].head(200)
    sns.heatmap(subset.isnull().T, cmap="YlOrRd", cbar=False,
                ax=axes[1], yticklabels=True)
    axes[1].set_title("Missing Value Heatmap (first 200 rows)")
    axes[1].set_xlabel("Row Index")

    fig.suptitle("Missing Value Analysis", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, "eda_01_missing_values")


# ═══════════════════════════════════════════════════════════════════════════════
#  2. Seasonal Trends
# ═══════════════════════════════════════════════════════════════════════════════
def plot_seasonal_trends(df: pd.DataFrame) -> None:
    target_cols = [c for c in REGRESSION_TARGETS if c in df.columns]
    n = len(target_cols)
    if n == 0:
        return

    season_labels = ["Winter", "Spring", "Summer", "Autumn"]
    season_map = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1,
                  6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
    df_tmp = df.copy()
    df_tmp["season_idx"] = df_tmp.index.month.map(season_map)

    fig, axes = plt.subplots(n, 1, figsize=(14, n * 3), sharex=False)
    if n == 1:
        axes = [axes]

    palette = sns.color_palette("husl", 4)
    for ax, col in zip(axes, target_cols):
        for s_idx, s_name in enumerate(season_labels):
            s_data = df_tmp[df_tmp["season_idx"] == s_idx][col].dropna()
            if not s_data.empty:
                ax.hist(s_data, bins=50, alpha=0.55,
                        label=s_name, color=palette[s_idx], density=True)
        ax.set_title(f"{col.title()} — Seasonal Distribution")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Seasonal Trends", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, "eda_02_seasonal_trends")


# ═══════════════════════════════════════════════════════════════════════════════
#  3. Monthly Patterns
# ═══════════════════════════════════════════════════════════════════════════════
def plot_monthly_patterns(df: pd.DataFrame) -> None:
    target_cols = [c for c in REGRESSION_TARGETS if c in df.columns]
    if not target_cols:
        return

    n = len(target_cols)
    fig, axes = plt.subplots(n, 1, figsize=(14, n * 3))
    if n == 1:
        axes = [axes]

    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    for ax, col in zip(axes, target_cols):
        monthly = df.groupby(df.index.month)[col].agg(["mean", "std", "min", "max"])
        x = np.arange(1, 13)
        ax.fill_between(x, monthly["min"], monthly["max"], alpha=0.15, color="#2196F3", label="Min-Max")
        ax.fill_between(x, monthly["mean"] - monthly["std"],
                        monthly["mean"] + monthly["std"], alpha=0.3, color="#2196F3", label="±1 Std")
        ax.plot(x, monthly["mean"], marker="o", color="#1565C0", linewidth=2, label="Mean")
        ax.set_xticks(x)
        ax.set_xticklabels(month_labels)
        ax.set_title(f"{col.title()} — Monthly Pattern")
        ax.set_ylabel(col.title())
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Monthly Patterns", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, "eda_03_monthly_patterns")


# ═══════════════════════════════════════════════════════════════════════════════
#  4. Daily Cycles (Diurnal)
# ═══════════════════════════════════════════════════════════════════════════════
def plot_daily_cycles(df: pd.DataFrame) -> None:
    target_cols = [c for c in ["temperature", "humidity", "wind_speed", "pressure"]
                   if c in df.columns]
    if not target_cols:
        return

    n = len(target_cols)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 5))
    if n == 1:
        axes = [axes]

    palette = sns.color_palette("husl", n)
    for ax, col, color in zip(axes, target_cols, palette):
        hourly = df.groupby(df.index.hour)[col].agg(["mean", "std"])
        hours = hourly.index
        ax.fill_between(hours, hourly["mean"] - hourly["std"],
                        hourly["mean"] + hourly["std"], alpha=0.25, color=color)
        ax.plot(hours, hourly["mean"], marker="o", color=color, linewidth=2)
        ax.set_xticks(range(0, 24, 3))
        ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 3)], rotation=45, fontsize=7)
        ax.set_title(f"{col.title()}\nDiurnal Cycle")
        ax.set_ylabel(col.title())
        ax.grid(True, alpha=0.3)

    fig.suptitle("Daily (Diurnal) Cycles", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, "eda_04_daily_cycles")


# ═══════════════════════════════════════════════════════════════════════════════
#  5. Correlation Analysis
# ═══════════════════════════════════════════════════════════════════════════════
def plot_correlation_analysis(df: pd.DataFrame) -> None:
    weather_cols = [c for c in [
        "temperature", "humidity", "pressure", "wind_speed",
        "precipitation", "dew_point", "heat_index", "vapor_pressure",
        "wind_u", "wind_v",
    ] if c in df.columns]

    if len(weather_cols) < 2:
        return

    corr = df[weather_cols].corr()

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Full heatmap
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=~mask, annot=True, fmt=".2f",
                cmap="RdYlBu_r", center=0, ax=axes[0],
                linewidths=0.5, annot_kws={"size": 8},
                vmin=-1, vmax=1)
    axes[0].set_title("Correlation Matrix (lower triangle)")

    # Correlation with temperature (bar chart)
    if "temperature" in corr.columns:
        temp_corr = corr["temperature"].drop("temperature").sort_values()
        colors = ["#E53935" if v > 0 else "#1E88E5" for v in temp_corr.values]
        temp_corr.plot(kind="barh", ax=axes[1], color=colors, alpha=0.85)
        axes[1].axvline(0, color="black", linewidth=0.8)
        axes[1].set_title("Correlation with Temperature")
        axes[1].set_xlabel("Pearson r")
        axes[1].grid(True, axis="x", alpha=0.3)

    fig.suptitle("Correlation Analysis", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, "eda_05_correlation_analysis")


# ═══════════════════════════════════════════════════════════════════════════════
#  6. Variable Distributions
# ═══════════════════════════════════════════════════════════════════════════════
def plot_variable_distributions(df: pd.DataFrame) -> None:
    target_cols = [c for c in REGRESSION_TARGETS if c in df.columns]
    n = len(target_cols)
    if n == 0:
        return

    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes_flat = axes.flatten() if n > 1 else [axes]

    palette = sns.color_palette("husl", n)
    for i, (col, color) in enumerate(zip(target_cols, palette)):
        ax = axes_flat[i]
        data = df[col].dropna()
        ax.hist(data, bins=60, color=color, alpha=0.75, density=True, edgecolor="white")
        ax.axvline(data.mean(), color="red", linewidth=1.5, linestyle="--", label=f"Mean={data.mean():.2f}")
        ax.axvline(data.median(), color="black", linewidth=1.5, linestyle=":", label=f"Median={data.median():.2f}")
        ax.set_title(col.title())
        ax.set_ylabel("Density")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle("Weather Variable Distributions", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, "eda_06_variable_distributions")


# ═══════════════════════════════════════════════════════════════════════════════
#  7. Extreme Event Detection
# ═══════════════════════════════════════════════════════════════════════════════
def plot_extreme_events(df: pd.DataFrame) -> None:
    extreme_cols = [c for c in ["temperature", "wind_speed", "precipitation"] if c in df.columns]
    if not extreme_cols:
        return

    n = len(extreme_cols)
    fig, axes = plt.subplots(n, 1, figsize=(14, n * 3))
    if n == 1:
        axes = [axes]

    for ax, col in zip(axes, extreme_cols):
        series = df[col].dropna()
        p99 = np.percentile(series, 99)
        p01 = np.percentile(series, 1)
        extreme_hi = series[series >= p99]
        extreme_lo = series[series <= p01]

        # Plot the full series (daily resample for speed)
        daily = series.resample("D").mean()
        ax.plot(daily.index, daily.values, color="#90CAF9", linewidth=0.8, alpha=0.9, label="Daily Mean")
        ax.scatter(extreme_hi.index, extreme_hi.values, color="#E53935", s=12, zorder=5, label=f"Extreme High (≥p99)")
        ax.scatter(extreme_lo.index, extreme_lo.values, color="#1E88E5", s=12, zorder=5, label=f"Extreme Low (≤p01)")
        ax.axhline(p99, color="#E53935", linewidth=1, linestyle="--", alpha=0.6)
        ax.axhline(p01, color="#1E88E5", linewidth=1, linestyle="--", alpha=0.6)
        ax.set_title(f"{col.title()} — Extreme Events (n_hi={len(extreme_hi)}, n_lo={len(extreme_lo)})")
        ax.set_ylabel(col.title())
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)

    fig.suptitle("Extreme Weather Event Detection", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, "eda_07_extreme_events")


# ═══════════════════════════════════════════════════════════════════════════════
#  8. Climate Trend Analysis (annual)
# ═══════════════════════════════════════════════════════════════════════════════
def plot_climate_trends(df: pd.DataFrame) -> None:
    trend_cols = [c for c in ["temperature", "precipitation"] if c in df.columns]
    if not trend_cols:
        return

    n = len(trend_cols)
    fig, axes = plt.subplots(n, 1, figsize=(14, n * 4))
    if n == 1:
        axes = [axes]

    for ax, col in zip(axes, trend_cols):
        annual = df[col].resample("Y").mean().dropna()
        if len(annual) < 2:
            continue

        x = np.arange(len(annual))
        y = annual.values
        coeffs = np.polyfit(x, y, 1)
        trend_line = np.poly1d(coeffs)(x)
        slope_per_decade = coeffs[0] * 10

        ax.bar(annual.index.year, y, color="#64B5F6", alpha=0.7, width=0.7, label="Annual Mean")
        ax.plot(annual.index.year, trend_line, color="#E53935", linewidth=2.5,
                label=f"Trend: {slope_per_decade:+.3f}/decade")
        ax.fill_between(annual.index.year, y, trend_line,
                        alpha=0.15, color="#E53935")
        ax.set_title(f"{col.title()} — Long-term Climate Trend")
        ax.set_ylabel(col.title())
        ax.set_xlabel("Year")
        ax.legend()
        ax.grid(True, alpha=0.3)

    fig.suptitle("Climate Trend Analysis", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, "eda_08_climate_trends")


# ═══════════════════════════════════════════════════════════════════════════════
#  9. Autocorrelation
# ═══════════════════════════════════════════════════════════════════════════════
def plot_autocorrelation(df: pd.DataFrame, col: str = "temperature", n_lags: int = 72) -> None:
    if col not in df.columns:
        return

    try:
        from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    except ImportError:
        return

    series = df[col].dropna()
    fig, axes = plt.subplots(2, 1, figsize=(14, 7))
    plot_acf(series, lags=n_lags, ax=axes[0], alpha=0.05)
    axes[0].set_title(f"Autocorrelation Function (ACF) — {col.title()}")
    plot_pacf(series, lags=n_lags, ax=axes[1], alpha=0.05, method="ywm")
    axes[1].set_title(f"Partial ACF (PACF) — {col.title()}")
    plt.tight_layout()
    _savefig(fig, f"eda_09_autocorrelation_{col}")


# ═══════════════════════════════════════════════════════════════════════════════
#  10. Outlier Detection (box plots + IQR)
# ═══════════════════════════════════════════════════════════════════════════════
def plot_outlier_detection(df: pd.DataFrame) -> None:
    target_cols = [c for c in REGRESSION_TARGETS if c in df.columns]
    n = len(target_cols)
    if n == 0:
        return

    fig, axes = plt.subplots(1, n, figsize=(4 * n, 6))
    if n == 1:
        axes = [axes]

    palette = sns.color_palette("husl", n)
    for ax, col, color in zip(axes, target_cols, palette):
        data = df[col].dropna()
        q1, q3 = data.quantile(0.25), data.quantile(0.75)
        iqr = q3 - q1
        outlier_mask = (data < q1 - 1.5 * iqr) | (data > q3 + 1.5 * iqr)
        n_outliers = outlier_mask.sum()

        bp = ax.boxplot(data, patch_artist=True, notch=True,
                        boxprops=dict(facecolor=color, alpha=0.6),
                        medianprops=dict(color="black", linewidth=2),
                        flierprops=dict(marker=".", markersize=2, alpha=0.3))
        ax.set_title(f"{col.title()}\n({n_outliers:,} outliers, {n_outliers/len(data)*100:.1f}%)")
        ax.set_ylabel(col.title())
        ax.grid(True, alpha=0.3)

    fig.suptitle("Outlier Detection (Box Plots)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _savefig(fig, "eda_10_outlier_detection")


# ═══════════════════════════════════════════════════════════════════════════════
#  Master EDA Runner
# ═══════════════════════════════════════════════════════════════════════════════
def run_full_eda(df: pd.DataFrame) -> None:
    """Run the complete EDA pipeline and save all figures."""
    log.info("Running full EDA pipeline …")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    steps = [
        ("Missing Value Analysis",     lambda: plot_missing_values(df)),
        ("Seasonal Trends",            lambda: plot_seasonal_trends(df)),
        ("Monthly Patterns",           lambda: plot_monthly_patterns(df)),
        ("Daily Cycles",               lambda: plot_daily_cycles(df)),
        ("Correlation Analysis",       lambda: plot_correlation_analysis(df)),
        ("Variable Distributions",     lambda: plot_variable_distributions(df)),
        ("Extreme Event Detection",    lambda: plot_extreme_events(df)),
        ("Climate Trend Analysis",     lambda: plot_climate_trends(df)),
        ("Autocorrelation",            lambda: plot_autocorrelation(df, "temperature")),
        ("Outlier Detection",          lambda: plot_outlier_detection(df)),
    ]

    for name, fn in steps:
        try:
            fn()
            log.info(f"  ✓ {name}")
        except Exception as e:
            log.warning(f"  ✗ {name} failed: {e}")

    log.info(f"EDA complete. Figures saved to {FIGURES_DIR}")
