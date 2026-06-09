#!/usr/bin/env python3
"""
Weather Forecasting System — Preprocessing Script.

Loads raw processed data, runs the full feature engineering pipeline,
generates EDA visualizations, and saves the feature-enriched dataset.

Usage
-----
    python scripts/preprocess.py
    python scripts/preprocess.py --input data/processed/my_data.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.config import PROCESSED_DIR, cfg
from src.dataset import load_processed_data, save_split_metadata, temporal_split
from src.feature_engineering import WeatherFeatureEngineer
from src.logger import get_logger
from src.visualization.plotter import WeatherPlotter

log = get_logger("weather.preprocess")


def run_preprocessing(input_path: Optional[Path] = None) -> Path:
    """
    Full preprocessing pipeline.

    Returns
    -------
    Path to the saved features parquet file.
    """
    log.info("=" * 60)
    log.info("Weather Forecasting — Preprocessing Pipeline")
    log.info("=" * 60)

    # ── Load raw data ─────────────────────────────────────────────────────
    df = load_processed_data(input_path)
    log.info(f"Input shape: {df.shape}")
    log.info(f"Date range : {df.index[0].date()} → {df.index[-1].date()}")
    log.info(f"Columns    : {list(df.columns)}")

    # ── Feature Engineering ───────────────────────────────────────────────
    log.info("\nRunning feature engineering …")
    engineer = WeatherFeatureEngineer()
    df_features = engineer.fit_transform(df)

    log.info(f"Feature shape: {df_features.shape}")
    log.info(f"Features created: {len(engineer.feature_names)}")

    # ── EDA Visualizations ────────────────────────────────────────────────
    log.info("\nGenerating EDA visualizations …")
    plotter = WeatherPlotter()
    try:
        plotter.generate_all_eda_plots(df_features)
        log.info("EDA plots saved to reports/figures/")
    except Exception as e:
        log.warning(f"Some EDA plots failed (non-critical): {e}")

    # ── Missing Value Report ──────────────────────────────────────────────
    missing = df_features.isnull().sum()
    missing_pct = (missing / len(df_features) * 100).round(2)
    missing_report = pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct})
    missing_report = missing_report[missing_report["missing_count"] > 0].sort_values(
        "missing_pct", ascending=False
    )
    if len(missing_report) > 0:
        log.info(f"\nMissing value report (top 10):\n{missing_report.head(10)}")
    else:
        log.info("No missing values in feature DataFrame.")

    # ── Save features ─────────────────────────────────────────────────────
    # Determine output name from input
    existing_files = sorted(PROCESSED_DIR.glob("*_processed.parquet"))
    if existing_files:
        stem = existing_files[-1].stem.replace("_processed", "")
    else:
        stem = "weather"

    out_path = PROCESSED_DIR / f"{stem}_features.parquet"
    df_features.to_parquet(out_path)
    log.info(f"\nFeature data saved → {out_path}")

    # ── Save split metadata ───────────────────────────────────────────────
    train_df, val_df, test_df = temporal_split(df_features)
    save_split_metadata(train_df, val_df, test_df)

    # ── Feature summary ───────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  PREPROCESSING COMPLETE")
    print("═" * 60)
    print(f"  Input rows          : {len(df):,}")
    print(f"  Feature matrix rows : {len(df_features):,}")
    print(f"  Total features      : {df_features.shape[1]}")
    print(f"  Train set           : {len(train_df):,} rows")
    print(f"  Val set             : {len(val_df):,} rows")
    print(f"  Test set            : {len(test_df):,} rows")
    print(f"  Output file         : {out_path.name}")
    print("═" * 60 + "\n")

    return out_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run weather data preprocessing pipeline.")
    p.add_argument("--input", type=Path, default=None,
                   help="Path to processed parquet file (default: latest in data/processed/)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_preprocessing(args.input)
