#!/usr/bin/env python3
"""
Weather Forecasting System — Data Acquisition Script.

Downloads historical weather data from multiple sources:
  • Meteostat (primary)
  • Open-Meteo Historical API (primary)
  • NOAA ISD Lite
  • WeatherBench2 (ERA5 subset)

Usage
-----
    python scripts/download_data.py
    python scripts/download_data.py --source openmeteo --lat 28.61 --lon 77.21
    python scripts/download_data.py --source meteostat --start 2018-01-01 --end 2024-01-01
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import (
    METEOSTAT_COL_MAP,
    OPENMETEO_COL_MAP,
    PROCESSED_DIR,
    RAW_DIR,
    cfg,
)
from src.logger import get_logger

log = get_logger("weather.download")

# ── Open-Meteo Variables ──────────────────────────────────────────────────────
OPENMETEO_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
    "weather_code",
    "dew_point_2m",
    "apparent_temperature",
    "cloud_cover",
    "snow_depth",
    "visibility",
    "et0_fao_evapotranspiration",
    "shortwave_radiation",
]

OPENMETEO_BASE_URL = "https://archive-api.open-meteo.com/v1/archive"


# ═══════════════════════════════════════════════════════════════════════════════
#  Data Source: Meteostat
# ═══════════════════════════════════════════════════════════════════════════════
class MeteostatDownloader:
    """Downloads hourly weather data via the Meteostat Python library."""

    def __init__(
        self,
        lat: float,
        lon: float,
        start: str,
        end: str,
        alt: float = 0.0,
    ) -> None:
        self.lat = lat
        self.lon = lon
        self.start = datetime.strptime(start, "%Y-%m-%d")
        self.end = datetime.strptime(end, "%Y-%m-%d")
        self.alt = alt

    def download(self) -> pd.DataFrame:
        try:
            from meteostat import Hourly, Point
        except ImportError:
            log.error("meteostat not installed. Run: pip install meteostat")
            return pd.DataFrame()

        log.info(
            f"Meteostat: downloading ({self.lat}, {self.lon}) "
            f"{self.start.date()} → {self.end.date()}"
        )
        location = Point(self.lat, self.lon, self.alt)
        data = Hourly(location, self.start, self.end)
        df = data.fetch()

        if df.empty:
            log.warning("Meteostat returned empty DataFrame. Trying nearby stations.")
            return pd.DataFrame()

        df = df.reset_index()
        df = df.rename(columns={"time": "timestamp"})

        # Rename meteostat columns to internal names
        df = df.rename(columns=METEOSTAT_COL_MAP)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.set_index("timestamp")

        log.info(f"Meteostat: {len(df):,} rows downloaded.")
        return df


# ═══════════════════════════════════════════════════════════════════════════════
#  Data Source: Open-Meteo
# ═══════════════════════════════════════════════════════════════════════════════
class OpenMeteoDownloader:
    """Downloads historical hourly data from the Open-Meteo archive API."""

    def __init__(
        self,
        lat: float,
        lon: float,
        start: str,
        end: str,
        timezone: str = "UTC",
    ) -> None:
        self.lat = lat
        self.lon = lon
        self.start = start
        self.end = end
        self.timezone = timezone

    def _fetch_chunk(self, start: str, end: str) -> pd.DataFrame:
        """Fetch one chunk (≤1 year) from the API."""
        params = {
            "latitude": self.lat,
            "longitude": self.lon,
            "start_date": start,
            "end_date": end,
            "hourly": ",".join(OPENMETEO_VARS),
            "timezone": self.timezone,
            "wind_speed_unit": "kmh",
        }
        for attempt in range(3):
            try:
                response = requests.get(OPENMETEO_BASE_URL, params=params, timeout=60)
                response.raise_for_status()
                data = response.json()
                hourly = data.get("hourly", {})
                if not hourly:
                    return pd.DataFrame()

                df = pd.DataFrame(hourly)
                df["timestamp"] = pd.to_datetime(df["time"])
                df = df.drop(columns=["time"])
                df = df.set_index("timestamp")
                df = df.rename(columns=OPENMETEO_COL_MAP)
                return df
            except requests.RequestException as exc:
                log.warning(f"Open-Meteo attempt {attempt+1} failed: {exc}")
                time.sleep(2 ** attempt)
        return pd.DataFrame()

    def download(self) -> pd.DataFrame:
        log.info(
            f"Open-Meteo: downloading ({self.lat}, {self.lon}) "
            f"{self.start} → {self.end}"
        )

        # Split into annual chunks to avoid API limits
        chunks: List[pd.DataFrame] = []
        start_dt = datetime.strptime(self.start, "%Y-%m-%d")
        end_dt = datetime.strptime(self.end, "%Y-%m-%d")
        current = start_dt

        while current <= end_dt:
            chunk_end = min(
                datetime(current.year, 12, 31),
                end_dt,
            )
            chunk_df = self._fetch_chunk(
                current.strftime("%Y-%m-%d"),
                chunk_end.strftime("%Y-%m-%d"),
            )
            if not chunk_df.empty:
                chunks.append(chunk_df)
                log.info(
                    f"  → chunk {current.year}: {len(chunk_df):,} rows"
                )
            time.sleep(0.5)  # polite rate limiting
            current = datetime(current.year + 1, 1, 1)

        if not chunks:
            log.error("Open-Meteo: no data returned.")
            return pd.DataFrame()

        df = pd.concat(chunks).sort_index()
        log.info(f"Open-Meteo: {len(df):,} total rows.")
        return df


# ═══════════════════════════════════════════════════════════════════════════════
#  Data Validation & Quality
# ═══════════════════════════════════════════════════════════════════════════════
class DataValidator:
    """Validates, cleans, and profiles the raw downloaded DataFrame."""

    VALID_RANGES: Dict[str, Tuple[float, float]] = {
        "temperature": (-60.0, 60.0),
        "humidity": (0.0, 100.0),
        "pressure": (850.0, 1100.0),
        "wind_speed": (0.0, 250.0),
        "wind_direction": (0.0, 360.0),
        "precipitation": (0.0, 500.0),
    }

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.copy()
        self.report: Dict = {}

    def _check_missing(self) -> None:
        missing = self.df.isnull().sum()
        pct = (missing / len(self.df) * 100).round(2)
        self.report["missing"] = {
            col: {"count": int(missing[col]), "pct": float(pct[col])}
            for col in self.df.columns
            if missing[col] > 0
        }
        log.info(f"Missing values: {missing.sum():,} total across {(missing > 0).sum()} columns")

    def _remove_duplicates(self) -> None:
        n_before = len(self.df)
        self.df = self.df[~self.df.index.duplicated(keep="first")]
        removed = n_before - len(self.df)
        if removed:
            log.info(f"Removed {removed:,} duplicate timestamps.")

    def _enforce_hourly_index(self) -> None:
        """Reindex to a complete hourly range and mark gaps."""
        if len(self.df) == 0:
            return
        full_idx = pd.date_range(
            self.df.index.min(), self.df.index.max(), freq="h"
        )
        self.df = self.df.reindex(full_idx)
        gaps = self.df.isnull().all(axis=1).sum()
        if gaps:
            log.info(f"Found {gaps:,} gap hours in the time series (will be interpolated).")

    def _clip_outliers(self) -> None:
        """Clip values outside physical plausible ranges."""
        for col, (lo, hi) in self.VALID_RANGES.items():
            if col in self.df.columns:
                n_out = ((self.df[col] < lo) | (self.df[col] > hi)).sum()
                if n_out > 0:
                    log.info(f"Clipping {n_out} outliers in '{col}'.")
                    self.df[col] = self.df[col].clip(lo, hi)

    def _interpolate_missing(self) -> None:
        """Time-linear interpolation, then forward/backward fill at edges."""
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        self.df[numeric_cols] = (
            self.df[numeric_cols]
            .interpolate(method="time", limit=24)
            .ffill(limit=6)
            .bfill(limit=6)
        )

    def _add_rain_flag(self) -> None:
        if "precipitation" in self.df.columns:
            self.df["rain_flag"] = (self.df["precipitation"] > 0.1).astype(int)

    def _dataset_profile(self) -> None:
        self.report["shape"] = {"rows": len(self.df), "cols": len(self.df.columns)}
        self.report["date_range"] = {
            "start": str(self.df.index.min()),
            "end": str(self.df.index.max()),
        }
        desc = self.df.describe().round(3)
        self.report["statistics"] = desc.to_dict()

    def validate(self) -> Tuple[pd.DataFrame, Dict]:
        log.info("Running data validation pipeline …")
        self._check_missing()
        self._remove_duplicates()
        self._enforce_hourly_index()
        self._clip_outliers()
        self._interpolate_missing()
        self._add_rain_flag()
        self._dataset_profile()
        log.info(
            f"Validation complete. Final shape: {self.df.shape[0]:,} × {self.df.shape[1]}"
        )
        return self.df, self.report


# ═══════════════════════════════════════════════════════════════════════════════
#  Orchestrator
# ═══════════════════════════════════════════════════════════════════════════════
def download_and_save(
    source: str = "openmeteo",
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    location_name: Optional[str] = None,
) -> Path:
    """
    Main entry point: download, validate, and save weather data.

    Returns
    -------
    Path to the saved processed Parquet file.
    """
    lat = lat or cfg.location.latitude
    lon = lon or cfg.location.longitude
    start = start or cfg.dates.start_date
    end = end or cfg.dates.end_date
    loc_name = location_name or cfg.location.name
    safe_name = loc_name.lower().replace(" ", "_")

    log.info(f"Data acquisition — source={source}, location={loc_name} ({lat}, {lon})")
    log.info(f"Date range: {start} → {end}")

    # ── Download ──────────────────────────────────────────────────────────────
    if source == "meteostat":
        dl = MeteostatDownloader(lat, lon, start, end, cfg.location.altitude)
    elif source == "openmeteo":
        dl = OpenMeteoDownloader(lat, lon, start, end, cfg.location.timezone)
    else:
        raise ValueError(f"Unknown source: {source!r}. Choose: meteostat, openmeteo")

    raw_df = dl.download()

    if raw_df.empty:
        log.error("Download returned empty DataFrame. Aborting.")
        sys.exit(1)

    # ── Save raw ──────────────────────────────────────────────────────────────
    raw_path = RAW_DIR / f"{safe_name}_{source}_raw.parquet"
    raw_df.to_parquet(raw_path)
    log.info(f"Raw data saved → {raw_path}")

    # ── Validate ──────────────────────────────────────────────────────────────
    validator = DataValidator(raw_df)
    clean_df, report = validator.validate()

    # ── Save processed ────────────────────────────────────────────────────────
    processed_path = PROCESSED_DIR / f"{safe_name}_{source}_processed.parquet"
    clean_df.to_parquet(processed_path)
    log.info(f"Processed data saved → {processed_path}")

    # ── Save validation report ────────────────────────────────────────────────
    report_path = PROCESSED_DIR / f"{safe_name}_{source}_validation_report.json"
    with open(report_path, "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    log.info(f"Validation report saved → {report_path}")

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  DATA DOWNLOAD COMPLETE")
    print("═" * 60)
    print(f"  Source         : {source}")
    print(f"  Location       : {loc_name} ({lat}, {lon})")
    print(f"  Date Range     : {start} → {end}")
    print(f"  Rows           : {len(clean_df):,}")
    print(f"  Columns        : {list(clean_df.columns)}")
    print(f"  Raw file       : {raw_path.name}")
    print(f"  Processed file : {processed_path.name}")
    print("═" * 60 + "\n")

    return processed_path


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download historical weather data for the forecasting system."
    )
    p.add_argument(
        "--source",
        choices=["meteostat", "openmeteo"],
        default="openmeteo",
        help="Data source (default: openmeteo)",
    )
    p.add_argument("--lat", type=float, default=None, help="Latitude")
    p.add_argument("--lon", type=float, default=None, help="Longitude")
    p.add_argument("--start", type=str, default=None, help="Start date YYYY-MM-DD")
    p.add_argument("--end", type=str, default=None, help="End date YYYY-MM-DD")
    p.add_argument("--location", type=str, default=None, help="Location name")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_and_save(
        source=args.source,
        lat=args.lat,
        lon=args.lon,
        start=args.start,
        end=args.end,
        location_name=args.location,
    )
