"""
Weather Forecasting System — Feature Engineering Module.

Creates 100+ features from raw meteorological data including:
  • Cyclical time encodings
  • Rolling statistics
  • Lag features
  • Derived meteorological quantities
  • Interaction terms
  • Anomaly flags
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

from src.config import (
    CYCLICAL_FEATURES,
    INTERACTION_PAIRS,
    LAG_PERIODS,
    ROLLING_WINDOWS,
    cfg,
)
from src.logger import get_logger

warnings.filterwarnings("ignore")
log = get_logger("weather.features")


# ═══════════════════════════════════════════════════════════════════════════════
#  Meteorological Derivations
# ═══════════════════════════════════════════════════════════════════════════════
def compute_dew_point(temp_c: pd.Series, rh: pd.Series) -> pd.Series:
    """Magnus formula dew point (°C)."""
    a, b = 17.27, 237.7
    alpha = (a * temp_c) / (b + temp_c) + np.log(rh / 100.0)
    return (b * alpha) / (a - alpha)


def compute_heat_index(temp_c: pd.Series, rh: pd.Series) -> pd.Series:
    """Rothfusz heat index (°C). Valid for T > 27°C, RH > 40%."""
    t = temp_c * 9 / 5 + 32  # to Fahrenheit
    hi = (
        -42.379
        + 2.04901523 * t
        + 10.14333127 * rh
        - 0.22475541 * t * rh
        - 6.83783e-3 * t ** 2
        - 5.481717e-2 * rh ** 2
        + 1.22874e-3 * t ** 2 * rh
        + 8.5282e-4 * t * rh ** 2
        - 1.99e-6 * t ** 2 * rh ** 2
    )
    return (hi - 32) * 5 / 9  # back to Celsius


def compute_wind_chill(temp_c: pd.Series, wind_kmh: pd.Series) -> pd.Series:
    """Environment Canada wind-chill index (°C). Valid for T ≤ 10°C, W > 4.8 km/h."""
    wc = (
        13.12
        + 0.6215 * temp_c
        - 11.37 * wind_kmh ** 0.16
        + 0.3965 * temp_c * wind_kmh ** 0.16
    )
    return wc


def compute_vapor_pressure(temp_c: pd.Series, rh: pd.Series) -> pd.Series:
    """Actual vapor pressure (hPa)."""
    e_sat = 6.112 * np.exp(17.67 * temp_c / (temp_c + 243.5))
    return (rh / 100.0) * e_sat


def compute_absolute_humidity(temp_c: pd.Series, rh: pd.Series) -> pd.Series:
    """Absolute humidity (g/m³)."""
    e = compute_vapor_pressure(temp_c, rh)
    return (e * 2165) / (temp_c + 273.15)


def wind_u_component(wspd: pd.Series, wdir_deg: pd.Series) -> pd.Series:
    """Eastward (U) wind component."""
    wdir_rad = np.deg2rad(wdir_deg)
    return -wspd * np.sin(wdir_rad)


def wind_v_component(wspd: pd.Series, wdir_deg: pd.Series) -> pd.Series:
    """Northward (V) wind component."""
    wdir_rad = np.deg2rad(wdir_deg)
    return -wspd * np.cos(wdir_rad)


# ═══════════════════════════════════════════════════════════════════════════════
#  Feature Engineering Pipeline
# ═══════════════════════════════════════════════════════════════════════════════
class WeatherFeatureEngineer:
    """
    Transforms raw weather DataFrame into a rich feature matrix.

    Parameters
    ----------
    lag_periods     : List of lag hours to create.
    rolling_windows : List of rolling-window sizes (hours).
    target_cols     : Columns for which to create lag/rolling features.
    """

    def __init__(
        self,
        lag_periods: List[int] = LAG_PERIODS,
        rolling_windows: List[int] = ROLLING_WINDOWS,
        target_cols: Optional[List[str]] = None,
    ) -> None:
        self.lag_periods = lag_periods
        self.rolling_windows = rolling_windows
        self.target_cols = target_cols or [
            "temperature", "humidity", "pressure", "wind_speed", "precipitation"
        ]
        self._feature_names: List[str] = []

    # ── Time Features ─────────────────────────────────────────────────────────
    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        idx = df.index
        df["hour"] = idx.hour.astype(np.int8)
        df["day_of_week"] = idx.dayofweek.astype(np.int8)
        df["day_of_month"] = idx.day.astype(np.int8)
        df["day_of_year"] = idx.dayofyear.astype(np.int16)
        df["week_of_year"] = idx.isocalendar().week.astype(np.int8)
        df["month"] = idx.month.astype(np.int8)
        df["quarter"] = idx.quarter.astype(np.int8)
        df["year"] = idx.year.astype(np.int16)
        df["is_weekend"] = (idx.dayofweek >= 5).astype(np.int8)
        df["is_night"] = ((idx.hour < 6) | (idx.hour >= 20)).astype(np.int8)

        # Season (meteorological, Northern Hemisphere)
        month = idx.month
        season_map = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1,
                      6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
        df["season"] = month.map(season_map).astype(np.int8)

        return df

    # ── Cyclical Encoding ─────────────────────────────────────────────────────
    def _add_cyclical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        for col, period in CYCLICAL_FEATURES.items():
            if col in df.columns:
                df[f"sin_{col}"] = np.sin(2 * np.pi * df[col] / period)
                df[f"cos_{col}"] = np.cos(2 * np.pi * df[col] / period)
        # Also encode day_of_year
        df["sin_doy"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
        df["cos_doy"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)
        return df

    # ── Lag Features ─────────────────────────────────────────────────────────
    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in self.target_cols:
            if col not in df.columns:
                continue
            for lag in self.lag_periods:
                df[f"{col}_lag_{lag}h"] = df[col].shift(lag)
        return df

    # ── Rolling Statistics ────────────────────────────────────────────────────
    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in self.target_cols:
            if col not in df.columns:
                continue
            for win in self.rolling_windows:
                df[f"{col}_roll_mean_{win}h"] = (
                    df[col].shift(1).rolling(win, min_periods=win // 2).mean()
                )
                df[f"{col}_roll_std_{win}h"] = (
                    df[col].shift(1).rolling(win, min_periods=win // 2).std()
                )
                df[f"{col}_roll_min_{win}h"] = (
                    df[col].shift(1).rolling(win, min_periods=win // 2).min()
                )
                df[f"{col}_roll_max_{win}h"] = (
                    df[col].shift(1).rolling(win, min_periods=win // 2).max()
                )
        return df

    # ── Daily / Weekly Averages ───────────────────────────────────────────────
    def _add_temporal_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in ["temperature", "humidity"]:
            if col not in df.columns:
                continue
            df[f"{col}_daily_mean"] = (
                df[col].shift(1).rolling(24, min_periods=12).mean()
            )
            df[f"{col}_weekly_mean"] = (
                df[col].shift(1).rolling(168, min_periods=84).mean()
            )
            df[f"{col}_monthly_mean"] = (
                df[col].shift(1).rolling(720, min_periods=360).mean()
            )
        return df

    # ── Meteorological Derived Features ───────────────────────────────────────
    def _add_meteorological_features(self, df: pd.DataFrame) -> pd.DataFrame:
        t = df.get("temperature")
        rh = df.get("humidity")
        wspd = df.get("wind_speed")
        wdir = df.get("wind_direction")
        p = df.get("precipitation")

        if t is not None and rh is not None:
            rh_safe = rh.clip(1, 100)
            df["dew_point"] = compute_dew_point(t, rh_safe)
            df["vapor_pressure"] = compute_vapor_pressure(t, rh_safe)
            df["abs_humidity"] = compute_absolute_humidity(t, rh_safe)
            # Heat index (only meaningful in hot/humid conditions)
            df["heat_index"] = compute_heat_index(t, rh_safe)

        if t is not None and wspd is not None:
            wspd_safe = wspd.clip(4.8, None)
            t_mask = t <= 10
            df["wind_chill"] = compute_wind_chill(t.where(t_mask, 0), wspd_safe)
            df["wind_chill"] = df["wind_chill"].where(t_mask, np.nan)

        if t is not None:
            df["temp_range_24h"] = (
                df["temperature"].shift(1).rolling(24, min_periods=12).max()
                - df["temperature"].shift(1).rolling(24, min_periods=12).min()
            )

        if wspd is not None and wdir is not None:
            df["wind_u"] = wind_u_component(wspd, wdir)
            df["wind_v"] = wind_v_component(wspd, wdir)
            # Cyclical wind direction
            df["sin_wdir"] = np.sin(np.deg2rad(wdir))
            df["cos_wdir"] = np.cos(np.deg2rad(wdir))

        if p is not None:
            df["cumprcp_6h"] = p.shift(1).rolling(6, min_periods=1).sum()
            df["cumprcp_24h"] = p.shift(1).rolling(24, min_periods=1).sum()
            df["cumprcp_48h"] = p.shift(1).rolling(48, min_periods=1).sum()
            df["rain_streak"] = (
                (p.shift(1) > 0.1)
                .groupby((p.shift(1) <= 0.1).cumsum())
                .cumcount()
            )

        return df

    # ── Interaction Features ──────────────────────────────────────────────────
    def _add_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        for col_a, col_b in INTERACTION_PAIRS:
            if col_a in df.columns and col_b in df.columns:
                df[f"{col_a}_x_{col_b}"] = df[col_a] * df[col_b]
                df[f"{col_a}_div_{col_b}"] = df[col_a] / (df[col_b].replace(0, np.nan) + 1e-9)
        return df

    # ── Pressure Tendency ─────────────────────────────────────────────────────
    def _add_pressure_tendency(self, df: pd.DataFrame) -> pd.DataFrame:
        if "pressure" not in df.columns:
            return df
        df["pressure_tendency_1h"] = df["pressure"].diff(1)
        df["pressure_tendency_3h"] = df["pressure"].diff(3)
        df["pressure_tendency_6h"] = df["pressure"].diff(6)
        df["pressure_tendency_24h"] = df["pressure"].diff(24)
        return df

    # ── Anomaly Flags ─────────────────────────────────────────────────────────
    def _add_anomaly_flags(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in self.target_cols:
            if col not in df.columns:
                continue
            roll_mean = df[col].shift(1).rolling(24 * 30, min_periods=24).mean()
            roll_std = df[col].shift(1).rolling(24 * 30, min_periods=24).std()
            z = (df[col] - roll_mean) / (roll_std + 1e-9)
            df[f"{col}_zscore"] = z
            df[f"{col}_is_anomaly"] = (np.abs(z) > 3.5).astype(np.int8)
        return df

    # ── Extreme Event Indicators ──────────────────────────────────────────────
    def _add_extreme_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        if "temperature" in df.columns:
            df["extreme_heat"] = (df["temperature"] > 40).astype(np.int8)
            df["extreme_cold"] = (df["temperature"] < -20).astype(np.int8)
        if "wind_speed" in df.columns:
            df["gale_force"] = (df["wind_speed"] > 62).astype(np.int8)
        if "precipitation" in df.columns:
            df["heavy_rain"] = (df["precipitation"] > 20).astype(np.int8)
        return df

    # ── Main Transform ────────────────────────────────────────────────────────
    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature engineering steps to the input DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Raw processed weather data with DatetimeIndex.

        Returns
        -------
        pd.DataFrame
            Feature-enriched DataFrame.
        """
        log.info(f"Starting feature engineering. Input shape: {df.shape}")
        df = df.copy()

        df = self._add_time_features(df)
        df = self._add_cyclical_features(df)
        df = self._add_meteorological_features(df)
        df = self._add_lag_features(df)
        df = self._add_rolling_features(df)
        df = self._add_temporal_averages(df)
        df = self._add_interaction_features(df)
        df = self._add_pressure_tendency(df)
        df = self._add_anomaly_flags(df)
        df = self._add_extreme_indicators(df)

        # Drop rows where all targets are NaN (edge of series)
        min_lag = max(self.lag_periods) if self.lag_periods else 0
        min_roll = max(self.rolling_windows) if self.rolling_windows else 0
        cutoff = max(min_lag, min_roll)
        df = df.iloc[cutoff:]

        self._feature_names = list(df.columns)
        log.info(f"Feature engineering complete. Output shape: {df.shape}")
        log.info(f"Total features: {len(self._feature_names)}")
        return df

    @property
    def feature_names(self) -> List[str]:
        return self._feature_names


# ═══════════════════════════════════════════════════════════════════════════════
#  Target Encoding Helper
# ═══════════════════════════════════════════════════════════════════════════════
def create_forecast_targets(
    df: pd.DataFrame,
    target_col: str,
    horizons: List[int],
) -> pd.DataFrame:
    """
    Create multiple ahead-looking targets for multi-step forecasting.

    Parameters
    ----------
    df         : Feature DataFrame.
    target_col : Column to forecast.
    horizons   : List of future hours to predict.

    Returns
    -------
    DataFrame with target columns appended: `{target_col}_t+{h}`.
    """
    df = df.copy()
    for h in horizons:
        df[f"{target_col}_t+{h}"] = df[target_col].shift(-h)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  Scaler Utilities
# ═══════════════════════════════════════════════════════════════════════════════
def get_feature_scaler(method: str = "standard") -> StandardScaler | MinMaxScaler:
    if method == "standard":
        return StandardScaler()
    elif method == "minmax":
        return MinMaxScaler(feature_range=(-1, 1))
    else:
        raise ValueError(f"Unknown scaler: {method!r}")


def scale_features(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    method: str = "standard",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler | MinMaxScaler]:
    scaler = get_feature_scaler(method)
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    return X_train_s, X_val_s, X_test_s, scaler
