"""
Weather Forecasting System — Dataset Module.

Handles:
  • Loading processed parquet data
  • Train / validation / test splitting (temporal)
  • TimeSeriesSplit / Walk-Forward / Rolling / Expanding CV
  • Sequence dataset creation for deep learning (LSTM, TCN, etc.)
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from src.config import (
    PROCESSED_DIR,
    REGRESSION_TARGETS,
    SEQUENCE_LENGTH,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
    cfg,
)
from src.logger import get_logger

log = get_logger("weather.dataset")


# ═══════════════════════════════════════════════════════════════════════════════
#  Data Loading
# ═══════════════════════════════════════════════════════════════════════════════
def load_processed_data(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the latest processed Parquet file."""
    if path is not None:
        return pd.read_parquet(path)

    files = sorted(PROCESSED_DIR.glob("*_processed.parquet"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(
            f"No processed parquet files found in {PROCESSED_DIR}. "
            "Run: python scripts/download_data.py"
        )
    path = files[-1]
    log.info(f"Loading processed data from: {path}")
    df = pd.read_parquet(path)
    log.info(f"Loaded {len(df):,} rows × {df.shape[1]} columns.")
    return df


def load_featured_data(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the feature-engineered parquet file (output of preprocess.py)."""
    if path is not None:
        return pd.read_parquet(path)

    files = sorted(PROCESSED_DIR.glob("*_features.parquet"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(
            f"No feature files found in {PROCESSED_DIR}. "
            "Run: python scripts/preprocess.py"
        )
    path = files[-1]
    log.info(f"Loading feature data from: {path}")
    df = pd.read_parquet(path)
    log.info(f"Loaded {len(df):,} rows × {df.shape[1]} columns.")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  Temporal Train / Val / Test Split
# ═══════════════════════════════════════════════════════════════════════════════
def temporal_split(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split DataFrame chronologically into train / validation / test sets.
    No shuffling — respects temporal ordering to prevent leakage.
    """
    n = len(df)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train = df.iloc[:n_train]
    val = df.iloc[n_train : n_train + n_val]
    test = df.iloc[n_train + n_val :]

    log.info(
        f"Temporal split: train={len(train):,} | val={len(val):,} | test={len(test):,}"
    )
    log.info(
        f"  Train: {train.index[0].date()} → {train.index[-1].date()}"
    )
    log.info(
        f"  Val  : {val.index[0].date()} → {val.index[-1].date()}"
    )
    log.info(
        f"  Test : {test.index[0].date()} → {test.index[-1].date()}"
    )
    return train, val, test


def get_X_y(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: Optional[List[str]] = None,
    horizon: int = 1,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extract feature matrix X and target vector y from a DataFrame.

    Parameters
    ----------
    df           : Feature DataFrame.
    target_col   : Column to predict.
    feature_cols : Columns to use as features. None = all except targets.
    horizon      : Forecast horizon in hours. Shifts target forward.
    """
    if feature_cols is None:
        # Exclude all target columns and forward-shifted targets
        exclude = set(REGRESSION_TARGETS) | {"rain_flag"}
        exclude |= {c for c in df.columns if "_t+" in c}
        feature_cols = [c for c in df.columns if c not in exclude]

    y = df[target_col].shift(-horizon)
    X = df[feature_cols]

    # Drop NaN rows introduced by shift
    mask = y.notna()
    X = X[mask]
    y = y[mask]

    return X, y


# ═══════════════════════════════════════════════════════════════════════════════
#  Cross-Validation Strategies
# ═══════════════════════════════════════════════════════════════════════════════
def time_series_cv_splits(
    X: pd.DataFrame,
    n_splits: int = 5,
) -> TimeSeriesSplit:
    """Return a scikit-learn TimeSeriesSplit object."""
    return TimeSeriesSplit(n_splits=n_splits, gap=24)  # 24h gap to prevent leakage


def walk_forward_splits(
    df: pd.DataFrame,
    train_size: int = 24 * 365 * 2,  # 2 years
    test_size: int = 24 * 30,         # 1 month
    step_size: int = 24 * 7,          # 1 week step
) -> Generator[Tuple[pd.DataFrame, pd.DataFrame], None, None]:
    """
    Walk-forward expanding window validation.

    Yields (train_df, test_df) pairs, expanding train window.
    """
    n = len(df)
    start = 0
    while start + train_size + test_size <= n:
        train = df.iloc[start : start + train_size]
        test = df.iloc[start + train_size : start + train_size + test_size]
        yield train, test
        start += step_size


def rolling_window_splits(
    df: pd.DataFrame,
    train_size: int = 24 * 365,  # 1 year fixed window
    test_size: int = 24 * 30,    # 1 month
    step_size: int = 24 * 7,
) -> Generator[Tuple[pd.DataFrame, pd.DataFrame], None, None]:
    """
    Rolling window validation — fixed-size training window slides forward.

    Yields (train_df, test_df) pairs.
    """
    n = len(df)
    start = 0
    while start + train_size + test_size <= n:
        train = df.iloc[start : start + train_size]
        test = df.iloc[start + train_size : start + train_size + test_size]
        yield train, test
        start += step_size


# ═══════════════════════════════════════════════════════════════════════════════
#  PyTorch Sequence Dataset
# ═══════════════════════════════════════════════════════════════════════════════
if TORCH_AVAILABLE:
    class WeatherSequenceDataset(Dataset):
        """
        PyTorch Dataset for sequence-based models (LSTM, GRU, TCN, Transformers).

        Parameters
        ----------
        X           : Feature array [N, D].
        y           : Target array [N].
        seq_len     : Number of historical steps in each input sequence.
        horizon     : Forecast horizon (already embedded in y via shift).
        """

        def __init__(
            self,
            X: np.ndarray,
            y: np.ndarray,
            seq_len: int = SEQUENCE_LENGTH,
            horizon: int = 1,
        ) -> None:
            self.X = torch.tensor(X, dtype=torch.float32)
            self.y = torch.tensor(y, dtype=torch.float32)
            self.seq_len = seq_len
            self.horizon = horizon

        def __len__(self) -> int:
            return len(self.X) - self.seq_len

        def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
            x_seq = self.X[idx : idx + self.seq_len]          # [seq_len, D]
            y_val = self.y[idx + self.seq_len]                 # scalar
            return x_seq, y_val

        @staticmethod
        def build_loaders(
            X_train: np.ndarray,
            y_train: np.ndarray,
            X_val: np.ndarray,
            y_val: np.ndarray,
            X_test: np.ndarray,
            y_test: np.ndarray,
            seq_len: int = SEQUENCE_LENGTH,
            batch_size: int = 64,
            num_workers: int = 0,
        ) -> Tuple["DataLoader", "DataLoader", "DataLoader"]:
            train_ds = WeatherSequenceDataset(X_train, y_train, seq_len)
            val_ds = WeatherSequenceDataset(X_val, y_val, seq_len)
            test_ds = WeatherSequenceDataset(X_test, y_test, seq_len)

            train_loader = DataLoader(
                train_ds, batch_size=batch_size, shuffle=False,
                num_workers=num_workers, pin_memory=True
            )
            val_loader = DataLoader(
                val_ds, batch_size=batch_size, shuffle=False,
                num_workers=num_workers
            )
            test_loader = DataLoader(
                test_ds, batch_size=batch_size, shuffle=False,
                num_workers=num_workers
            )
            return train_loader, val_loader, test_loader


# ═══════════════════════════════════════════════════════════════════════════════
#  Artifact Persistence
# ═══════════════════════════════════════════════════════════════════════════════
def save_split_metadata(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    out_dir: Path = PROCESSED_DIR,
) -> None:
    """Save index boundaries so forecast.py can reproduce the exact splits."""
    meta = {
        "train": {"start": str(train.index[0]), "end": str(train.index[-1]), "n": len(train)},
        "val": {"start": str(val.index[0]), "end": str(val.index[-1]), "n": len(val)},
        "test": {"start": str(test.index[0]), "end": str(test.index[-1]), "n": len(test)},
    }
    import json
    p = out_dir / "split_metadata.json"
    with open(p, "w") as fh:
        json.dump(meta, fh, indent=2)
    log.info(f"Split metadata saved → {p}")
