"""
Transformer-based Models for Weather Forecasting.

  19. Temporal Fusion Transformer (TFT) — via pytorch-forecasting
  20. Informer — sparse-attention long-sequence transformer
  21. Autoformer — auto-correlation mechanism

These use the NeuralForecast library where available as it provides
production-ready implementations with a unified API.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import MODELS_DIR, SEQUENCE_LENGTH
from src.logger import get_logger

warnings.filterwarnings("ignore")
log = get_logger("weather.models.transformer")


# ═══════════════════════════════════════════════════════════════════════════════
#  Helper: Convert pandas series to NeuralForecast long format
# ═══════════════════════════════════════════════════════════════════════════════
def _to_nixtla_df(
    series: pd.Series,
    unique_id: str = "weather",
) -> pd.DataFrame:
    """Convert a DatetimeIndex series to the NeuralForecast long format."""
    df = pd.DataFrame({
        "unique_id": unique_id,
        "ds": series.index,
        "y": series.values,
    })
    return df


# ═══════════════════════════════════════════════════════════════════════════════
#  Temporal Fusion Transformer
# ═══════════════════════════════════════════════════════════════════════════════
class TFTModel:
    """
    Temporal Fusion Transformer (Lim et al., 2021).
    Uses pytorch-forecasting's implementation.
    """

    name = "TemporalFusionTransformer"

    def __init__(
        self,
        context_length: int = SEQUENCE_LENGTH,
        prediction_length: int = 24,
        hidden_size: int = 64,
        lstm_layers: int = 2,
        num_attention_heads: int = 4,
        dropout: float = 0.1,
        max_epochs: int = 30,
        lr: float = 3e-3,
        batch_size: int = 64,
    ) -> None:
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.hidden_size = hidden_size
        self.lstm_layers = lstm_layers
        self.num_attention_heads = num_attention_heads
        self.dropout = dropout
        self.max_epochs = max_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.model: Any = None

    def fit(self, y_train: pd.Series, X_train: Optional[pd.DataFrame] = None) -> "TFTModel":
        try:
            from neuralforecast import NeuralForecast
            from neuralforecast.models import TFT
        except ImportError:
            log.error("neuralforecast not installed: pip install neuralforecast")
            return self

        log.info("Fitting Temporal Fusion Transformer …")
        df = _to_nixtla_df(y_train)

        tft = TFT(
            h=self.prediction_length,
            input_size=self.context_length,
            hidden_size=self.hidden_size,
            n_heads=self.num_attention_heads,
            dropout=self.dropout,
            max_steps=self.max_epochs * max(1, len(y_train) // self.batch_size),
            learning_rate=self.lr,
            batch_size=self.batch_size,
            early_stop_patience_steps=5,
        )
        self.model = NeuralForecast(models=[tft], freq="h")
        self.model.fit(df=df)
        log.info("TFT fitted.")
        return self

    def predict(self, n_steps: int) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() first.")
        forecast_df = self.model.predict()
        col = [c for c in forecast_df.columns if c not in ("unique_id", "ds")][0]
        return forecast_df[col].values[:n_steps]

    def save(self, dir: Path = MODELS_DIR) -> Path:
        import pickle
        path = dir / "tft.pkl"
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        return path


# ═══════════════════════════════════════════════════════════════════════════════
#  Informer
# ═══════════════════════════════════════════════════════════════════════════════
class InformerModel:
    """
    Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting.
    Uses ProbSparse self-attention for O(L log L) complexity.
    """

    name = "Informer"

    def __init__(
        self,
        context_length: int = SEQUENCE_LENGTH,
        prediction_length: int = 24,
        hidden_size: int = 64,
        n_heads: int = 4,
        dropout: float = 0.1,
        max_epochs: int = 30,
        lr: float = 1e-3,
        batch_size: int = 64,
    ) -> None:
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.dropout = dropout
        self.max_epochs = max_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.model: Any = None

    def fit(self, y_train: pd.Series) -> "InformerModel":
        try:
            from neuralforecast import NeuralForecast
            from neuralforecast.models import Informer
        except ImportError:
            log.error("neuralforecast not installed: pip install neuralforecast")
            return self

        log.info("Fitting Informer …")
        df = _to_nixtla_df(y_train)

        informer = Informer(
            h=self.prediction_length,
            input_size=self.context_length,
            hidden_size=self.hidden_size,
            n_head=self.n_heads,
            dropout_prob=self.dropout,
            max_steps=self.max_epochs * max(1, len(y_train) // self.batch_size),
            learning_rate=self.lr,
            batch_size=self.batch_size,
        )
        self.model = NeuralForecast(models=[informer], freq="h")
        self.model.fit(df=df)
        log.info("Informer fitted.")
        return self

    def predict(self, n_steps: int) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() first.")
        forecast_df = self.model.predict()
        col = [c for c in forecast_df.columns if c not in ("unique_id", "ds")][0]
        return forecast_df[col].values[:n_steps]

    def save(self, dir: Path = MODELS_DIR) -> Path:
        import pickle
        path = dir / "informer.pkl"
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        return path


# ═══════════════════════════════════════════════════════════════════════════════
#  Autoformer
# ═══════════════════════════════════════════════════════════════════════════════
class AutoformerModel:
    """
    Autoformer: Decomposition Transformers with Auto-Correlation.
    Decomposes series into trend + seasonality components.
    """

    name = "Autoformer"

    def __init__(
        self,
        context_length: int = SEQUENCE_LENGTH,
        prediction_length: int = 24,
        hidden_size: int = 64,
        n_heads: int = 4,
        dropout: float = 0.1,
        max_epochs: int = 30,
        lr: float = 1e-3,
        batch_size: int = 64,
    ) -> None:
        self.context_length = context_length
        self.prediction_length = prediction_length
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.dropout = dropout
        self.max_epochs = max_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.model: Any = None

    def fit(self, y_train: pd.Series) -> "AutoformerModel":
        try:
            from neuralforecast import NeuralForecast
            from neuralforecast.models import Autoformer
        except ImportError:
            log.error("neuralforecast not installed: pip install neuralforecast")
            return self

        log.info("Fitting Autoformer …")
        df = _to_nixtla_df(y_train)

        autoformer = Autoformer(
            h=self.prediction_length,
            input_size=self.context_length,
            hidden_size=self.hidden_size,
            n_head=self.n_heads,
            dropout=self.dropout,
            max_steps=self.max_epochs * max(1, len(y_train) // self.batch_size),
            learning_rate=self.lr,
            batch_size=self.batch_size,
        )
        self.model = NeuralForecast(models=[autoformer], freq="h")
        self.model.fit(df=df)
        log.info("Autoformer fitted.")
        return self

    def predict(self, n_steps: int) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Call fit() first.")
        forecast_df = self.model.predict()
        col = [c for c in forecast_df.columns if c not in ("unique_id", "ds")][0]
        return forecast_df[col].values[:n_steps]

    def save(self, dir: Path = MODELS_DIR) -> Path:
        import pickle
        path = dir / "autoformer.pkl"
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        return path
