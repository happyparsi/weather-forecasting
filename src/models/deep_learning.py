"""
Deep Learning Models for Weather Forecasting.

  14. LSTM
  15. GRU
  16. BiLSTM
  17. CNN-LSTM
  18. Temporal Convolution Network (TCN)

All models use PyTorch + PyTorch Lightning for training loop management.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import pytorch_lightning as pl
    from torch.optim import Adam
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from src.config import (
    DL_BATCH_SIZE,
    DL_LEARNING_RATE,
    DL_MAX_EPOCHS,
    DL_PATIENCE,
    DL_WEIGHT_DECAY,
    MODELS_DIR,
    SEQUENCE_LENGTH,
)
from src.logger import get_logger

log = get_logger("weather.models.dl")


# ═══════════════════════════════════════════════════════════════════════════════
#  Base Lightning Module
# ═══════════════════════════════════════════════════════════════════════════════
if TORCH_AVAILABLE:
    class BaseLightningModule(pl.LightningModule):
        """Shared training loop for all DL architectures."""

        def __init__(self, lr: float = DL_LEARNING_RATE, weight_decay: float = DL_WEIGHT_DECAY) -> None:
            super().__init__()
            self.lr = lr
            self.weight_decay = weight_decay
            self.train_losses: List[float] = []
            self.val_losses: List[float] = []

        def training_step(self, batch, batch_idx) -> torch.Tensor:
            x, y = batch
            preds = self(x).squeeze(-1)
            loss = F.mse_loss(preds, y)
            self.log("train_loss", loss, prog_bar=True)
            return loss

        def validation_step(self, batch, batch_idx) -> None:
            x, y = batch
            preds = self(x).squeeze(-1)
            loss = F.mse_loss(preds, y)
            mae = F.l1_loss(preds, y)
            self.log("val_loss", loss, prog_bar=True)
            self.log("val_mae", mae)

        def configure_optimizers(self):
            opt = Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            scheduler = ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5)
            return {
                "optimizer": opt,
                "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"},
            }

    # ═══════════════════════════════════════════════════════════════════════════
    #  LSTM
    # ═══════════════════════════════════════════════════════════════════════════
    class LSTMNetwork(BaseLightningModule):
        name = "LSTM"

        def __init__(
            self,
            input_size: int,
            hidden_size: int = 128,
            num_layers: int = 2,
            dropout: float = 0.2,
            lr: float = DL_LEARNING_RATE,
            weight_decay: float = DL_WEIGHT_DECAY,
        ) -> None:
            super().__init__(lr, weight_decay)
            self.save_hyperparameters()
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True,
            )
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Sequential(
                nn.Linear(hidden_size, 64),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(64, 1),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            out, (h_n, c_n) = self.lstm(x)
            out = self.dropout(out[:, -1, :])  # last timestep
            return self.fc(out)

    # ═══════════════════════════════════════════════════════════════════════════
    #  GRU
    # ═══════════════════════════════════════════════════════════════════════════
    class GRUNetwork(BaseLightningModule):
        name = "GRU"

        def __init__(
            self,
            input_size: int,
            hidden_size: int = 128,
            num_layers: int = 2,
            dropout: float = 0.2,
            lr: float = DL_LEARNING_RATE,
            weight_decay: float = DL_WEIGHT_DECAY,
        ) -> None:
            super().__init__(lr, weight_decay)
            self.save_hyperparameters()
            self.gru = nn.GRU(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True,
            )
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Sequential(
                nn.Linear(hidden_size, 64),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(64, 1),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            out, h_n = self.gru(x)
            out = self.dropout(out[:, -1, :])
            return self.fc(out)

    # ═══════════════════════════════════════════════════════════════════════════
    #  BiLSTM
    # ═══════════════════════════════════════════════════════════════════════════
    class BiLSTMNetwork(BaseLightningModule):
        name = "BiLSTM"

        def __init__(
            self,
            input_size: int,
            hidden_size: int = 128,
            num_layers: int = 2,
            dropout: float = 0.2,
            lr: float = DL_LEARNING_RATE,
            weight_decay: float = DL_WEIGHT_DECAY,
        ) -> None:
            super().__init__(lr, weight_decay)
            self.save_hyperparameters()
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True,
                bidirectional=True,
            )
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Sequential(
                nn.Linear(hidden_size * 2, 64),
                nn.ReLU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(64, 1),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            out, _ = self.lstm(x)
            out = self.dropout(out[:, -1, :])
            return self.fc(out)

    # ═══════════════════════════════════════════════════════════════════════════
    #  CNN-LSTM
    # ═══════════════════════════════════════════════════════════════════════════
    class CNNLSTMNetwork(BaseLightningModule):
        name = "CNN-LSTM"

        def __init__(
            self,
            input_size: int,
            cnn_channels: int = 64,
            kernel_size: int = 3,
            hidden_size: int = 128,
            num_layers: int = 2,
            dropout: float = 0.2,
            lr: float = DL_LEARNING_RATE,
            weight_decay: float = DL_WEIGHT_DECAY,
        ) -> None:
            super().__init__(lr, weight_decay)
            self.save_hyperparameters()

            self.conv1 = nn.Conv1d(input_size, cnn_channels, kernel_size, padding=kernel_size // 2)
            self.conv2 = nn.Conv1d(cnn_channels, cnn_channels * 2, kernel_size, padding=kernel_size // 2)
            self.pool = nn.MaxPool1d(2)
            self.bn1 = nn.BatchNorm1d(cnn_channels)
            self.bn2 = nn.BatchNorm1d(cnn_channels * 2)

            self.lstm = nn.LSTM(
                input_size=cnn_channels * 2,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True,
            )
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Sequential(
                nn.Linear(hidden_size, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            # x: [batch, seq, features] → conv needs [batch, features, seq]
            x = x.permute(0, 2, 1)
            x = F.relu(self.bn1(self.conv1(x)))
            x = F.relu(self.bn2(self.conv2(x)))
            x = x.permute(0, 2, 1)  # back to [batch, seq, channels]
            out, _ = self.lstm(x)
            out = self.dropout(out[:, -1, :])
            return self.fc(out)

    # ═══════════════════════════════════════════════════════════════════════════
    #  Temporal Convolution Network (TCN)
    # ═══════════════════════════════════════════════════════════════════════════
    class _TemporalBlock(nn.Module):
        """Residual dilated causal convolution block."""

        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: int,
            stride: int,
            dilation: int,
            padding: int,
            dropout: float = 0.2,
        ) -> None:
            super().__init__()
            self.conv1 = nn.utils.parametrize.register_parametrization if False else \
                nn.utils.weight_norm(nn.Conv1d(
                    in_channels, out_channels, kernel_size,
                    stride=stride, padding=padding, dilation=dilation,
                ))
            self.conv2 = nn.utils.weight_norm(nn.Conv1d(
                out_channels, out_channels, kernel_size,
                stride=stride, padding=padding, dilation=dilation,
            ))
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(dropout)
            self.downsample = (
                nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
            )
            self.net = nn.Sequential(
                self.conv1, nn.ReLU(), nn.Dropout(dropout),
                self.conv2, nn.ReLU(), nn.Dropout(dropout),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            out = self.net(x)
            # Trim to match input length (causal padding adds extra)
            out = out[:, :, : x.size(2)]
            residual = x if self.downsample is None else self.downsample(x)
            return self.relu(out + residual)

    class TCNNetwork(BaseLightningModule):
        name = "TCN"

        def __init__(
            self,
            input_size: int,
            num_channels: List[int] = None,
            kernel_size: int = 3,
            dropout: float = 0.2,
            lr: float = DL_LEARNING_RATE,
            weight_decay: float = DL_WEIGHT_DECAY,
        ) -> None:
            super().__init__(lr, weight_decay)
            self.save_hyperparameters()
            if num_channels is None:
                num_channels = [64, 128, 128, 64]

            layers = []
            for i, out_ch in enumerate(num_channels):
                in_ch = input_size if i == 0 else num_channels[i - 1]
                dilation = 2 ** i
                padding = (kernel_size - 1) * dilation
                layers.append(_TemporalBlock(in_ch, out_ch, kernel_size, 1, dilation, padding, dropout))

            self.tcn = nn.Sequential(*layers)
            self.fc = nn.Sequential(
                nn.Linear(num_channels[-1], 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            # x: [batch, seq, features] → TCN needs [batch, features, seq]
            x = x.permute(0, 2, 1)
            out = self.tcn(x)
            out = out[:, :, -1]  # last timestep
            return self.fc(out)


# ═══════════════════════════════════════════════════════════════════════════════
#  Sklearn-compatible wrappers
# ═══════════════════════════════════════════════════════════════════════════════
class _DLWrapper:
    """Wraps a Lightning network in a sklearn-style interface."""

    network_cls = None
    name = "DLWrapper"

    def __init__(self, input_size: int = 1, **kwargs) -> None:
        self.input_size = input_size
        self.kwargs = kwargs
        self.network: Optional["BaseLightningModule"] = None
        self.trainer: Optional["pl.Trainer"] = None

    def build_network(self) -> "BaseLightningModule":
        return self.network_cls(input_size=self.input_size, **self.kwargs)

    def fit(
        self,
        train_loader: "torch.utils.data.DataLoader",
        val_loader: "torch.utils.data.DataLoader",
        max_epochs: int = DL_MAX_EPOCHS,
        patience: int = DL_PATIENCE,
        checkpoint_dir: Path = MODELS_DIR,
    ) -> "_DLWrapper":
        if not TORCH_AVAILABLE:
            log.error("PyTorch not available.")
            return self

        self.network = self.build_network()

        callbacks = [
            pl.callbacks.EarlyStopping(
                monitor="val_loss", patience=patience, mode="min"
            ),
            pl.callbacks.ModelCheckpoint(
                dirpath=checkpoint_dir,
                filename=f"{self.name}_best",
                monitor="val_loss",
                mode="min",
                save_top_k=1,
            ),
            pl.callbacks.LearningRateMonitor(logging_interval="epoch"),
        ]

        self.trainer = pl.Trainer(
            max_epochs=max_epochs,
            callbacks=callbacks,
            enable_progress_bar=True,
            enable_model_summary=True,
            log_every_n_steps=10,
            accelerator="auto",
        )
        self.trainer.fit(self.network, train_loader, val_loader)
        log.info(f"{self.name}: training complete.")
        return self

    def predict(self, test_loader: "torch.utils.data.DataLoader") -> np.ndarray:
        if self.network is None:
            raise RuntimeError("Call fit() first.")
        self.network.eval()
        preds = []
        with torch.no_grad():
            for x, _ in test_loader:
                out = self.network(x).squeeze(-1).cpu().numpy()
                preds.extend(out.tolist())
        return np.array(preds)

    def save(self, dir: Path = MODELS_DIR) -> Path:
        path = dir / f"{self.name.lower()}.pkl"
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        return path


class LSTMModel(_DLWrapper):
    network_cls = LSTMNetwork if TORCH_AVAILABLE else None
    name = "LSTM"


class GRUModel(_DLWrapper):
    network_cls = GRUNetwork if TORCH_AVAILABLE else None
    name = "GRU"


class BiLSTMModel(_DLWrapper):
    network_cls = BiLSTMNetwork if TORCH_AVAILABLE else None
    name = "BiLSTM"


class CNNLSTMModel(_DLWrapper):
    network_cls = CNNLSTMNetwork if TORCH_AVAILABLE else None
    name = "CNN-LSTM"


class TCNModel(_DLWrapper):
    network_cls = TCNNetwork if TORCH_AVAILABLE else None
    name = "TCN"
