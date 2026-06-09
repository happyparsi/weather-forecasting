"""
Structured logging module for the Weather Forecasting System.
Provides coloured console output and rotating file logging.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

# Reconfigure standard streams to UTF-8 on Windows to prevent UnicodeEncodeErrors
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from rich.console import Console
from rich.logging import RichHandler

# ── Paths ─────────────────────────────────────────────────────────────────────
LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOGS_DIR / "weather_forecasting.log"

# ── Console ───────────────────────────────────────────────────────────────────
_console = Console(stderr=False)

# ── Formatter ─────────────────────────────────────────────────────────────────
FILE_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str,
    level: int = logging.INFO,
    log_file: Optional[Path] = LOG_FILE,
) -> logging.Logger:
    """
    Return a named logger with RichHandler (console) + RotatingFileHandler.

    Parameters
    ----------
    name : str
        Logger name (typically __name__ of the calling module).
    level : int
        Logging level, e.g. logging.DEBUG.
    log_file : Path | None
        Path to the log file. Pass None to disable file logging.

    Returns
    -------
    logging.Logger
    """
    logger = logging.getLogger(name)

    # Prevent duplicate handlers when module is imported multiple times
    if logger.handlers:
        return logger

    logger.setLevel(level)

    # ── Rich Console Handler ──────────────────────────────────────────────────
    rich_handler = RichHandler(
        console=_console,
        rich_tracebacks=True,
        tracebacks_show_locals=False,
        show_time=True,
        show_path=True,
        markup=True,
    )
    rich_handler.setLevel(level)
    logger.addHandler(rich_handler)

    # ── Rotating File Handler ─────────────────────────────────────────────────
    if log_file is not None:
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(logging.Formatter(FILE_FORMAT, datefmt=DATE_FORMAT))
        logger.addHandler(file_handler)

    # Do not propagate to root logger
    logger.propagate = False

    return logger


def set_global_level(level: int = logging.INFO) -> None:
    """Set the level on all existing loggers in the 'weather' namespace."""
    for name, logger in logging.Logger.manager.loggerDict.items():
        if isinstance(logger, logging.Logger) and name.startswith("weather"):
            logger.setLevel(level)


# ── Module-level logger ───────────────────────────────────────────────────────
log = get_logger("weather.core")
