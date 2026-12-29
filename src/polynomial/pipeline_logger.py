"""
Reusable execution logger for mathematical computing pipelines.

Supports independent log files for different project directories.
"""

import hashlib
import logging
from pathlib import Path


def configure_logger(
    log_directory: str | Path,
    logger_name: str = "quadratic_analysis",
    log_filename: str = "quadratic_analysis.log",
) -> logging.Logger:
    """Configure an independent file and console logger."""

    if not isinstance(logger_name, str) or not logger_name.strip():
        raise ValueError("logger_name must be a non-empty string.")

    if (
        not isinstance(log_filename, str)
        or not log_filename.strip()
        or Path(log_filename).name != log_filename
    ):
        raise ValueError("log_filename must be a valid filename.")

    destination = Path(log_directory)
    destination.mkdir(parents=True, exist_ok=True)

    log_path = (destination / log_filename).resolve()

    # Give each destination its own logger.
    path_hash = hashlib.sha256(
        str(log_path).encode("utf-8")
    ).hexdigest()[:12]

    unique_logger_name = f"{logger_name}.{path_hash}"

    logger = logging.getLogger(unique_logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Reuse existing handlers for the same destination.
    if getattr(logger, "_polynomial_pipeline_configured", False):
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(
        log_path,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger._polynomial_pipeline_configured = True

    return logger
