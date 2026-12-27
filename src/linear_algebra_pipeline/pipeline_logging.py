"""Execution logging for the linear algebra research pipeline."""

from __future__ import annotations

import logging
from pathlib import Path


def configure_pipeline_logger(
    log_directory: str | Path,
    run_id: str,
) -> logging.Logger:
    """Configure a dedicated console and file logger for one run."""
    log_directory = Path(log_directory)
    log_directory.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(f"linear_algebra.{run_id}")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(
        log_directory / f"{run_id}.log",
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger
