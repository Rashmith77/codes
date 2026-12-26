
"""
Module: pipeline_logger.py

Purpose:
    Configure reproducible execution logging
    for the quadratic analysis pipeline.

Log destination:
    logs/quadratic_analysis.log
"""

import logging
from pathlib import Path


def configure_logger(
    log_directory: str | Path,
    logger_name: str = "quadratic_analysis",
) -> logging.Logger:
    """
    Configure a logger that writes to a file and terminal.

    Existing handlers are removed to prevent duplicate
    log messages when this function is called repeatedly.

    Parameters
    ----------
    log_directory : str or Path
        Directory where the log file will be stored.
    logger_name : str
        Name identifying this pipeline's logger.

    Returns
    -------
    logging.Logger
        Configured logger instance.
    """

    destination = Path(log_directory)
    destination.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Remove previous handlers to avoid duplicate messages.
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Write logs to a persistent file.
    file_handler = logging.FileHandler(
        destination / "quadratic_analysis.log",
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    # Also display log messages in the terminal.
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger
