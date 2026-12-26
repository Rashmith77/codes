"""
Reusable execution logger for mathematical computing pipelines.

Supports separate log files for different analysis modules.
"""

import logging
from pathlib import Path


def configure_logger(
    log_directory: str | Path,
    logger_name: str = "quadratic_analysis",
    log_filename: str = "quadratic_analysis.log",
) -> logging.Logger:
    """
    Configure a logger that writes to a file and the terminal.

    Existing handlers are removed to prevent duplicate messages.

    Parameters
    ----------
    log_directory : str or Path
        Directory where the log file will be stored.
    logger_name : str
        Unique name identifying the pipeline logger.
    log_filename : str
        Name of the log file.

    Returns
    -------
    logging.Logger
        Configured logger instance.
    """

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

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Remove old handlers to avoid duplicate messages.
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(
        destination / log_filename,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger
