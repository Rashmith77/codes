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

    Only handlers owned by this function are replaced during
    reconfiguration. Externally installed handlers are preserved.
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

    if not destination.is_dir():
        raise NotADirectoryError(
            f"Log destination is not a directory: {destination}"
        )

    log_path = destination / log_filename

    # Reject symbolic links to prevent writing outside the log directory.
    if log_path.is_symlink():
        raise ValueError(
            f"Symbolic links are not permitted for log files: {log_path}"
        )

    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Remove only handlers created by this function.
    for handler in logger.handlers[:]:
        if getattr(handler, "_pipeline_logger_owned", False):
            logger.removeHandler(handler)
            handler.close()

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
    file_handler._pipeline_logger_owned = True

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    console_handler._pipeline_logger_owned = True

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger
