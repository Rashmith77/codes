"""Tests for pipeline logging."""

from src.linear_algebra_pipeline.pipeline_logging import (
    configure_pipeline_logger,
)


def test_logger_creates_log_file(tmp_path):
    logger = configure_pipeline_logger(tmp_path, "logging_test")

    logger.info("Test execution started.")
    logger.warning("Test warning.")

    for handler in logger.handlers:
        handler.flush()

    log_file = tmp_path / "logging_test.log"

    assert log_file.is_file()

    content = log_file.read_text(encoding="utf-8")

    assert "Test execution started." in content
    assert "Test warning." in content


def test_logger_reconfiguration_does_not_duplicate_handlers(tmp_path):
    first = configure_pipeline_logger(tmp_path, "reconfigure_test")
    initial_count = len(first.handlers)

    second = configure_pipeline_logger(tmp_path, "reconfigure_test")

    assert first is second
    assert len(second.handlers) == initial_count
