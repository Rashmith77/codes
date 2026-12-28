"""Tests for the reusable mathematical pipeline logger."""

import logging

import pytest

from src.polynomial.pipeline_logger import configure_logger


def test_logger_creates_log_directory(tmp_path):
    """Logger should create a missing log directory."""

    log_dir = tmp_path / "new_logs"

    logger = configure_logger(
        log_dir,
        logger_name="test_directory_logger",
        log_filename="test.log",
    )

    logger.info("Directory creation test")

    assert log_dir.is_dir()
    assert (log_dir / "test.log").is_file()


def test_logger_writes_to_file(tmp_path):
    """Log messages should be written to the configured file."""

    logger = configure_logger(
        tmp_path,
        logger_name="test_file_logger",
        log_filename="file_test.log",
    )

    logger.info("Scientific pipeline started")

    for handler in logger.handlers:
        handler.flush()

    content = (tmp_path / "file_test.log").read_text(
        encoding="utf-8"
    )

    assert "Scientific pipeline started" in content


def test_logger_does_not_duplicate_handlers(tmp_path):
    """Repeated configuration must not duplicate handlers."""

    logger = configure_logger(
        tmp_path,
        logger_name="test_duplicate_logger",
        log_filename="duplicate.log",
    )

    configure_logger(
        tmp_path,
        logger_name="test_duplicate_logger",
        log_filename="duplicate.log",
    )

    assert len(logger.handlers) == 2


def test_logger_supports_separate_log_files(tmp_path):
    """Different logger names should use separate log files."""

    first = configure_logger(
        tmp_path,
        logger_name="test_first_logger",
        log_filename="first.log",
    )

    second = configure_logger(
        tmp_path,
        logger_name="test_second_logger",
        log_filename="second.log",
    )

    first.info("First pipeline")
    second.info("Second pipeline")

    for logger in (first, second):
        for handler in logger.handlers:
            handler.flush()

    first_content = (tmp_path / "first.log").read_text(
        encoding="utf-8"
    )
    second_content = (tmp_path / "second.log").read_text(
        encoding="utf-8"
    )

    assert "First pipeline" in first_content
    assert "Second pipeline" in second_content


@pytest.mark.parametrize(
    "logger_name, filename",
    [
        ("", "test.log"),
        ("   ", "test.log"),
        ("valid_logger", ""),
        ("valid_logger", "../outside.log"),
        ("valid_logger", "/tmp/outside.log"),
    ],
)
def test_logger_rejects_invalid_configuration(
    tmp_path, logger_name, filename
):
    """Invalid logger names and filenames must be rejected."""

    with pytest.raises(ValueError):
        configure_logger(
            tmp_path,
            logger_name=logger_name,
            log_filename=filename,
        )


def test_logger_rejects_file_as_log_directory(tmp_path):
    """A regular file cannot be used as a log directory."""

    invalid_directory = tmp_path / "not_a_directory"
    invalid_directory.write_text("temporary file", encoding="utf-8")

    with pytest.raises(FileExistsError):
        configure_logger(
            invalid_directory,
            logger_name="test_invalid_directory_logger",
            log_filename="test.log",
        )


def test_logger_rejects_invalid_directory_type():
    """Invalid directory types must be rejected."""

    with pytest.raises(TypeError):
        configure_logger(
            None,
            logger_name="test_invalid_type_logger",
            log_filename="test.log",
        )


def test_logger_preserves_external_handlers(tmp_path):
    """Reconfiguration must not remove externally installed handlers."""

    logger = logging.getLogger("test_external_handler_preservation")
    logger.handlers.clear()

    external_handler = logging.NullHandler()
    logger.addHandler(external_handler)

    configure_logger(
        tmp_path,
        logger_name="test_external_handler_preservation",
        log_filename="external.log",
    )

    assert external_handler in logger.handlers
    assert len(logger.handlers) == 3


def test_logger_rejects_symbolic_link_log_file(
    tmp_path,
):
    """Logger must not follow a symbolic link outside its directory."""

    external_directory = tmp_path / "external"
    external_directory.mkdir()

    external_log = external_directory / "external.log"
    external_log.write_text("Original content\n", encoding="utf-8")

    log_directory = tmp_path / "logs"
    log_directory.mkdir()

    linked_log = log_directory / "linked.log"
    linked_log.symlink_to(external_log)

    with pytest.raises(ValueError, match="Symbolic links"):
        configure_logger(
            log_directory,
            logger_name="test_symlink_rejection",
            log_filename="linked.log",
        )

    assert external_log.read_text(encoding="utf-8") == "Original content\n"


def test_logger_reconfiguration_preserves_one_owned_handler_pair(
    tmp_path,
):
    """Repeated configuration must retain exactly one owned handler pair."""

    logger = configure_logger(
        tmp_path,
        logger_name="test_owned_handler_pair",
        log_filename="first.log",
    )

    configure_logger(
        tmp_path,
        logger_name="test_owned_handler_pair",
        log_filename="second.log",
    )

    owned_handlers = [
        handler
        for handler in logger.handlers
        if getattr(handler, "_pipeline_logger_owned", False)
    ]

    assert len(owned_handlers) == 2
    assert len(logger.handlers) == 2
