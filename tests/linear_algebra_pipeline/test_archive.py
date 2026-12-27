"""Tests for portable archives and checksum verification."""

import json

import pytest

from src.linear_algebra_pipeline.archive import (
    create_run_archive,
    refresh_archived_file,
    sha256_file,
    verify_run_archive,
)


def test_sha256_is_deterministic(tmp_path):
    source = tmp_path / "sample.txt"
    source.write_text("linear algebra", encoding="utf-8")

    assert sha256_file(source) == sha256_file(source)


def test_archive_creation_and_verification(tmp_path):
    project = tmp_path / "project"
    source = project / "data" / "results.json"
    source.parent.mkdir(parents=True)
    source.write_text('{"passed": true}', encoding="utf-8")

    archive_root = tmp_path / "archives"

    result = create_run_archive(
        "test_run",
        project,
        archive_root,
        [source],
        {"checks_passed": 47},
    )

    assert result["file_count"] == 1
    assert result["verification"]["all_valid"]

    manifest = json.loads(
        result["manifest_path"].read_text(encoding="utf-8")
    )

    assert manifest["run_id"] == "test_run"
    assert manifest["files"][0]["source_relative_path"] == (
        "data/results.json"
    )


def test_archive_detects_modified_file(tmp_path):
    project = tmp_path / "project"
    source = project / "result.csv"
    project.mkdir()
    source.write_text("original", encoding="utf-8")

    result = create_run_archive(
        "tamper_test",
        project,
        tmp_path / "archives",
        [source],
    )

    archived_file = (
        result["run_directory"]
        / "files"
        / "result.csv"
    )

    archived_file.write_text("modified", encoding="utf-8")

    verification = verify_run_archive(result["run_directory"])

    assert not verification["all_valid"]
    assert verification["invalid_files"] == 1


def test_archive_rejects_missing_source(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    with pytest.raises(FileNotFoundError):
        create_run_archive(
            "missing_test",
            project,
            tmp_path / "archives",
            [project / "missing.json"],
        )


def test_archive_rejects_source_outside_project(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    external = tmp_path / "external.json"
    external.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError):
        create_run_archive(
            "outside_test",
            project,
            tmp_path / "archives",
            [external],
        )


def test_archive_detects_missing_archived_file(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    source = project / "result.json"
    source.write_text("{}", encoding="utf-8")

    result = create_run_archive(
        "missing_archive_test",
        project,
        tmp_path / "archives",
        [source],
    )

    archived_file = (
        result["run_directory"] / "files" / "result.json"
    )
    archived_file.unlink()

    verification = verify_run_archive(result["run_directory"])

    assert not verification["all_valid"]
    assert verification["invalid_files"] == 1


def test_refresh_archived_file_updates_content_and_manifest(tmp_path):
    """Refreshing a file must update its archived copy and checksum."""
    project = tmp_path / "project"
    project.mkdir()

    source = project / "pipeline.log"
    source.write_text("Initial pipeline output\\n", encoding="utf-8")

    result = create_run_archive(
        "refresh_log_test",
        project,
        tmp_path / "archives",
        [source],
    )

    source.write_text(
        "Initial pipeline output\\n"
        "PIPELINE COMPLETED SUCCESSFULLY\\n",
        encoding="utf-8",
    )

    refreshed = refresh_archived_file(
        result["run_directory"],
        source,
        project,
    )

    archived_file = (
        result["run_directory"] / "files" / "pipeline.log"
    )

    assert archived_file.read_text(encoding="utf-8") == (
        source.read_text(encoding="utf-8")
    )

    manifest = json.loads(
        (result["run_directory"] / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    record = manifest["files"][0]

    assert record["size_bytes"] == source.stat().st_size
    assert record["sha256"] == sha256_file(source)
    assert refreshed["verification"]["all_valid"]
    assert verify_run_archive(result["run_directory"])["all_valid"]


def test_refresh_archived_file_rejects_unlisted_source(tmp_path):
    """A refresh must not silently add an untracked archive file."""
    project = tmp_path / "project"
    project.mkdir()

    original = project / "original.txt"
    original.write_text("original", encoding="utf-8")

    unlisted = project / "unlisted.txt"
    unlisted.write_text("unlisted", encoding="utf-8")

    result = create_run_archive(
        "unlisted_refresh_test",
        project,
        tmp_path / "archives",
        [original],
    )

    with pytest.raises(ValueError, match="matching archive manifest"):
        refresh_archived_file(
            result["run_directory"],
            unlisted,
            project,
        )
