import hashlib
import json

import pytest

from src.polynomial.run_archive import (
    create_run_archive,
    update_run_metadata,
    verify_run_archive,
    _calculate_sha256,
)


def _archive_output(archive, filename, content):
    output_directory = archive["archive_directory"] / "outputs"
    output_directory.mkdir(exist_ok=True)

    output_file = output_directory / filename
    output_file.write_bytes(content)

    return output_file


def _create_completed_test_archive(tmp_path):
    """Create an archive with one registered and verified output."""

    archive = create_run_archive(
        project_root=tmp_path,
        coefficients=[1, -4, 5, -2],
        num_points=1000,
    )

    output_file = _archive_output(
        archive,
        "analysis.json",
        b'{"result": "correct"}',
    )

    update_run_metadata(
        metadata_path=archive["metadata_path"],
        status="started",
        outputs={"json": output_file},
    )

    update_run_metadata(
        metadata_path=archive["metadata_path"],
        status="completed",
    )

    return archive, output_file


def test_create_run_archive(tmp_path):
    archive = create_run_archive(tmp_path, [1, -4, 5, -2], 1000)

    assert archive["archive_directory"].is_dir()
    assert archive["input_path"].is_file()
    assert archive["metadata_path"].is_file()

    with archive["input_path"].open(encoding="utf-8") as file:
        input_data = json.load(file)

    assert input_data["coefficients"] == [1, -4, 5, -2]
    assert input_data["num_points"] == 1000
    assert input_data["coefficient_order"] == "descending"


def test_each_run_has_unique_directory(tmp_path):
    first = create_run_archive(tmp_path, [1, -3, 2], 100)
    second = create_run_archive(tmp_path, [1, -4, 4], 200)

    assert first["run_id"] != second["run_id"]
    assert first["archive_directory"] != second["archive_directory"]


def test_initial_metadata_contains_environment_information(tmp_path):
    archive = create_run_archive(tmp_path, [1, -3, 2], 100)

    with archive["metadata_path"].open(encoding="utf-8") as file:
        metadata = json.load(file)

    assert metadata["status"] == "started"
    assert metadata["completed_at_utc"] is None
    assert metadata["python_version"]
    assert metadata["platform"]
    assert isinstance(metadata["package_versions"], dict)
    assert "numpy" in metadata["package_versions"]
    assert metadata["outputs"] == {}
    assert metadata["error"] is None


def test_started_run_registers_output_hashes(tmp_path):
    archive = create_run_archive(tmp_path, [1, -3, 2], 100)

    output_file = _archive_output(
        archive,
        "analysis.json",
        b'{"result": "test"}',
    )

    update_run_metadata(
        archive["metadata_path"],
        status="started",
        outputs={"json": output_file},
    )

    with archive["metadata_path"].open(encoding="utf-8") as file:
        metadata = json.load(file)

    expected_hash = hashlib.sha256(output_file.read_bytes()).hexdigest()

    assert metadata["status"] == "started"
    assert metadata["completed_at_utc"] is None
    assert metadata["integrity"]["outputs_sha256"]["json"] == expected_hash


def test_completed_run_metadata_update(tmp_path):
    archive = create_run_archive(tmp_path, [1, -3, 2], 100)

    output_json = _archive_output(
        archive,
        "analysis.json",
        b'{"result": "test"}',
    )
    output_png = _archive_output(
        archive,
        "plot.png",
        b"test image data",
    )

    update_run_metadata(
        archive["metadata_path"],
        status="started",
        outputs={"json": output_json, "png": output_png},
    )

    update_run_metadata(
        archive["metadata_path"],
        status="completed",
    )

    with archive["metadata_path"].open(encoding="utf-8") as file:
        metadata = json.load(file)

    assert metadata["status"] == "completed"
    assert metadata["completed_at_utc"] is not None
    assert metadata["outputs"]["json"] == str(output_json)
    assert metadata["outputs"]["png"] == str(output_png)
    assert metadata["error"] is None


def test_failed_run_metadata_update(tmp_path):
    archive = create_run_archive(tmp_path, [1, -3, 2], 100)

    error = ValueError("Invalid polynomial coefficients.")

    update_run_metadata(
        archive["metadata_path"],
        status="failed",
        error=error,
    )

    with archive["metadata_path"].open(encoding="utf-8") as file:
        metadata = json.load(file)

    assert metadata["status"] == "failed"
    assert metadata["completed_at_utc"] is None
    assert metadata["error"]["type"] == "ValueError"
    assert metadata["error"]["message"] == str(error)


@pytest.mark.parametrize("status", ["running", "unknown"])
def test_invalid_metadata_status_rejected(tmp_path, status):
    archive = create_run_archive(tmp_path, [1, -3, 2], 100)

    with pytest.raises(ValueError):
        update_run_metadata(
            archive["metadata_path"],
            status=status,
        )


def test_input_sha256_is_recorded_correctly(tmp_path):
    archive = create_run_archive(tmp_path, [1, -4, 5, -2], 1000)

    with archive["metadata_path"].open(encoding="utf-8") as file:
        metadata = json.load(file)

    expected_hash = hashlib.sha256(
        archive["input_path"].read_bytes()
    ).hexdigest()

    assert metadata["integrity"]["input_sha256"] == expected_hash
    assert metadata["integrity"]["outputs_sha256"] == {}


def test_output_sha256_is_recorded_correctly(tmp_path):
    archive = create_run_archive(tmp_path, [1, -3, 2], 100)

    output_file = _archive_output(
        archive,
        "analysis.json",
        b'{"result": 42}',
    )

    update_run_metadata(
        archive["metadata_path"],
        status="started",
        outputs={"json": output_file},
    )

    with archive["metadata_path"].open(encoding="utf-8") as file:
        metadata = json.load(file)

    expected_hash = hashlib.sha256(output_file.read_bytes()).hexdigest()

    assert metadata["integrity"]["outputs_sha256"]["json"] == expected_hash


def test_output_outside_archive_is_rejected(tmp_path):
    archive = create_run_archive(tmp_path, [1, -3, 2], 100)

    external_file = tmp_path / "external.json"
    external_file.write_text('{"result": 42}', encoding="utf-8")

    with pytest.raises(ValueError, match="inside the execution archive"):
        update_run_metadata(
            archive["metadata_path"],
            status="started",
            outputs={"json": external_file},
        )


def test_modified_input_changes_sha256(tmp_path):
    archive = create_run_archive(tmp_path, [1, -3, 2], 100)

    original_hash = _calculate_sha256(archive["input_path"])

    archive["input_path"].write_text(
        '{"coefficients": [9, 9, 9]}',
        encoding="utf-8",
    )

    modified_hash = _calculate_sha256(archive["input_path"])

    assert modified_hash != original_hash


def test_modified_output_changes_sha256(tmp_path):
    output_file = tmp_path / "analysis.json"
    output_file.write_text('{"result": 42}', encoding="utf-8")

    original_hash = _calculate_sha256(output_file)

    output_file.write_text('{"result": 99}', encoding="utf-8")

    modified_hash = _calculate_sha256(output_file)

    assert modified_hash != original_hash


def test_verify_untouched_archive(tmp_path):
    archive, _ = _create_completed_test_archive(tmp_path)

    result = verify_run_archive(archive["archive_directory"])

    assert result["overall_status"] == "verified"
    assert result["input"]["status"] == "valid"
    assert result["outputs"]["json"]["status"] == "valid"


def test_verify_modified_input(tmp_path):
    archive, _ = _create_completed_test_archive(tmp_path)

    archive["input_path"].write_text(
        '{"coefficients": [9, 9, 9]}',
        encoding="utf-8",
    )

    result = verify_run_archive(archive["archive_directory"])

    assert result["overall_status"] == "failed"
    assert result["input"]["status"] == "modified"
    assert result["outputs"]["json"]["status"] == "valid"


def test_verify_modified_output(tmp_path):
    archive, output_file = _create_completed_test_archive(tmp_path)

    output_file.write_text(
        '{"result": "modified"}',
        encoding="utf-8",
    )

    result = verify_run_archive(archive["archive_directory"])

    assert result["overall_status"] == "failed"
    assert result["input"]["status"] == "valid"
    assert result["outputs"]["json"]["status"] == "modified"


def test_verify_missing_output(tmp_path):
    archive, output_file = _create_completed_test_archive(tmp_path)

    output_file.unlink()

    result = verify_run_archive(archive["archive_directory"])

    assert result["overall_status"] == "failed"
    assert result["outputs"]["json"]["status"] == "missing"


def test_verify_output_path_outside_archive(tmp_path):
    archive, _ = _create_completed_test_archive(tmp_path)

    external_file = tmp_path / "external.json"
    external_file.write_text('{"result": 42}', encoding="utf-8")

    with archive["metadata_path"].open(encoding="utf-8") as file:
        metadata = json.load(file)

    metadata["outputs"]["json"] = str(external_file)

    with archive["metadata_path"].open("w", encoding="utf-8") as file:
        json.dump(metadata, file)

    result = verify_run_archive(archive["archive_directory"])

    assert result["overall_status"] == "failed"
    assert result["outputs"]["json"]["status"] == "outside_archive"


def test_verify_archive_with_no_registered_outputs(tmp_path):
    """An archive without registered outputs must not be fully verified."""
    archive = create_run_archive(
        tmp_path,
        [1, -3, 2],
        100,
    )

    result = verify_run_archive(archive["archive_directory"])

    assert result["overall_status"] == "failed"
    assert result["outputs"] == {}


def test_verify_archive_rejects_malformed_input_checksum(tmp_path):
    """Malformed checksum metadata must not produce a valid result."""
    archive, _ = _create_completed_test_archive(tmp_path)

    with archive["metadata_path"].open(encoding="utf-8") as file:
        metadata = json.load(file)

    metadata["integrity"]["input_sha256"] = "not-a-valid-sha256"

    with archive["metadata_path"].open("w", encoding="utf-8") as file:
        json.dump(metadata, file)

    result = verify_run_archive(archive["archive_directory"])

    assert result["overall_status"] == "failed"
    assert result["input"]["status"] == "modified"


def test_verify_archive_detects_unregistered_output_hash(tmp_path):
    """Checksum entries without matching output registrations are invalid."""
    archive, _ = _create_completed_test_archive(tmp_path)

    with archive["metadata_path"].open(encoding="utf-8") as file:
        metadata = json.load(file)

    metadata["integrity"]["outputs_sha256"]["missing.json"] = (
        "a" * 64
    )

    with archive["metadata_path"].open("w", encoding="utf-8") as file:
        json.dump(metadata, file)

    result = verify_run_archive(archive["archive_directory"])

    assert result["overall_status"] == "failed"


def test_verify_archive_detects_unregistered_output_file(tmp_path):
    """Unregistered files inside outputs must not be silently ignored."""
    archive, _ = _create_completed_test_archive(tmp_path)

    unregistered_file = (
        archive["archive_directory"]
        / "outputs"
        / "unregistered.json"
    )
    unregistered_file.write_text(
        '{"unexpected": true}',
        encoding="utf-8",
    )

    result = verify_run_archive(archive["archive_directory"])

    assert result["overall_status"] == "failed"


def test_verify_archive_rejects_invalid_output_checksum(tmp_path):
    """An invalid output checksum must never be accepted."""
    archive, _ = _create_completed_test_archive(tmp_path)

    with archive["metadata_path"].open(encoding="utf-8") as file:
        metadata = json.load(file)

    metadata["integrity"]["outputs_sha256"]["json"] = "invalid"

    with archive["metadata_path"].open("w", encoding="utf-8") as file:
        json.dump(metadata, file)

    result = verify_run_archive(archive["archive_directory"])

    assert result["overall_status"] == "failed"
    assert result["outputs"]["json"]["status"] == "modified"
