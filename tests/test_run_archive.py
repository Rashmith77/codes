import hashlib
import json

import pytest

from src.polynomial.run_archive import (
    create_run_archive,
    update_run_metadata,
    verify_run_archive,
    _calculate_sha256,
)


def test_create_run_archive(tmp_path):
    """A new run should create input and metadata JSON files."""

    archive = create_run_archive(
        project_root=tmp_path,
        coefficients=[1, -4, 5, -2],
        num_points=1000,
    )

    assert archive["archive_directory"].is_dir()
    assert archive["input_path"].is_file()
    assert archive["metadata_path"].is_file()

    with archive["input_path"].open(encoding="utf-8") as file:
        input_data = json.load(file)

    assert input_data["coefficients"] == [1, -4, 5, -2]
    assert input_data["num_points"] == 1000
    assert input_data["coefficient_order"] == "descending"


def test_each_run_has_unique_directory(tmp_path):
    """Separate executions must never overwrite each other's archives."""

    first = create_run_archive(tmp_path, [1, -3, 2], 100)
    second = create_run_archive(tmp_path, [1, -4, 4], 200)

    assert first["run_id"] != second["run_id"]
    assert first["archive_directory"] != second["archive_directory"]

    assert first["input_path"].is_file()
    assert second["input_path"].is_file()


def test_initial_metadata_contains_environment_information(tmp_path):
    """Initial metadata should record the execution environment."""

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


def test_completed_run_metadata_update(tmp_path):
    """Successful executions should record outputs and completion status."""

    archive = create_run_archive(tmp_path, [1, -3, 2], 100)

    outputs = {
        "json": tmp_path / "analysis.json",
        "png": tmp_path / "plot.png",
    }

    # Create representative output files before archiving their hashes.
    outputs["json"].write_text(
        '{"result": "test"}',
        encoding="utf-8",
    )
    outputs["png"].write_bytes(b"test image data")

    update_run_metadata(
        archive["metadata_path"],
        status="completed",
        outputs=outputs,
    )

    with archive["metadata_path"].open(encoding="utf-8") as file:
        metadata = json.load(file)

    assert metadata["status"] == "completed"
    assert metadata["completed_at_utc"] is not None
    assert metadata["outputs"]["json"] == str(outputs["json"])
    assert metadata["outputs"]["png"] == str(outputs["png"])
    assert metadata["error"] is None


def test_failed_run_metadata_update(tmp_path):
    """Failed executions should preserve their exception information."""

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
    assert metadata["completed_at_utc"] is not None
    assert metadata["error"]["type"] == "ValueError"
    assert metadata["error"]["message"] == str(error)


@pytest.mark.parametrize("status", ["started", "running", "unknown"])
def test_invalid_metadata_status_rejected(tmp_path, status):
    """Only completed and failed are valid final statuses."""

    archive = create_run_archive(tmp_path, [1, -3, 2], 100)

    with pytest.raises(ValueError):
        update_run_metadata(
            archive["metadata_path"],
            status=status,
        )

def test_input_sha256_is_recorded_correctly(tmp_path):
    """The archive should record the correct input file checksum."""

    archive = create_run_archive(tmp_path, [1, -4, 5, -2], 1000)

    with archive["metadata_path"].open(encoding="utf-8") as file:
        metadata = json.load(file)

    expected_hash = hashlib.sha256(
        archive["input_path"].read_bytes()
    ).hexdigest()

    assert metadata["integrity"]["input_sha256"] == expected_hash
    assert metadata["integrity"]["outputs_sha256"] == {}


def test_output_sha256_is_recorded_correctly(tmp_path):
    """Completed runs should record checksums of generated outputs."""

    archive = create_run_archive(tmp_path, [1, -3, 2], 100)

    output_file = tmp_path / "analysis.json"
    output_file.write_text('{"result": 42}', encoding="utf-8")

    outputs = {"json": output_file}

    update_run_metadata(
        archive["metadata_path"],
        status="completed",
        outputs=outputs,
    )

    with archive["metadata_path"].open(encoding="utf-8") as file:
        metadata = json.load(file)

    expected_hash = hashlib.sha256(output_file.read_bytes()).hexdigest()

    assert metadata["integrity"]["outputs_sha256"]["json"] == expected_hash


def test_modified_input_changes_sha256(tmp_path):
    """Modifying an archived input should produce a different checksum."""

    archive = create_run_archive(tmp_path, [1, -3, 2], 100)

    original_hash = _calculate_sha256(archive["input_path"])

    archive["input_path"].write_text(
        '{"coefficients": [9, 9, 9]}',
        encoding="utf-8",
    )

    modified_hash = _calculate_sha256(archive["input_path"])

    assert modified_hash != original_hash


def test_modified_output_changes_sha256(tmp_path):
    """Modifying an output should produce a different checksum."""

    output_file = tmp_path / "analysis.json"
    output_file.write_text('{"result": 42}', encoding="utf-8")

    original_hash = _calculate_sha256(output_file)

    output_file.write_text('{"result": 99}', encoding="utf-8")

    modified_hash = _calculate_sha256(output_file)

    assert modified_hash != original_hash


def _create_completed_test_archive(tmp_path):
    """Create a completed archive with one representative output."""

    archive = create_run_archive(
        project_root=tmp_path,
        coefficients=[1, -4, 5, -2],
        num_points=1000,
    )

    output_file = tmp_path / "analysis.json"
    output_file.write_text(
        '{"result": "correct"}',
        encoding="utf-8",
    )

    update_run_metadata(
        metadata_path=archive["metadata_path"],
        status="completed",
        outputs={"json": output_file},
    )

    return archive, output_file


def test_verify_untouched_archive(tmp_path):
    """An unchanged archive should pass integrity verification."""

    archive, _ = _create_completed_test_archive(tmp_path)

    result = verify_run_archive(archive["archive_directory"])

    assert result["overall_status"] == "verified"
    assert result["input"]["status"] == "valid"
    assert result["outputs"]["json"]["status"] == "valid"


def test_verify_modified_input(tmp_path):
    """A changed input file should be detected."""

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
    """A changed output file should be detected."""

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
    """A deleted output file should be detected."""

    archive, output_file = _create_completed_test_archive(tmp_path)

    output_file.unlink()

    result = verify_run_archive(archive["archive_directory"])

    assert result["overall_status"] == "failed"
    assert result["outputs"]["json"]["status"] == "missing"


def test_archive_json_writer_rejects_non_finite_values(tmp_path):
    """Archive JSON must reject NaN and infinite floating-point values."""

    from src.polynomial.run_archive import _write_json

    invalid_values = [float("nan"), float("inf"), float("-inf")]

    for index, value in enumerate(invalid_values):
        output_path = tmp_path / f"invalid_{index}.json"

        with pytest.raises(ValueError):
            _write_json(output_path, {"value": value})

        assert not output_path.exists()
        assert not output_path.with_suffix(
            output_path.suffix + ".tmp"
        ).exists()


def test_external_project_output_path_is_rejected(tmp_path):
    """Archive metadata must not accept outputs outside the project root."""
    import pytest

    archive = create_run_archive(tmp_path, [1, -3, 2], 100)

    outside_root = tmp_path.parent / f"{tmp_path.name}_outside"
    outside_root.mkdir()
    external_file = outside_root / "external.txt"
    external_file.write_text("outside project")

    with pytest.raises(ValueError, match="outside the project root"):
        update_run_metadata(
            archive["metadata_path"],
            status="completed",
            outputs={"external": external_file},
        )


def test_symlink_output_escape_is_rejected(tmp_path):
    """A symlink must not bypass the project-root output boundary."""
    import pytest

    archive = create_run_archive(tmp_path, [1, -3, 2], 100)

    outside_root = tmp_path.parent / f"{tmp_path.name}_symlink_outside"
    outside_root.mkdir()
    external_file = outside_root / "external.txt"
    external_file.write_text("outside project")

    link = tmp_path / "external_link"
    link.symlink_to(outside_root, target_is_directory=True)

    with pytest.raises(ValueError, match="outside the project root"):
        update_run_metadata(
            archive["metadata_path"],
            status="completed",
            outputs={"linked": link / "external.txt"},
        )


def test_verification_rejects_tampered_external_output_path(tmp_path):
    """Verification must independently enforce the project-root boundary."""
    import json
    from pathlib import Path
    import pytest

    archive = create_run_archive(tmp_path, [1, -3, 2], 100)

    output_file = tmp_path / "result.txt"
    output_file.write_text("valid project output")

    update_run_metadata(
        archive["metadata_path"],
        status="completed",
        outputs={"result": output_file},
    )

    outside_root = tmp_path.parent / f"{tmp_path.name}_tampered"
    outside_root.mkdir()
    external_file = outside_root / "external.txt"
    external_file.write_text("outside project")

    metadata_path = Path(archive["metadata_path"])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["outputs"]["result"] = str(external_file)
    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="outside the project root"):
        verify_run_archive(archive["archive_directory"])


def test_verify_completed_archive_with_empty_outputs_fails(tmp_path):
    """A completed archive without generated outputs must not pass."""

    import json

    archive, _ = _create_completed_test_archive(tmp_path)

    metadata_path = archive["metadata_path"]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    metadata["outputs"] = {}
    metadata["integrity"]["outputs_sha256"] = {}

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    result = verify_run_archive(archive["archive_directory"])

    assert result["overall_status"] == "failed"
    assert result["outputs"] == {}


def test_verify_started_archive_fails(tmp_path):
    """An archive not marked completed must not be verified."""

    import json

    archive, _ = _create_completed_test_archive(tmp_path)

    metadata_path = archive["metadata_path"]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    metadata["status"] = "started"

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    result = verify_run_archive(archive["archive_directory"])

    assert result["overall_status"] == "failed"


def test_verify_missing_output_checksum_fails(tmp_path):
    """An output without a recorded checksum is unverifiable."""

    import json

    archive, _ = _create_completed_test_archive(tmp_path)

    metadata_path = archive["metadata_path"]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    metadata["integrity"]["outputs_sha256"].pop("json")

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    result = verify_run_archive(archive["archive_directory"])

    assert result["overall_status"] == "failed"
    assert result["outputs"]["json"]["status"] == "unverifiable"


def test_verify_malformed_input_checksum_fails(tmp_path):
    """A malformed input SHA-256 checksum must be rejected."""

    import json

    archive, _ = _create_completed_test_archive(tmp_path)

    metadata_path = archive["metadata_path"]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    metadata["integrity"]["input_sha256"] = "not-a-valid-sha256"

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    result = verify_run_archive(archive["archive_directory"])

    assert result["overall_status"] == "failed"
    assert result["input"]["status"] == "invalid"


def test_verify_malformed_output_checksum_fails(tmp_path):
    """A malformed output SHA-256 checksum must be rejected."""

    import json

    archive, _ = _create_completed_test_archive(tmp_path)

    metadata_path = archive["metadata_path"]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    metadata["integrity"]["outputs_sha256"]["json"] = "12345"

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    result = verify_run_archive(archive["archive_directory"])

    assert result["overall_status"] == "failed"
    assert result["outputs"]["json"]["status"] == "invalid"
