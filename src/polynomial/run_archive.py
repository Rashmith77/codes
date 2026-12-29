"""
Module: run_archive.py

Purpose:
    Preserve original input, execution metadata, output files,
    and integrity checksums for every polynomial analysis run.
"""

import hashlib
import json
import platform
import subprocess
import sys
import uuid

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


_EXCLUDED_OUTPUTS = {"archive_metadata", "archive_input", "log"}


def _get_package_versions():
    """Collect versions of important scientific Python packages."""

    packages = ["numpy", "scipy", "matplotlib", "plotly"]
    versions = {}

    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None

    return versions


def _get_git_commit(project_root):
    """Return the current Git commit, or None if unavailable."""

    try:
        completed = subprocess.run(
            ["git", "-C", str(project_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )

        if completed.returncode == 0:
            return completed.stdout.strip()

    except (OSError, subprocess.TimeoutExpired):
        pass

    return None


def _write_json(path, data):
    """Write JSON safely using a temporary file and atomic replacement."""

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)
        file.write("\n")

    temporary_path.replace(path)


def _calculate_sha256(file_path):
    """Calculate a file's SHA-256 checksum in chunks."""

    file_path = Path(file_path)
    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def _validate_archive_output(archive_directory, output_path):
    """Require an output file to be inside its execution archive."""

    archive_directory = Path(archive_directory).resolve()
    output_path = Path(output_path).resolve()

    try:
        output_path.relative_to(archive_directory)
    except ValueError as exc:
        raise ValueError(
            f"Output must be inside the execution archive: {output_path}"
        ) from exc

    if not output_path.is_file():
        raise FileNotFoundError(
            f"Output file does not exist: {output_path}"
        )

    return output_path


def create_run_archive(project_root, coefficients, num_points):
    """Create a unique archive for one polynomial analysis execution."""

    project_root = Path(project_root).resolve()

    timestamp = datetime.now(timezone.utc)
    timestamp_text = timestamp.strftime("%Y%m%d_%H%M%S")

    run_id = f"run_{timestamp_text}_{uuid.uuid4().hex[:8]}"

    archive_directory = (
        project_root
        / "data"
        / "raw"
        / "polynomial_runs"
        / run_id
    )

    archive_directory.mkdir(parents=True, exist_ok=False)

    input_path = archive_directory / "input.json"
    metadata_path = archive_directory / "execution_metadata.json"

    input_data = {
        "run_id": run_id,
        "created_at_utc": timestamp.isoformat(),
        "coefficients": list(coefficients),
        "num_points": int(num_points),
        "coefficient_order": "descending",
    }

    metadata = {
        "schema_version": 1,
        "run_id": run_id,
        "created_at_utc": timestamp.isoformat(),
        "completed_at_utc": None,
        "status": "started",
        "python_version": sys.version,
        "platform": platform.platform(),
        "package_versions": _get_package_versions(),
        "git_commit": _get_git_commit(project_root),
        "outputs": {},
        "error": None,
    }

    _write_json(input_path, input_data)

    metadata["integrity"] = {
        "input_sha256": _calculate_sha256(input_path),
        "outputs_sha256": {},
    }

    _write_json(metadata_path, metadata)

    return {
        "run_id": run_id,
        "archive_directory": archive_directory,
        "input_path": input_path,
        "metadata_path": metadata_path,
    }


def update_run_metadata(metadata_path, status, outputs=None, error=None):
    """
    Update execution status and optionally register output checksums.

    'started' registers outputs without completing the run.
    'completed' records successful completion.
    'failed' records an unsuccessful execution.
    """

    if status not in {"started", "completed", "failed"}:
        raise ValueError(
            "status must be 'started', 'completed', or 'failed'."
        )

    metadata_path = Path(metadata_path).resolve()
    archive_directory = metadata_path.parent

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Execution metadata not found: {metadata_path}"
        )

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    if not isinstance(metadata, dict):
        raise ValueError("Invalid execution metadata.")

    metadata["status"] = status

    if status == "completed":
        metadata["completed_at_utc"] = datetime.now(
            timezone.utc
        ).isoformat()
        metadata["error"] = None

    elif status == "started":
        metadata["completed_at_utc"] = None

    if outputs is not None:
        if not isinstance(outputs, dict):
            raise ValueError("outputs must be a dictionary.")

        recorded_outputs = {}
        output_hashes = {}

        for name, path in outputs.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Output names must be non-empty strings.")

            output_path = Path(path)
            recorded_outputs[name] = str(output_path)

            if name in _EXCLUDED_OUTPUTS:
                continue

            validated_path = _validate_archive_output(
                archive_directory,
                output_path,
            )

            output_hashes[name] = _calculate_sha256(validated_path)

        metadata["outputs"] = recorded_outputs
        metadata.setdefault("integrity", {})
        metadata["integrity"]["outputs_sha256"] = output_hashes

    if error is not None:
        metadata["error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }

    _write_json(metadata_path, metadata)


def verify_run_archive(archive_directory):
    """Verify archived input and output files against stored checksums."""

    archive_directory = Path(archive_directory).resolve()

    metadata_path = archive_directory / "execution_metadata.json"
    input_path = archive_directory / "input.json"

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Execution metadata not found: {metadata_path}"
        )

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    if not isinstance(metadata, dict):
        raise ValueError("Invalid execution metadata.")

    integrity = metadata.get("integrity", {})

    if not isinstance(integrity, dict):
        raise ValueError("Invalid integrity metadata.")

    expected_input_hash = integrity.get("input_sha256")

    if not input_path.is_file():
        input_result = {
            "status": "missing",
            "expected_sha256": expected_input_hash,
            "actual_sha256": None,
        }

    elif not expected_input_hash:
        input_result = {
            "status": "unverifiable",
            "expected_sha256": None,
            "actual_sha256": _calculate_sha256(input_path),
        }

    else:
        actual_input_hash = _calculate_sha256(input_path)

        input_result = {
            "status": (
                "valid"
                if actual_input_hash == expected_input_hash
                else "modified"
            ),
            "expected_sha256": expected_input_hash,
            "actual_sha256": actual_input_hash,
        }

    output_results = {}

    recorded_outputs = metadata.get("outputs", {})
    expected_output_hashes = integrity.get("outputs_sha256", {})

    if not isinstance(recorded_outputs, dict):
        raise ValueError("Invalid outputs metadata.")

    if not isinstance(expected_output_hashes, dict):
        raise ValueError("Invalid output checksum metadata.")

    registered_paths = set()

    for name, path in recorded_outputs.items():
        if name in _EXCLUDED_OUTPUTS:
            continue

        output_path = Path(path)

        try:
            validated_path = _validate_archive_output(
                archive_directory,
                output_path,
            )
        except ValueError:
            output_results[name] = {
                "status": "outside_archive",
                "path": str(output_path),
                "expected_sha256": expected_output_hashes.get(name),
                "actual_sha256": None,
            }
            continue
        except FileNotFoundError:
            output_results[name] = {
                "status": "missing",
                "path": str(output_path),
                "expected_sha256": expected_output_hashes.get(name),
                "actual_sha256": None,
            }
            continue

        registered_paths.add(validated_path.resolve())

        expected_hash = expected_output_hashes.get(name)
        actual_hash = _calculate_sha256(validated_path)

        if not expected_hash:
            status = "unverifiable"
        elif actual_hash == expected_hash:
            status = "valid"
        else:
            status = "modified"

        output_results[name] = {
            "status": status,
            "path": str(validated_path),
            "expected_sha256": expected_hash,
            "actual_sha256": actual_hash,
        }

    # A checksum without a corresponding registered output is invalid.
    for name, expected_hash in expected_output_hashes.items():
        if name not in recorded_outputs and name not in _EXCLUDED_OUTPUTS:
            output_results[f"unregistered_checksum:{name}"] = {
                "status": "unregistered_checksum",
                "path": None,
                "expected_sha256": expected_hash,
                "actual_sha256": None,
            }

    # Detect files in outputs/ that are not registered in metadata.
    outputs_directory = archive_directory / "outputs"

    if outputs_directory.is_dir():
        for file_path in outputs_directory.rglob("*"):
            if not file_path.is_file():
                continue

            resolved_path = file_path.resolve()

            if resolved_path not in registered_paths:
                relative_path = file_path.relative_to(
                    archive_directory
                ).as_posix()

                output_results[f"unregistered_file:{relative_path}"] = {
                    "status": "unregistered",
                    "path": str(file_path),
                    "expected_sha256": None,
                    "actual_sha256": _calculate_sha256(file_path),
                }

    all_statuses = [input_result["status"]] + [
        result["status"] for result in output_results.values()
    ]

    overall_status = (
        "verified"
        if recorded_outputs
        and all(status == "valid" for status in all_statuses)
        else "failed"
    )

    return {
        "run_id": metadata.get("run_id"),
        "overall_status": overall_status,
        "input": input_result,
        "outputs": output_results,
    }
