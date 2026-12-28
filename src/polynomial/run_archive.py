"""
Module: run_archive.py

Purpose:
    Preserve the original input and execution metadata for every
    polynomial analysis run.

Each execution receives a unique directory under:
    data/raw/polynomial_runs/
"""

import hashlib
import json
import platform
import re
import subprocess
import sys
import uuid

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _project_root_from_metadata_path(metadata_path):
    """Recover the project root from the standard archive directory layout."""

    resolved = Path(metadata_path).resolve()

    if resolved.name != "execution_metadata.json":
        raise ValueError("Expected an execution_metadata.json path.")

    try:
        project_root = resolved.parents[4]
    except IndexError as exc:
        raise ValueError("Invalid run archive directory structure.") from exc

    expected_parent = (
        project_root / "data" / "raw" / "polynomial_runs"
    ).resolve()

    if resolved.parent.parent != expected_parent:
        raise ValueError("Metadata path is outside the expected archive structure.")

    return project_root


def _validate_project_output_path(path, project_root):
    """Reject output paths outside the project, including symlink escapes."""

    output_path = Path(path).resolve()
    root = Path(project_root).resolve()

    try:
        output_path.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Output path is outside the project root: {output_path}"
        ) from exc

    return output_path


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
    """Write strict JSON using a temporary file and atomic replacement."""

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, ensure_ascii=False, allow_nan=False)
            file.write("\n")

        temporary_path.replace(path)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def create_run_archive(project_root, coefficients, num_points):
    """
    Create a unique archive for one polynomial analysis execution.

    Returns
    -------
    dict
        Run ID, archive directory, input path, and metadata path.
    """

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

    # Save the original input first.
    _write_json(input_path, input_data)

    # Calculate the checksum of the archived input.
    metadata["integrity"] = {
        "input_sha256": _calculate_sha256(input_path),
        "outputs_sha256": {},
    }

    # Save metadata containing the input checksum.
    _write_json(metadata_path, metadata)

    return {
        "run_id": run_id,
        "archive_directory": archive_directory,
        "input_path": input_path,
        "metadata_path": metadata_path,
    }


def update_run_metadata(metadata_path, status, outputs=None, error=None):
    """
    Update an existing run's execution status and output information.

    Parameters
    ----------
    metadata_path : str or Path
        Location of execution_metadata.json.
    status : str
        Execution status, normally 'completed' or 'failed'.
    outputs : dict, optional
        Generated output names and file paths.
    error : Exception, optional
        Exception raised during a failed execution.
    """

    if status not in {"completed", "failed"}:
        raise ValueError("status must be 'completed' or 'failed'.")

    metadata_path = Path(metadata_path).resolve()
    project_root = _project_root_from_metadata_path(metadata_path)

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    metadata["status"] = status
    metadata["completed_at_utc"] = datetime.now(timezone.utc).isoformat()

    if outputs is not None:
        metadata["outputs"] = {
            name: str(path)
            for name, path in outputs.items()
        }

        # Calculate checksums for existing output files.
        output_hashes = {}

        for name, path in outputs.items():

            # Exclude metadata because it changes during this update.
            if name in {"archive_metadata", "archive_input", "log"}:
                continue

            output_path = _validate_project_output_path(path, project_root)

            if not output_path.is_file():
                raise FileNotFoundError(
                    f"Output file does not exist: {output_path}"
                )

            output_hashes[name] = _calculate_sha256(output_path)

        metadata.setdefault("integrity", {})
        metadata["integrity"]["outputs_sha256"] = output_hashes

    if error is not None:
        metadata["error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }

    _write_json(metadata_path, metadata)

def _calculate_sha256(file_path):
    """
    Calculate the SHA-256 checksum of a file.

    Reads the file in chunks to avoid loading large files
    entirely into memory.

    Parameters
    ----------
    file_path : str or Path
        Path to the file.

    Returns
    -------
    str
        Hexadecimal SHA-256 checksum.
    """

    file_path = Path(file_path)

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()



def _is_valid_sha256(value):
    """Return whether value is a valid 64-character SHA-256 hex digest."""

    return (
        isinstance(value, str)
        and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None
    )


def verify_run_archive(archive_directory):
    """
    Verify the integrity of an archived polynomial analysis run.

    Recalculates SHA-256 checksums for the archived input and
    generated outputs, then compares them with stored checksums.

    Parameters
    ----------
    archive_directory : str or Path
        Directory containing input.json and execution_metadata.json.

    Returns
    -------
    dict
        Structured integrity verification report.
    """

    archive_directory = Path(archive_directory).resolve()
    project_root = _project_root_from_metadata_path(
        archive_directory / "execution_metadata.json"
    )

    metadata_path = archive_directory / "execution_metadata.json"
    input_path = archive_directory / "input.json"

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Execution metadata not found: {metadata_path}"
        )

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    integrity = metadata.get("integrity", {})

    if not isinstance(integrity, dict):
        raise ValueError("Invalid integrity metadata.")

    # ---------------------------------------------------------
    # 1. Verify the original input file
    # ---------------------------------------------------------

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
            "expected_sha256": expected_input_hash,
            "actual_sha256": _calculate_sha256(input_path),
        }

    elif not _is_valid_sha256(expected_input_hash):
        input_result = {
            "status": "invalid",
            "expected_sha256": expected_input_hash,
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

    # ---------------------------------------------------------
    # 2. Verify generated output files
    # ---------------------------------------------------------

    output_results = {}

    recorded_outputs = metadata.get("outputs", {})
    expected_output_hashes = integrity.get("outputs_sha256", {})

    if not isinstance(recorded_outputs, dict):
        raise ValueError("Invalid outputs metadata.")

    if not isinstance(expected_output_hashes, dict):
        raise ValueError("Invalid output checksum metadata.")

    for name, path in recorded_outputs.items():

        # The metadata file cannot verify its own checksum.
        if name in {"archive_metadata", "archive_input", "log"}:
            continue

        expected_hash = expected_output_hashes.get(name)
        output_path = _validate_project_output_path(path, project_root)

        if not output_path.is_file():
            status = "missing"
            actual_hash = None

        elif not expected_hash:
            status = "unverifiable"
            actual_hash = _calculate_sha256(output_path)

        elif not _is_valid_sha256(expected_hash):
            status = "invalid"
            actual_hash = _calculate_sha256(output_path)

        else:
            actual_hash = _calculate_sha256(output_path)

            status = (
                "valid"
                if actual_hash == expected_hash
                else "modified"
            )

        output_results[name] = {
            "status": status,
            "path": str(output_path),
            "expected_sha256": expected_hash,
            "actual_sha256": actual_hash,
        }

    # ---------------------------------------------------------
    # 3. Determine overall archive integrity
    # ---------------------------------------------------------

    all_statuses = [
        input_result["status"]
    ] + [
        result["status"]
        for result in output_results.values()
    ]

    has_generated_outputs = bool(output_results)

    overall_status = (
        "verified"
        if (
            metadata.get("status") == "completed"
            and has_generated_outputs
            and all(status == "valid" for status in all_statuses)
        )
        else "failed"
    )

    return {
        "run_id": metadata.get("run_id"),
        "overall_status": overall_status,
        "input": input_result,
        "outputs": output_results,
    }
