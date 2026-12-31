"""Environment metadata and SHA-256 integrity utilities."""

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version


def collect_environment_metadata():
    """Collect information about the Python execution environment."""

    packages = {}

    for package in ("numpy", "scipy", "matplotlib", "plotly", "pytest"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "not installed"

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
    }


def export_environment_metadata(metadata, output_path):
    """Save environment metadata as JSON."""

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4, allow_nan=False)

    return destination


def calculate_sha256(file_path):
    """Calculate the SHA-256 digest of a file."""

    digest = hashlib.sha256()

    with Path(file_path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def create_checksum_manifest(directory, output_path=None):
    """
    Create a SHA-256 manifest for files inside an experiment directory.

    The manifest does not hash itself.
    """

    root = Path(directory).resolve()

    if not root.is_dir():
        raise ValueError("Checksum directory must exist.")

    destination = (
        Path(output_path).resolve()
        if output_path is not None
        else root / "checksums.sha256"
    )

    if destination == root:
        raise ValueError("Checksum manifest must be a file.")

    records = []

    for file_path in sorted(root.rglob("*")):
        if not file_path.is_file() or file_path.resolve() == destination:
            continue

        relative_path = file_path.relative_to(root).as_posix()

        records.append({
            "file": relative_path,
            "sha256": calculate_sha256(file_path),
        })

    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("w", encoding="utf-8") as file:
        json.dump(records, file, indent=4)

    return destination


def verify_checksum_manifest(directory, manifest_path=None):
    """Verify every file recorded in a checksum manifest."""

    root = Path(directory).resolve()

    manifest = (
        Path(manifest_path)
        if manifest_path is not None
        else root / "checksums.sha256"
    )

    records = json.loads(manifest.read_text(encoding="utf-8"))

    results = {}

    for record in records:
        relative_path = Path(record["file"])

        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError("Invalid path in checksum manifest.")

        file_path = (root / relative_path).resolve()

        if not file_path.is_relative_to(root):
            raise ValueError("Checksum path escapes experiment directory.")

        if not file_path.is_file():
            results[record["file"]] = False
            continue

        results[record["file"]] = (
            calculate_sha256(file_path) == record["sha256"]
        )

    return results
