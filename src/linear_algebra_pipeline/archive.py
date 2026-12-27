"""
Portable run archiving and SHA-256 verification.

Each run archive contains:
- Copies of the exported numerical results.
- A manifest containing environment and Git metadata.
- SHA-256 checksums for every archived result file.
- Relative paths so the archive remains portable.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys

from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path) -> str:
    """Calculate a file's SHA-256 checksum incrementally."""
    path = Path(path)
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _git_metadata(project_root: Path) -> dict[str, Any]:
    """Collect Git metadata without requiring Git to be available."""
    def run_git(*arguments: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *arguments],
                cwd=project_root,
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            return result.stdout.strip()
        except (subprocess.SubprocessError, OSError):
            return None

    return {
        "commit": run_git("rev-parse", "HEAD"),
        "branch": run_git("branch", "--show-current"),
        "working_tree_clean": (
            run_git("status", "--porcelain") == ""
            if run_git("status", "--porcelain") is not None
            else None
        ),
    }


def _package_versions() -> dict[str, str | None]:
    """Record versions of the principal scientific dependencies."""
    packages = [
        "numpy",
        "scipy",
        "matplotlib",
        "plotly",
        "pytest",
    ]

    versions = {}

    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None

    return versions


def create_run_archive(
    run_id: str,
    project_root: str | Path,
    archive_directory: str | Path,
    source_files: list[str | Path],
    run_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Create a portable archive containing copies of selected run outputs.

    Every source file must exist inside the project root. Paths recorded in
    the manifest are relative to the archive directory.
    """
    project_root = Path(project_root).resolve()
    archive_directory = Path(archive_directory).resolve()

    run_directory = archive_directory / run_id
    run_directory.mkdir(parents=True, exist_ok=False)

    archived_files = []

    try:
        for source in source_files:
            source = Path(source).resolve()

            if not source.is_file():
                raise FileNotFoundError(
                    f"Archive source does not exist: {source}"
                )

            try:
                relative_source = source.relative_to(project_root)
            except ValueError as exc:
                raise ValueError(
                    f"Source is outside project root: {source}"
                ) from exc

            destination = run_directory / "files" / relative_source
            destination.parent.mkdir(parents=True, exist_ok=True)

            shutil.copy2(source, destination)

            archived_files.append({
                "source_relative_path": str(relative_source),
                "archive_relative_path": str(
                    destination.relative_to(run_directory)
                ),
                "size_bytes": destination.stat().st_size,
                "sha256": sha256_file(destination),
            })

        manifest = {
            "archive_format_version": 1,
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "python": {
                "version": sys.version,
                "implementation": platform.python_implementation(),
                "executable_name": Path(sys.executable).name,
            },
            "platform": {
                "system": platform.system(),
                "release": platform.release(),
                "machine": platform.machine(),
            },
            "packages": _package_versions(),
            "git": _git_metadata(project_root),
            "run_metadata": run_metadata or {},
            "files": archived_files,
        }

        manifest_path = run_directory / "manifest.json"
        temporary_path = run_directory / "manifest.json.tmp"

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(
                manifest,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            file.write("\n")

        temporary_path.replace(manifest_path)

        verification = verify_run_archive(run_directory)

        if not verification["all_valid"]:
            raise RuntimeError(
                "Archive checksum verification failed."
            )

        return {
            "run_directory": run_directory,
            "manifest_path": manifest_path,
            "file_count": len(archived_files),
            "verification": verification,
        }

    except Exception:
        shutil.rmtree(run_directory, ignore_errors=True)
        raise



def refresh_archived_file(
    run_directory: str | Path,
    source_file: str | Path,
    project_root: str | Path,
) -> dict[str, Any]:
    """
    Refresh one archived file and update its manifest checksum.

    The source file must be inside project_root and must already
    have a matching entry in the archive manifest.
    """
    run_directory = Path(run_directory).resolve()
    source_file = Path(source_file).resolve()
    project_root = Path(project_root).resolve()

    try:
        relative_source = source_file.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(
            f"Source is outside project root: {source_file}"
        ) from exc

    if not source_file.is_file():
        raise FileNotFoundError(
            f"Source file does not exist: {source_file}"
        )

    manifest_path = run_directory / "manifest.json"

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Archive manifest not found: {manifest_path}"
        )

    with manifest_path.open(encoding="utf-8") as file:
        manifest = json.load(file)

    matching_records = [
        record
        for record in manifest["files"]
        if record["source_relative_path"] == str(relative_source)
    ]

    if len(matching_records) != 1:
        raise ValueError(
            "Expected exactly one matching archive manifest entry; "
            f"found {len(matching_records)}."
        )

    record = matching_records[0]
    relative_archive_path = Path(record["archive_relative_path"])

    if (
        relative_archive_path.is_absolute()
        or ".." in relative_archive_path.parts
    ):
        raise ValueError("Unsafe archive path in manifest.")

    destination = (run_directory / relative_archive_path).resolve()

    if not destination.is_relative_to(run_directory):
        raise ValueError("Archive destination escapes run directory.")

    if not destination.is_file():
        raise FileNotFoundError(
            f"Archived file does not exist: {destination}"
        )

    temporary_destination = destination.with_name(
        destination.name + ".tmp"
    )

    try:
        shutil.copy2(source_file, temporary_destination)
        temporary_destination.replace(destination)

        record["size_bytes"] = destination.stat().st_size
        record["sha256"] = sha256_file(destination)

        temporary_manifest = manifest_path.with_name(
            manifest_path.name + ".tmp"
        )

        with temporary_manifest.open("w", encoding="utf-8") as file:
            json.dump(
                manifest,
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            file.write("\n")

        temporary_manifest.replace(manifest_path)

    finally:
        temporary_destination.unlink(missing_ok=True)

    verification = verify_run_archive(run_directory)

    if not verification["all_valid"]:
        raise RuntimeError(
            "Archive verification failed after refreshing a file."
        )

    return {
        "source_relative_path": str(relative_source),
        "archive_path": destination,
        "size_bytes": destination.stat().st_size,
        "sha256": sha256_file(destination),
        "verification": verification,
    }


def verify_run_archive(
    run_directory: str | Path,
) -> dict[str, Any]:
    """Verify archived files against their recorded SHA-256 checksums."""
    run_directory = Path(run_directory)

    manifest_path = run_directory / "manifest.json"

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Archive manifest not found: {manifest_path}"
        )

    with manifest_path.open(encoding="utf-8") as file:
        manifest = json.load(file)

    results = []

    for record in manifest["files"]:
        relative_path = Path(record["archive_relative_path"])

        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(
                "Unsafe path detected in archive manifest."
            )

        file_path = (run_directory / relative_path).resolve()

        if not file_path.is_relative_to(run_directory.resolve()):
            raise ValueError(
                "Archive file path escapes the archive directory."
            )

        if not file_path.is_file():
            results.append({
                "path": str(relative_path),
                "valid": False,
                "reason": "missing_file",
            })
            continue

        actual_hash = sha256_file(file_path)
        actual_size = file_path.stat().st_size

        valid = (
            actual_hash == record["sha256"]
            and actual_size == record["size_bytes"]
        )

        results.append({
            "path": str(relative_path),
            "valid": valid,
            "actual_sha256": actual_hash,
            "expected_sha256": record["sha256"],
            "actual_size_bytes": actual_size,
            "expected_size_bytes": record["size_bytes"],
        })

    return {
        "total_files": len(results),
        "valid_files": sum(item["valid"] for item in results),
        "invalid_files": sum(not item["valid"] for item in results),
        "all_valid": all(item["valid"] for item in results),
        "files": results,
    }
