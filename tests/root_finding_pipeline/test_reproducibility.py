import json

from src.root_finding_pipeline.reproducibility import (
    calculate_sha256,
    collect_environment_metadata,
    create_checksum_manifest,
    export_environment_metadata,
    verify_checksum_manifest,
)


def test_environment_metadata_contains_runtime_information():
    metadata = collect_environment_metadata()

    assert metadata["python_version"]
    assert metadata["python_executable"]
    assert metadata["platform"]
    assert "numpy" in metadata["packages"]


def test_environment_metadata_export(tmp_path):
    metadata = collect_environment_metadata()
    output = tmp_path / "data" / "environment.json"

    export_environment_metadata(metadata, output)

    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert loaded["python_version"] == metadata["python_version"]


def test_sha256_digest_is_deterministic(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("reproducible experiment", encoding="utf-8")

    first = calculate_sha256(file_path)
    second = calculate_sha256(file_path)

    assert first == second
    assert len(first) == 64


def test_checksum_manifest_verifies_files(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "sample.txt").write_text(
        "original content",
        encoding="utf-8",
    )

    manifest = create_checksum_manifest(tmp_path)
    results = verify_checksum_manifest(tmp_path)

    assert manifest.is_file()
    assert results["data/sample.txt"] is True


def test_checksum_detects_modified_file(tmp_path):
    sample = tmp_path / "sample.txt"
    sample.write_text("original content", encoding="utf-8")

    create_checksum_manifest(tmp_path)

    sample.write_text("modified content", encoding="utf-8")

    results = verify_checksum_manifest(tmp_path)

    assert results["sample.txt"] is False
