from pathlib import Path

from src.scientific_validation_pipeline import (
    run_scientific_validation_analysis,
)
from src.root_finding_pipeline.reproducibility import (
    verify_checksum_manifest,
)


def test_pipeline_creates_expected_artifacts(tmp_path):
    result = run_scientific_validation_analysis(
        output_root=tmp_path / "runs"
    )

    run_directory = result["run_directory"]

    assert run_directory.is_dir()
    assert result["json_path"].is_file()
    assert result["csv_path"].is_file()
    assert result["efficiency_path"].is_file()
    assert result["metadata_path"].is_file()
    assert result["report_path"].is_file()
    assert result["checksum_path"].is_file()

    assert len(result["benchmark_runs"]) == 5

    figures = run_directory / "figures"

    assert len(list(figures.glob("*.png"))) == 5
    assert len(list(figures.glob("*.html"))) == 5


def test_pipeline_checksum_manifest_verifies(tmp_path):
    result = run_scientific_validation_analysis(
        output_root=tmp_path / "runs"
    )

    checks = verify_checksum_manifest(result["run_directory"])

    assert checks
    assert all(checks.values())


def test_pipeline_creates_separate_run_archives(tmp_path):
    output_root = tmp_path / "runs"

    first = run_scientific_validation_analysis(output_root)
    second = run_scientific_validation_analysis(output_root)

    assert first["run_directory"] != second["run_directory"]
    assert first["run_directory"].is_dir()
    assert second["run_directory"].is_dir()


def test_pipeline_returns_all_benchmark_results(tmp_path):
    result = run_scientific_validation_analysis(
        output_root=tmp_path / "runs"
    )

    runs = result["benchmark_runs"]

    assert len(runs) == 5

    for benchmark in runs:
        assert len(benchmark.method_results) == 5
        assert all(item.passed for item in benchmark.method_results)
