import json

from src.root_finding.scientific_validation.performance_workflow import (
    run_performance_workflow,
)


def test_performance_workflow_creates_all_artifacts(tmp_path):
    result = run_performance_workflow(
        output_root=tmp_path / "performance"
    )

    assert len(result.benchmark_runs) == 5
    assert len(result.summaries) == 14

    assert result.run_directory.exists()
    assert result.json_path.exists()
    assert result.csv_path.exists()
    assert result.metadata_path.exists()
    assert result.checksum_path.exists()

    assert len(result.figure_paths) == 4
    assert all(path.exists() for path in result.figure_paths)


def test_performance_workflow_metadata(tmp_path):
    result = run_performance_workflow(
        output_root=tmp_path / "performance"
    )

    metadata = json.loads(
        result.metadata_path.read_text(encoding="utf-8")
    )

    experiment = metadata["experiment"]

    assert experiment["type"] == "unified_root_finding_performance"
    assert experiment["benchmark_count"] == 5
    assert experiment["method_summary_count"] == 14
    assert experiment["all_benchmarks_passed"] is True


def test_performance_workflow_exports_fourteen_summaries(tmp_path):
    result = run_performance_workflow(
        output_root=tmp_path / "performance"
    )

    data = json.loads(
        result.json_path.read_text(encoding="utf-8")
    )

    assert len(data) == 14
