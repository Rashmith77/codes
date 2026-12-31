"""Tests for benchmark export and comparative analysis."""

import csv
import json
from dataclasses import replace

import pytest

from src.root_finding.scientific_validation.benchmark_runner import (
    run_all_benchmarks,
    run_benchmark,
)
from src.root_finding.scientific_validation.benchmark_reporting import (
    BenchmarkEfficiency,
    analyze_benchmark_efficiency,
    export_benchmark_csv,
    export_benchmark_json,
    export_efficiency_csv,
)


@pytest.fixture
def benchmark_runs():
    return run_all_benchmarks()


def test_json_export_creates_file_and_parent_directories(
    benchmark_runs, tmp_path
):
    output = tmp_path / "nested" / "benchmarks.json"

    returned_path = export_benchmark_json(benchmark_runs, output)

    assert returned_path == output
    assert output.exists()

    data = json.loads(output.read_text(encoding="utf-8"))
    assert len(data) == 5
    assert data[0]["benchmark_id"] == "linear"
    assert len(data[0]["method_results"]) == 7


def test_json_export_preserves_solver_histories(benchmark_runs, tmp_path):
    output = tmp_path / "benchmarks.json"
    export_benchmark_json(benchmark_runs, output)

    data = json.loads(output.read_text(encoding="utf-8"))
    first_result = data[0]["method_results"][0]

    assert "history" in first_result
    assert len(first_result["history"]) > 0
    assert "solver_result" in first_result


def test_csv_export_contains_all_35_method_results(
    benchmark_runs, tmp_path
):
    output = tmp_path / "benchmarks.csv"
    export_benchmark_csv(benchmark_runs, output)

    with output.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 35
    assert rows[0]["benchmark_id"] == "linear"
    assert rows[0]["method"] == "Bisection"
    assert rows[0]["passed"] == "True"


def test_csv_export_contains_required_columns(benchmark_runs, tmp_path):
    output = tmp_path / "benchmarks.csv"
    export_benchmark_csv(benchmark_runs, output)

    with output.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames

    expected = {
        "benchmark_id",
        "benchmark_name",
        "reference_root",
        "method",
        "root",
        "absolute_error",
        "absolute_residual",
        "iterations",
        "function_evaluations",
        "derivative_evaluations",
        "converged",
        "status",
        "passed",
        "error",
    }

    assert set(fields) == expected


def test_efficiency_analysis_returns_one_summary_per_benchmark(
    benchmark_runs,
):
    summaries = analyze_benchmark_efficiency(benchmark_runs)

    assert len(summaries) == 5
    assert all(isinstance(item, BenchmarkEfficiency) for item in summaries)


def test_efficiency_analysis_selects_only_passing_methods():
    report = run_benchmark("cubic")

    failed_results = tuple(
        replace(result, passed=False)
        for result in report.method_results
    )
    modified_report = replace(report, method_results=failed_results)

    summary = analyze_benchmark_efficiency((modified_report,))[0]

    assert summary.best_method is None
    assert summary.function_evaluations is None
    assert summary.iterations is None
    assert summary.passing_methods == 0
    assert summary.total_methods == 7


def test_efficiency_analysis_uses_function_evaluations_first(
    benchmark_runs,
):
    summaries = analyze_benchmark_efficiency(benchmark_runs)

    for summary, report in zip(summaries, benchmark_runs):
        passing = [item for item in report.method_results if item.passed]

        if passing:
            expected = min(
                passing,
                key=lambda item: (
                    item.function_evaluations,
                    item.iterations,
                ),
            )
            assert summary.best_method == expected.method
            assert summary.function_evaluations == expected.function_evaluations
            assert summary.iterations == expected.iterations


def test_efficiency_csv_export(benchmark_runs, tmp_path):
    output = tmp_path / "efficiency.csv"
    returned_path = export_efficiency_csv(benchmark_runs, output)

    assert returned_path == output
    assert output.exists()

    with output.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 5
    assert rows[0]["benchmark_id"] == "linear"
    assert rows[0]["best_method"]


@pytest.mark.parametrize(
    "exporter",
    [
        export_benchmark_json,
        export_benchmark_csv,
        export_efficiency_csv,
    ],
)
def test_exporters_reject_empty_runs(exporter, tmp_path):
    with pytest.raises(ValueError, match="must not be empty"):
        exporter((), tmp_path / "output")


def test_exporters_reject_invalid_run_objects(tmp_path):
    with pytest.raises(TypeError, match="BenchmarkRun-like"):
        export_benchmark_json((object(),), tmp_path / "output.json")

    with pytest.raises(TypeError, match="BenchmarkRun-like"):
        export_benchmark_csv((object(),), tmp_path / "output.csv")


def test_efficiency_analysis_rejects_empty_runs():
    with pytest.raises(ValueError, match="must not be empty"):
        analyze_benchmark_efficiency(())


def test_efficiency_analysis_handles_no_method_results():
    report = replace(
        run_benchmark("linear"),
        method_results=(),
        all_passed=False,
    )

    summary = analyze_benchmark_efficiency((report,))[0]

    assert summary.best_method is None
    assert summary.passing_methods == 0
    assert summary.total_methods == 0
