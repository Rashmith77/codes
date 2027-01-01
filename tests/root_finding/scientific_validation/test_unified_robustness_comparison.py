"""Tests for unified project and SciPy robustness comparisons."""

import pytest

from src.root_finding.scientific_validation.unified_robustness_comparison import (
    UnifiedRobustnessMethodResult,
    UnifiedRobustnessRun,
    run_unified_robustness_comparison,
)


@pytest.fixture(scope="module")
def unified_runs():
    return run_unified_robustness_comparison()


def test_returns_eight_benchmarks(unified_runs):
    assert len(unified_runs) == 8


def test_each_benchmark_contains_fourteen_results(unified_runs):
    for run in unified_runs:
        assert len(run.method_results) == 14


def test_each_benchmark_has_both_sources(unified_runs):
    for run in unified_runs:
        sources = {result.source for result in run.method_results}
        assert sources == {"Project", "SciPy/Reference"}


def test_each_result_uses_unified_dataclass(unified_runs):
    for run in unified_runs:
        assert isinstance(run, UnifiedRobustnessRun)
        for result in run.method_results:
            assert isinstance(result, UnifiedRobustnessMethodResult)


def test_project_and_scipy_results_are_preserved(unified_runs):
    for run in unified_runs:
        project_results = [
            result for result in run.method_results
            if result.source == "Project"
        ]
        scipy_results = [
            result for result in run.method_results
            if result.source == "SciPy/Reference"
        ]

        assert len(project_results) == 7
        assert len(scipy_results) == 7

        for result in run.method_results:
            assert result.function_evaluations >= 0
            assert result.derivative_evaluations >= 0


def test_regula_falsi_failures_are_preserved(unified_runs):
    first = next(
        run for run in unified_runs
        if run.benchmark_id == "R01_multiple_root"
    )
    result = next(
        result for result in first.method_results
        if result.source == "Project"
        and result.method == "Regula Falsi"
    )

    assert result.passed is False
    assert result.status == "maximum_iterations_reached"

    oscillatory = next(
        run for run in unified_runs
        if run.benchmark_id == "R08_oscillatory"
    )
    result = next(
        result for result in oscillatory.method_results
        if result.source == "SciPy/Reference"
        and result.method == "Regula Falsi (reference)"
    )

    assert result.passed is False
    assert result.status == "floating_point_limit"


def test_scipy_fixed_point_has_evaluation_counts(unified_runs):
    for run in unified_runs:
        result = next(
            result for result in run.method_results
            if result.method == "Fixed-Point (SciPy)"
        )
        assert result.function_evaluations > 0
        assert result.iterations is None


def test_unified_results_have_consistent_reference_roots(unified_runs):
    for run in unified_runs:
        assert all(
            result.root is None
            or result.absolute_error is not None
            for result in run.method_results
        )
