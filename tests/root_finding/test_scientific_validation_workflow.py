"""Tests for the unified scientific-validation workflow."""

import pytest

from src.root_finding.scientific_validation import (
    ScientificValidationReport,
    run_scientific_validation,
)


def test_complete_workflow():
    report = run_scientific_validation(
        "cubic",
        {
            "Newton": 1.5213797068045676,
            "Secant": 1.5213797068,
        },
        convergence_errors={
            "Newton": [0.1, 0.01, 0.0001, 1e-8],
        },
    )

    assert isinstance(report, ScientificValidationReport)
    assert report.benchmark_name == "cubic"
    assert report.all_passed
    assert len(report.method_reports) == 2


def test_error_metrics_are_included():
    report = run_scientific_validation(
        "linear",
        {"Newton": 3.0},
    )

    metrics = report.method_reports[0].error_metrics

    assert metrics.absolute_error == 0
    assert metrics.absolute_residual == 0


def test_convergence_analysis_is_optional():
    report = run_scientific_validation(
        "linear",
        {"Newton": 3.0},
    )

    assert report.method_reports[0].convergence_analysis is None


def test_convergence_analysis_is_included_when_supplied():
    report = run_scientific_validation(
        "cubic",
        {"Newton": 1.5213797068045676},
        convergence_errors={
            "Newton": [0.1, 0.01, 0.0001, 1e-8],
        },
    )

    convergence = report.method_reports[0].convergence_analysis

    assert convergence is not None
    assert convergence.classification == "quadratic"


def test_inaccurate_method_fails_workflow():
    report = run_scientific_validation(
        "linear",
        {"Newton": 3.5},
    )

    assert not report.all_passed
    assert not report.method_reports[0].cross_validation.passed


def test_unknown_benchmark_is_rejected():
    with pytest.raises(ValueError):
        run_scientific_validation("unknown", {"Newton": 2.0})


def test_invalid_approximations_are_rejected():
    with pytest.raises(TypeError):
        run_scientific_validation("linear", [3.0])


def test_unknown_convergence_method_is_rejected():
    with pytest.raises(ValueError):
        run_scientific_validation(
            "linear",
            {"Newton": 3.0},
            convergence_errors={"Secant": [0.1, 0.01, 0.001]},
        )


def test_invalid_convergence_errors_type_is_rejected():
    with pytest.raises(TypeError):
        run_scientific_validation(
            "linear",
            {"Newton": 3.0},
            convergence_errors=[0.1, 0.01],
        )


def test_workflow_report_is_immutable():
    report = run_scientific_validation(
        "linear",
        {"Newton": 3.0},
    )

    with pytest.raises(AttributeError):
        report.all_passed = False
