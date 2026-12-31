"""Tests for numerical convergence analysis."""

import math

import pytest

from src.root_finding.scientific_validation.convergence_analysis import (
    ConvergenceAnalysis,
    estimate_convergence_order,
    classify_convergence,
    analyze_convergence,
)


def test_quadratic_convergence():
    errors = [0.1, 0.01, 0.0001, 1e-8]
    assert estimate_convergence_order(errors) == pytest.approx(2.0)


def test_linear_convergence():
    errors = [0.1, 0.01, 0.001, 0.0001]
    assert estimate_convergence_order(errors) == pytest.approx(1.0)


def test_insufficient_errors():
    assert estimate_convergence_order([0.1, 0.01]) is None


def test_zero_errors_are_skipped():
    assert estimate_convergence_order([0.1, 0.0, 0.01]) is None


def test_classify_linear_convergence():
    assert classify_convergence(1.0) == "linear"


def test_classify_quadratic_convergence():
    assert classify_convergence(2.0) == "quadratic"


def test_classify_superlinear_convergence():
    assert classify_convergence(1.618) == "superlinear"


def test_classify_sublinear_convergence():
    assert classify_convergence(0.5) == "sublinear"


def test_classify_insufficient_data():
    assert classify_convergence(None) == "insufficient_data"


def test_analyze_quadratic_convergence():
    result = analyze_convergence([0.1, 0.01, 0.0001, 1e-8])

    assert isinstance(result, ConvergenceAnalysis)
    assert result.convergence_order == pytest.approx(2.0)
    assert result.classification == "quadratic"
    assert len(result.observed_orders) == 2


def test_analysis_record_is_immutable():
    result = analyze_convergence([0.1, 0.01, 0.0001])

    with pytest.raises(AttributeError):
        result.classification = "linear"


@pytest.mark.parametrize(
    "errors",
    [
        [math.nan],
        [math.inf],
        [-0.1],
        [0.1, math.nan],
    ],
)
def test_invalid_errors_are_rejected(errors):
    with pytest.raises(ValueError):
        estimate_convergence_order(errors)


@pytest.mark.parametrize(
    "errors",
    [
        [True],
        ["0.1"],
        [None],
    ],
)
def test_non_numeric_errors_are_rejected(errors):
    with pytest.raises(TypeError):
        estimate_convergence_order(errors)


def test_invalid_short_sequence_is_still_validated():
    with pytest.raises(ValueError):
        estimate_convergence_order([math.nan])


def test_analysis_rejects_invalid_input_type():
    with pytest.raises(TypeError):
        analyze_convergence("invalid")
