"""Tests for Ridder's root-finding method."""

import math
import pytest

from src.root_finding.ridder import ridder, RidderResult


@pytest.mark.parametrize(
    "function,a,b,expected",
    [
        (lambda x: x - 3, 2, 4, 3.0),
        (lambda x: x**2 - 4, 1, 3, 2.0),
        (lambda x: x**3 - x - 2, 1, 2, 1.5213797068045676),
        (lambda x: math.exp(x) - 3, 0, 2, math.log(3)),
        (lambda x: (x - 2)**3, 1, 3, 2.0),
    ],
)
def test_ridder_finds_benchmark_roots(function, a, b, expected):
    result = ridder(function, a, b)

    assert isinstance(result, RidderResult)
    assert result.converged
    assert result.root == pytest.approx(expected, abs=1e-8)


def test_ridder_handles_reversed_interval():
    result = ridder(lambda x: x**2 - 4, 3, 1)

    assert result.converged
    assert result.root == pytest.approx(2.0)
    assert result.final_interval[0] <= result.final_interval[1]


def test_ridder_handles_exact_left_endpoint():
    result = ridder(lambda x: x - 2, 2, 5)

    assert result.converged
    assert result.status == "exact_left_endpoint"
    assert result.root == 2
    assert result.iterations == 0


def test_ridder_handles_exact_right_endpoint():
    result = ridder(lambda x: x - 5, 2, 5)

    assert result.converged
    assert result.status == "exact_right_endpoint"
    assert result.root == 5
    assert result.iterations == 0


def test_ridder_rejects_non_callable():
    with pytest.raises(TypeError):
        ridder(10, 1, 2)


def test_ridder_rejects_equal_endpoints():
    with pytest.raises(ValueError):
        ridder(lambda x: x - 1, 2, 2)


def test_ridder_rejects_interval_without_sign_change():
    with pytest.raises(ValueError):
        ridder(lambda x: x**2 + 1, -1, 1)


@pytest.mark.parametrize("tolerance", [-1, math.inf, math.nan])
def test_ridder_rejects_invalid_absolute_tolerance(tolerance):
    with pytest.raises(ValueError):
        ridder(lambda x: x - 1, 0, 2, abs_tol=tolerance)


def test_ridder_rejects_zero_tolerances():
    with pytest.raises(ValueError):
        ridder(lambda x: x - 1, 0, 2, abs_tol=0, rel_tol=0)


def test_ridder_rejects_invalid_max_iterations():
    with pytest.raises(ValueError):
        ridder(lambda x: x - 1, 0, 2, max_iterations=0)


def test_ridder_rejects_boolean_max_iterations():
    with pytest.raises(TypeError):
        ridder(lambda x: x - 1, 0, 2, max_iterations=True)


def test_ridder_reports_maximum_iterations():
    result = ridder(
        lambda x: x**3 - x - 2,
        1,
        2,
        abs_tol=1e-30,
        rel_tol=1e-30,
        max_iterations=1,
    )

    assert not result.converged
    assert result.status == "maximum_iterations"
    assert result.iterations == 1


def test_ridder_preserves_ordered_brackets():
    result = ridder(lambda x: x**3 - x - 2, 1, 2)

    assert result.converged

    for step in result.history:
        assert step.left <= step.right


def test_ridder_error_bound_is_conservative():
    result = ridder(lambda x: x**3 - x - 2, 1, 2)

    for step in result.history:
        expected_bound = max(
            abs(step.estimate - step.left),
            abs(step.right - step.estimate),
        )
        assert step.error_bound == pytest.approx(expected_bound)


def test_ridder_handles_large_function_values():
    result = ridder(lambda x: 1e200 * (x - 0.3), 0, 1)

    assert result.converged
    assert result.root == pytest.approx(0.3, abs=1e-10)


def test_ridder_records_function_evaluations():
    result = ridder(lambda x: x**3 - x - 2, 1, 2)

    assert result.function_evaluations >= 2
    assert result.function_evaluations == 2 + 2 * result.iterations
