import math

import pytest

from src.root_finding.brent import brent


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
def test_brent_finds_benchmark_roots(function, a, b, expected):
    result = brent(function, a, b)

    assert result.converged
    assert result.status == "converged"
    assert result.root == pytest.approx(expected, abs=1e-8)
    assert abs(function(result.root)) < 1e-8
    assert result.function_evaluations == result.iterations + 2


def test_brent_accepts_root_at_left_endpoint():
    result = brent(lambda x: x - 2, 2, 5)

    assert result.converged
    assert result.root == 2
    assert result.iterations == 0
    assert result.function_evaluations == 2


def test_brent_accepts_root_at_right_endpoint():
    result = brent(lambda x: x - 5, 2, 5)

    assert result.converged
    assert result.root == 5
    assert result.iterations == 0
    assert result.function_evaluations == 2


def test_brent_rejects_interval_without_sign_change():
    with pytest.raises(ValueError, match="bracket"):
        brent(lambda x: x**2 + 1, -1, 1)


def test_brent_rejects_equal_interval_endpoints():
    with pytest.raises(ValueError, match="different"):
        brent(lambda x: x - 2, 2, 2)


def test_brent_rejects_non_callable_function():
    with pytest.raises(TypeError, match="callable"):
        brent(123, 1, 3)


def test_brent_rejects_non_finite_function_values():
    with pytest.raises(ValueError, match="non-finite"):
        brent(lambda x: float("nan"), -1, 1)


def test_brent_rejects_invalid_tolerances():
    with pytest.raises(ValueError, match="Tolerances"):
        brent(lambda x: x - 2, 1, 3, abs_tol=0, rel_tol=0)


def test_brent_reports_maximum_iterations():
    result = brent(
        lambda x: x**3 - x - 2,
        1,
        2,
        abs_tol=1e-30,
        rel_tol=0,
        max_iterations=1,
    )

    assert not result.converged
    assert result.status == "maximum_iterations_reached"
    assert result.iterations == 1
    assert result.function_evaluations == 3


def test_brent_preserves_sign_changing_bracket():
    function = lambda x: x**3 - x - 2
    result = brent(function, 1, 2)

    for record in result.history:
        left_value = function(record.left)
        right_value = function(record.right)

        assert (left_value > 0) != (right_value > 0) or left_value == 0 or right_value == 0
        assert record.left <= record.estimate <= record.right


def test_brent_history_records_each_iteration():
    result = brent(lambda x: x**3 - x - 2, 1, 2)

    assert len(result.history) == result.iterations
    assert all(item.iteration == i for i, item in enumerate(result.history, 1))
    assert all(
        item.interpolation in {"secant", "inverse_quadratic", "bisection"}
        for item in result.history
    )
