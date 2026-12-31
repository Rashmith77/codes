
"""Tests for scientific root-finding benchmark problems."""

import math

import pytest

from src.root_finding.scientific_validation.benchmarks import (
    BENCHMARKS,
    get_benchmark,
    list_benchmarks,
)


def test_all_expected_benchmarks_are_available():
    assert set(list_benchmarks()) == {
        "linear",
        "quadratic",
        "cubic",
        "exponential",
        "multiple_root",
    }


@pytest.mark.parametrize("name", list(BENCHMARKS))
def test_benchmark_has_valid_configuration(name):
    benchmark = get_benchmark(name)

    assert callable(benchmark.function)
    assert callable(benchmark.derivative)
    assert benchmark.interval[0] < benchmark.interval[1]
    assert math.isfinite(benchmark.reference_root)
    assert math.isfinite(benchmark.initial_guess)


@pytest.mark.parametrize(
    "name",
    ["linear", "quadratic", "cubic", "exponential", "multiple_root"],
)
def test_reference_root_has_small_residual(name):
    benchmark = get_benchmark(name)

    residual = abs(benchmark.function(benchmark.reference_root))

    assert residual < 1e-10


def test_linear_derivative():
    benchmark = get_benchmark("linear")

    assert benchmark.derivative(2.0) == pytest.approx(1.0)


def test_quadratic_derivative():
    benchmark = get_benchmark("quadratic")

    assert benchmark.derivative(2.0) == pytest.approx(4.0)


def test_cubic_derivative():
    benchmark = get_benchmark("cubic")

    assert benchmark.derivative(1.5) == pytest.approx(5.75)


def test_exponential_reference_root():
    benchmark = get_benchmark("exponential")

    assert benchmark.reference_root == pytest.approx(math.log(3.0))


def test_multiple_root_has_zero_derivative_at_root():
    benchmark = get_benchmark("multiple_root")

    assert benchmark.derivative(2.0) == pytest.approx(0.0)


def test_unknown_benchmark_raises_value_error():
    with pytest.raises(ValueError, match="Unknown benchmark"):
        get_benchmark("unknown")


def test_benchmark_records_are_immutable():
    benchmark = get_benchmark("cubic")

    with pytest.raises(AttributeError):
        benchmark.reference_root = 5.0

