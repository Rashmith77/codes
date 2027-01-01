import math

import pytest

from src.root_finding.scientific_validation.robustness_benchmarks import (
    ROBUSTNESS_BENCHMARKS,
    get_robustness_benchmark,
    list_robustness_benchmarks,
)


def test_eight_robustness_cases_are_registered():
    assert len(list_robustness_benchmarks()) == 8
    assert len(ROBUSTNESS_BENCHMARKS) == 8


@pytest.mark.parametrize("benchmark_id", list_robustness_benchmarks())
def test_each_case_has_finite_reference_data_and_valid_bracket(benchmark_id):
    case = get_robustness_benchmark(benchmark_id)
    left, right = case.interval

    assert left < right
    assert left <= case.reference_root <= right
    assert math.isfinite(case.reference_root)
    assert math.isfinite(case.function(left))
    assert math.isfinite(case.function(right))

    assert (
        case.function(left) == 0
        or case.function(right) == 0
        or math.copysign(1.0, case.function(left))
        != math.copysign(1.0, case.function(right))
    )


@pytest.mark.parametrize("benchmark_id", list_robustness_benchmarks())
def test_each_case_has_consistent_reference_root(benchmark_id):
    case = get_robustness_benchmark(benchmark_id)
    assert abs(case.function(case.reference_root)) <= 1e-12


@pytest.mark.parametrize("benchmark_id", list_robustness_benchmarks())
def test_each_case_has_finite_derivative_at_reference_root(benchmark_id):
    case = get_robustness_benchmark(benchmark_id)
    assert math.isfinite(case.derivative(case.reference_root))


@pytest.mark.parametrize("benchmark_id", list_robustness_benchmarks())
def test_fixed_point_mapping_has_reference_root_as_fixed_point(benchmark_id):
    case = get_robustness_benchmark(benchmark_id)
    assert case.fixed_point_mapping(case.reference_root) == pytest.approx(
        case.reference_root, abs=1e-12
    )


def test_unknown_robustness_benchmark_raises_value_error():
    with pytest.raises(ValueError, match="Unknown robustness benchmark"):
        get_robustness_benchmark("R99_missing")
