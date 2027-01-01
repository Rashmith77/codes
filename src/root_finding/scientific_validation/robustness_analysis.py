"""Aggregate numerical robustness and reliability metrics."""

import statistics
from dataclasses import dataclass


@dataclass(frozen=True)
class RobustnessMethodMetrics:
    """Aggregated reliability metrics for one numerical method."""

    method: str
    benchmark_count: int
    converged_count: int
    accuracy_validated_count: int
    passed_count: int
    failed_count: int
    convergence_rate: float
    accuracy_validation_rate: float
    success_rate: float
    failure_rate: float
    average_iterations: float | None
    average_function_evaluations: float | None
    average_derivative_evaluations: float | None
    average_absolute_error: float | None
    worst_absolute_error: float | None
    average_normalized_residual: float | None
    worst_normalized_residual: float | None
    root_error_std: float | None
    stagnation_count: int
    iteration_limit_count: int
    execution_error_count: int


def _mean(values):
    """Return a mean, or None when no observations are available."""
    return statistics.fmean(values) if values else None


def _population_std(values):
    """Return population standard deviation, or None without observations."""
    return statistics.pstdev(values) if values else None


def analyze_robustness(runs):
    """Aggregate robustness results by numerical method.

    Rates use the total number of benchmark cases as their denominator.
    Evaluation and iteration averages exclude execution errors and
    unavailable observations.
    """

    grouped = {}

    for run in runs:
        for result in run.method_results:
            grouped.setdefault(result.method, []).append(result)

    summaries = []

    for method, results in grouped.items():
        benchmark_count = len(results)

        converged_count = sum(
            result.converged for result in results
        )
        accuracy_count = sum(
            result.accuracy_validated for result in results
        )
        passed_count = sum(
            result.passed for result in results
        )
        failed_count = benchmark_count - passed_count

        valid_results = [
            result for result in results
            if result.error is None
        ]

        iterations = [
            result.iterations for result in valid_results
            if result.iterations is not None
        ]
        function_evaluations = [
            result.function_evaluations for result in valid_results
        ]
        derivative_evaluations = [
            result.derivative_evaluations for result in valid_results
        ]

        absolute_errors = [
            result.absolute_error for result in results
            if result.absolute_error is not None
        ]
        normalized_residuals = [
            result.normalized_residual for result in results
            if result.normalized_residual is not None
        ]

        summaries.append(
            RobustnessMethodMetrics(
                method=method,
                benchmark_count=benchmark_count,
                converged_count=converged_count,
                accuracy_validated_count=accuracy_count,
                passed_count=passed_count,
                failed_count=failed_count,
                convergence_rate=converged_count / benchmark_count,
                accuracy_validation_rate=accuracy_count / benchmark_count,
                success_rate=passed_count / benchmark_count,
                failure_rate=failed_count / benchmark_count,
                average_iterations=_mean(iterations),
                average_function_evaluations=_mean(function_evaluations),
                average_derivative_evaluations=_mean(
                    derivative_evaluations
                ),
                average_absolute_error=_mean(absolute_errors),
                worst_absolute_error=(
                    max(absolute_errors) if absolute_errors else None
                ),
                average_normalized_residual=_mean(
                    normalized_residuals
                ),
                worst_normalized_residual=(
                    max(normalized_residuals)
                    if normalized_residuals else None
                ),
                root_error_std=_population_std(absolute_errors),
                stagnation_count=sum(
                    result.status == "floating_point_limit"
                    for result in results
                ),
                iteration_limit_count=sum(
                    result.status == "maximum_iterations_reached"
                    for result in results
                ),
                execution_error_count=sum(
                    result.status == "execution_error"
                    for result in results
                ),
            )
        )

    return tuple(summaries)
