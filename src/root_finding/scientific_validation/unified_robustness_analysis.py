"""Aggregate robustness metrics across project and SciPy solvers."""

import math
from dataclasses import dataclass
from statistics import mean, pstdev


@dataclass(frozen=True)
class UnifiedRobustnessMetrics:
    """Aggregate reliability and numerical stability metrics."""

    source: str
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
    iteration_samples: int
    average_function_evaluations: float
    average_derivative_evaluations: float
    average_absolute_error: float | None
    worst_absolute_error: float | None
    average_absolute_residual: float | None
    worst_absolute_residual: float | None
    average_normalized_residual: float | None
    worst_normalized_residual: float | None
    root_error_std: float | None
    stagnation_count: int
    iteration_limit_count: int
    execution_error_count: int


def analyze_unified_robustness(unified_runs):
    """Aggregate robustness results by source and numerical method."""

    grouped = {}

    for run in unified_runs:
        for result in run.method_results:
            key = (result.source, result.method)
            grouped.setdefault(key, []).append(result)

    summaries = []

    for (source, method), results in sorted(grouped.items()):
        count = len(results)

        converged = sum(result.converged for result in results)
        validated = sum(
            result.accuracy_validated for result in results
        )
        passed = sum(result.passed for result in results)

        iteration_values = [
            result.iterations
            for result in results
            if result.iterations is not None
        ]

        function_values = [
            result.function_evaluations
            for result in results
            if result.error is None
        ]

        derivative_values = [
            result.derivative_evaluations
            for result in results
            if result.error is None
        ]

        error_values = [
            result.absolute_error
            for result in results
            if result.absolute_error is not None
            and math.isfinite(result.absolute_error)
        ]

        residual_values = [
            result.absolute_residual
            for result in results
            if result.absolute_residual is not None
            and math.isfinite(result.absolute_residual)
        ]

        normalized_values = [
            result.normalized_residual
            for result in results
            if result.normalized_residual is not None
            and math.isfinite(result.normalized_residual)
        ]

        summaries.append(
            UnifiedRobustnessMetrics(
                source=source,
                method=method,
                benchmark_count=count,
                converged_count=converged,
                accuracy_validated_count=validated,
                passed_count=passed,
                failed_count=count - passed,
                convergence_rate=converged / count,
                accuracy_validation_rate=validated / count,
                success_rate=passed / count,
                failure_rate=(count - passed) / count,
                average_iterations=(
                    mean(iteration_values) if iteration_values else None
                ),
                iteration_samples=len(iteration_values),
                average_function_evaluations=(
                    mean(function_values) if function_values else 0.0
                ),
                average_derivative_evaluations=(
                    mean(derivative_values) if derivative_values else 0.0
                ),
                average_absolute_error=(
                    mean(error_values) if error_values else None
                ),
                worst_absolute_error=(
                    max(error_values) if error_values else None
                ),
                average_absolute_residual=(
                    mean(residual_values) if residual_values else None
                ),
                worst_absolute_residual=(
                    max(residual_values) if residual_values else None
                ),
                average_normalized_residual=(
                    mean(normalized_values)
                    if normalized_values else None
                ),
                worst_normalized_residual=(
                    max(normalized_values)
                    if normalized_values else None
                ),
                root_error_std=(
                    pstdev(error_values) if error_values else None
                ),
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
