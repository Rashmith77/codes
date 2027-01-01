from dataclasses import dataclass
from statistics import fmean


@dataclass(frozen=True)
class MethodPerformance:
    source: str
    method: str
    benchmark_count: int
    passed_count: int
    success_rate: float
    average_iterations: float | None
    iteration_samples: int
    average_function_evaluations: float
    average_derivative_evaluations: float
    average_absolute_error: float | None
    average_absolute_residual: float | None


def analyze_unified_performance(benchmark_runs):
    """Calculate aggregate performance metrics for each source and method."""

    grouped_results = {}

    for run in benchmark_runs:
        for result in run.method_results:
            key = (result.source, result.method)
            grouped_results.setdefault(key, []).append(result)

    summaries = []

    for (source, method), results in sorted(grouped_results.items()):
        iterations = [
            result.iterations
            for result in results
            if result.iterations is not None
        ]

        errors = [
            result.absolute_error
            for result in results
            if result.absolute_error is not None
        ]

        residuals = [
            result.absolute_residual
            for result in results
            if result.absolute_residual is not None
        ]

        passed_count = sum(bool(result.passed) for result in results)

        summaries.append(
            MethodPerformance(
                source=source,
                method=method,
                benchmark_count=len(results),
                passed_count=passed_count,
                success_rate=passed_count / len(results),
                average_iterations=(
                    fmean(iterations) if iterations else None
                ),
                iteration_samples=len(iterations),
                average_function_evaluations=fmean(
                    result.function_evaluations for result in results
                ),
                average_derivative_evaluations=fmean(
                    result.derivative_evaluations for result in results
                ),
                average_absolute_error=(
                    fmean(errors) if errors else None
                ),
                average_absolute_residual=(
                    fmean(residuals) if residuals else None
                ),
            )
        )

    return tuple(summaries)
