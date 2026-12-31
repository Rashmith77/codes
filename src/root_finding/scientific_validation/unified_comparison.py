from dataclasses import dataclass

from .benchmark_runner import run_all_benchmarks
from .scipy_benchmark import run_all_scipy_benchmarks


@dataclass(frozen=True)
class UnifiedMethodResult:
    source: str
    method: str
    root: float | None
    absolute_error: float | None
    absolute_residual: float | None
    iterations: int | None
    function_evaluations: int
    derivative_evaluations: int
    converged: bool
    status: str
    passed: bool
    error: str | None = None


@dataclass(frozen=True)
class UnifiedBenchmarkRun:
    benchmark_id: str
    benchmark_name: str
    reference_root: float
    method_results: tuple[UnifiedMethodResult, ...]
    all_passed: bool


def run_unified_comparison(
    root_tolerance: float = 1e-8,
    residual_tolerance: float = 1e-8,
    **kwargs,
) -> tuple[UnifiedBenchmarkRun, ...]:
    """Combine project and SciPy benchmark results for direct comparison."""

    project_runs = run_all_benchmarks(
        root_tolerance=root_tolerance,
        residual_tolerance=residual_tolerance,
        **kwargs,
    )
    scipy_runs = run_all_scipy_benchmarks(
        root_tolerance=root_tolerance,
        residual_tolerance=residual_tolerance,
        **kwargs,
    )

    project_by_id = {run.benchmark_id: run for run in project_runs}
    scipy_by_id = {run.benchmark_id: run for run in scipy_runs}

    if project_by_id.keys() != scipy_by_id.keys():
        raise ValueError(
            "Project and SciPy benchmark sets do not match."
        )

    unified_runs = []

    for benchmark_id, project_run in project_by_id.items():
        scipy_run = scipy_by_id[benchmark_id]

        if project_run.reference_root != scipy_run.reference_root:
            raise ValueError(
                f"Reference roots differ for benchmark {benchmark_id!r}."
            )

        results = []

        for result in project_run.method_results:
            results.append(
                UnifiedMethodResult(
                    source="project",
                    method=result.method,
                    root=result.root,
                    absolute_error=result.absolute_error,
                    absolute_residual=result.absolute_residual,
                    iterations=result.iterations,
                    function_evaluations=result.function_evaluations,
                    derivative_evaluations=result.derivative_evaluations,
                    converged=result.converged,
                    status=result.status,
                    passed=result.passed,
                    error=result.error,
                )
            )

        for result in scipy_run.method_results:
            passed = (
                result.converged
                and result.absolute_error is not None
                and result.absolute_residual is not None
                and result.absolute_error <= root_tolerance
                and result.absolute_residual <= residual_tolerance
            )

            results.append(
                UnifiedMethodResult(
                    source="scipy",
                    method=result.method,
                    root=result.root,
                    absolute_error=result.absolute_error,
                    absolute_residual=result.absolute_residual,
                    iterations=result.iterations,
                    function_evaluations=result.function_evaluations,
                    derivative_evaluations=result.derivative_evaluations,
                    converged=result.converged,
                    status=result.status,
                    passed=passed,
                    error=result.error,
                )
            )

        method_results = tuple(results)

        unified_runs.append(
            UnifiedBenchmarkRun(
                benchmark_id=benchmark_id,
                benchmark_name=project_run.benchmark_name,
                reference_root=project_run.reference_root,
                method_results=method_results,
                all_passed=all(result.passed for result in method_results),
            )
        )

    return tuple(unified_runs)
