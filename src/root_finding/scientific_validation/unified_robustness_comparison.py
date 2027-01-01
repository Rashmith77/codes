"""Unified comparison of project and SciPy robustness experiments."""

from dataclasses import dataclass

from .robustness_runner import run_all_robustness_benchmarks
from .scipy_robustness_runner import run_all_scipy_robustness_benchmarks


@dataclass(frozen=True)
class UnifiedRobustnessMethodResult:
    """Comparable result from one project or SciPy robustness solver."""

    source: str
    method: str
    root: float | None
    absolute_error: float | None
    absolute_residual: float | None
    normalized_residual: float | None
    iterations: int | None
    function_evaluations: int
    derivative_evaluations: int
    converged: bool
    accuracy_validated: bool
    status: str
    passed: bool
    error: str | None = None


@dataclass(frozen=True)
class UnifiedRobustnessRun:
    """Combined project and SciPy results for one stress benchmark."""

    benchmark_id: str
    benchmark_name: str
    stress_category: str
    reference_root: float
    method_results: tuple[UnifiedRobustnessMethodResult, ...]
    all_passed: bool


def _convert_project_result(result):
    return UnifiedRobustnessMethodResult(
        source="Project",
        method=result.method,
        root=result.root,
        absolute_error=result.absolute_error,
        absolute_residual=result.absolute_residual,
        normalized_residual=result.normalized_residual,
        iterations=result.iterations,
        function_evaluations=result.function_evaluations,
        derivative_evaluations=result.derivative_evaluations,
        converged=result.converged,
        accuracy_validated=result.accuracy_validated,
        status=result.status,
        passed=result.passed,
        error=result.error,
    )


def _convert_scipy_result(result):
    return UnifiedRobustnessMethodResult(
        source="SciPy/Reference",
        method=result.method,
        root=result.root,
        absolute_error=result.absolute_error,
        absolute_residual=result.absolute_residual,
        normalized_residual=result.normalized_residual,
        iterations=result.iterations,
        function_evaluations=result.function_evaluations,
        derivative_evaluations=result.derivative_evaluations,
        converged=result.converged,
        accuracy_validated=result.accuracy_validated,
        status=result.status,
        passed=result.passed,
        error=result.error,
    )


def run_unified_robustness_comparison(
    abs_tol=1e-12,
    rel_tol=1e-12,
    root_tolerance=1e-8,
    residual_tolerance=1e-8,
    max_iterations=1000,
):
    """Run and combine project and SciPy robustness experiments."""

    kwargs = {
        "abs_tol": abs_tol,
        "rel_tol": rel_tol,
        "root_tolerance": root_tolerance,
        "residual_tolerance": residual_tolerance,
        "max_iterations": max_iterations,
    }

    project_runs = run_all_robustness_benchmarks(**kwargs)
    scipy_runs = run_all_scipy_robustness_benchmarks(**kwargs)

    project_by_id = {run.benchmark_id: run for run in project_runs}
    scipy_by_id = {run.benchmark_id: run for run in scipy_runs}

    if set(project_by_id) != set(scipy_by_id):
        raise ValueError("Project and SciPy benchmark sets do not match.")

    unified_runs = []

    for benchmark_id in project_by_id:
        project_run = project_by_id[benchmark_id]
        scipy_run = scipy_by_id[benchmark_id]

        if project_run.reference_root != scipy_run.reference_root:
            raise ValueError(
                f"Reference roots do not match for {benchmark_id}."
            )

        if project_run.stress_category != scipy_run.stress_category:
            raise ValueError(
                f"Stress categories do not match for {benchmark_id}."
            )

        method_results = tuple(
            _convert_project_result(result)
            for result in project_run.method_results
        ) + tuple(
            _convert_scipy_result(result)
            for result in scipy_run.method_results
        )

        unified_runs.append(
            UnifiedRobustnessRun(
                benchmark_id=benchmark_id,
                benchmark_name=project_run.benchmark_name,
                stress_category=project_run.stress_category,
                reference_root=project_run.reference_root,
                method_results=method_results,
                all_passed=all(result.passed for result in method_results),
            )
        )

    return tuple(unified_runs)
