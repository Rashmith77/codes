"""Run project root-finding solvers against numerical robustness cases."""

import math
import sys
from dataclasses import dataclass

from ..bisection import bisection
from ..regula_falsi import regula_falsi
from ..fixed_point import fixed_point
from ..newton_raphson import newton_raphson
from ..secant import secant
from ..brent import brent
from ..ridder import ridder

from .robustness_benchmarks import (
    get_robustness_benchmark,
    list_robustness_benchmarks,
)


@dataclass(frozen=True)
class RobustnessMethodResult:
    """Results and validation metrics for one solver and stress case."""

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
    error: str | None
    history: tuple


@dataclass(frozen=True)
class RobustnessRun:
    """Results for all project solvers on one robustness benchmark."""

    benchmark_id: str
    benchmark_name: str
    stress_category: str
    reference_root: float
    method_results: tuple[RobustnessMethodResult, ...]
    all_passed: bool


def run_robustness_benchmark(
    benchmark_id,
    abs_tol=1e-12,
    rel_tol=1e-12,
    root_tolerance=1e-8,
    residual_tolerance=1e-8,
    max_iterations=1000,
):
    """Run all seven project solvers against one robustness case.

    Validation uses both absolute root error and a residual normalized
    by the maximum absolute endpoint function value.
    """

    for name, value in (
        ("abs_tol", abs_tol),
        ("rel_tol", rel_tol),
        ("root_tolerance", root_tolerance),
        ("residual_tolerance", residual_tolerance),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real number.")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")

    if abs_tol == 0 and rel_tol == 0:
        raise ValueError("At least one solver tolerance must be positive.")

    if root_tolerance == 0 or residual_tolerance == 0:
        raise ValueError("Validation tolerances must be positive.")

    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be an integer.")

    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive.")

    benchmark = get_robustness_benchmark(benchmark_id)
    function = benchmark.function
    left, right = benchmark.interval

    endpoint_scale = max(
        abs(function(left)),
        abs(function(right)),
        sys.float_info.min,
    )
    raw_residual_tolerance = residual_tolerance * endpoint_scale

    results = []

    def execute(method, solver):
        """Execute one solver and preserve failures independently."""

        try:
            result = solver()

            root = float(result.root)
            if not math.isfinite(root):
                raise ArithmeticError("Solver returned a non-finite root.")

            residual = abs(function(root))
            error = abs(root - benchmark.reference_root)
            normalized_residual = residual / endpoint_scale

            native_converged = bool(result.converged)
            accuracy_validated = (
                error <= root_tolerance
                and normalized_residual <= residual_tolerance
            )
            passed = native_converged and accuracy_validated

            status = result.status
            if native_converged and not passed:
                status = "validation_failed"

            results.append(
                RobustnessMethodResult(
                    method=method,
                    root=root,
                    absolute_error=error,
                    absolute_residual=residual,
                    normalized_residual=normalized_residual,
                    iterations=result.iterations,
                    function_evaluations=result.function_evaluations,
                    derivative_evaluations=getattr(
                        result, "derivative_evaluations", 0
                    ),
                    converged=native_converged,
                    accuracy_validated=accuracy_validated,
                    status=status,
                    passed=passed,
                    error=None,
                    history=tuple(result.history),
                )
            )

        except Exception as exc:
            results.append(
                RobustnessMethodResult(
                    method=method,
                    root=None,
                    absolute_error=None,
                    absolute_residual=None,
                    normalized_residual=None,
                    iterations=None,
                    function_evaluations=0,
                    derivative_evaluations=0,
                    converged=False,
                    accuracy_validated=False,
                    status="execution_error",
                    passed=False,
                    error=f"{type(exc).__name__}: {exc}",
                    history=(),
                )
            )

    def bracket_solver(solver):
        return lambda: solver(
            function,
            left,
            right,
            abs_tol=abs_tol,
            rel_tol=rel_tol,
            max_iterations=max_iterations,
        )

    configurations = (
        (
            "Bisection",
            bracket_solver(bisection),
        ),
        (
            "Regula Falsi",
            bracket_solver(regula_falsi),
        ),
        (
            "Fixed-Point",
            lambda: fixed_point(
                benchmark.fixed_point_mapping,
                benchmark.initial_guess,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
                max_iterations=max_iterations,
            ),
        ),
        (
            "Newton-Raphson",
            lambda: newton_raphson(
                function,
                benchmark.initial_guess,
                df=benchmark.derivative,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
                residual_tol=raw_residual_tolerance,
                max_iterations=max_iterations,
            ),
        ),
        (
            "Secant",
            lambda: secant(
                function,
                benchmark.secant_guesses[0],
                benchmark.secant_guesses[1],
                abs_tol=abs_tol,
                rel_tol=rel_tol,
                residual_tol=raw_residual_tolerance,
                max_iterations=max_iterations,
            ),
        ),
        (
            "Brent",
            bracket_solver(brent),
        ),
        (
            "Ridder",
            bracket_solver(ridder),
        ),
    )

    for method, solver in configurations:
        execute(method, solver)

    method_results = tuple(results)

    return RobustnessRun(
        benchmark_id=benchmark_id,
        benchmark_name=benchmark.name,
        stress_category=benchmark.stress_category,
        reference_root=benchmark.reference_root,
        method_results=method_results,
        all_passed=all(item.passed for item in method_results),
    )


def run_all_robustness_benchmarks(**kwargs):
    """Run all project solvers against every registered stress case."""

    return tuple(
        run_robustness_benchmark(benchmark_id, **kwargs)
        for benchmark_id in list_robustness_benchmarks()
    )
