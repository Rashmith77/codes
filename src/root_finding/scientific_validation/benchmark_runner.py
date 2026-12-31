"""Automated benchmark execution for root-finding methods."""

import math
from dataclasses import dataclass

from src.root_finding.bisection import bisection
from src.root_finding.regula_falsi import regula_falsi
from src.root_finding.fixed_point import fixed_point
from src.root_finding.newton_raphson import newton_raphson
from src.root_finding.secant import secant
from src.root_finding.brent import brent
from src.root_finding.ridder import ridder

from .benchmarks import get_benchmark, list_benchmarks


@dataclass(frozen=True)
class BenchmarkMethodResult:
    """Result of running one method on one benchmark."""

    method: str
    root: float | None
    absolute_error: float | None
    absolute_residual: float | None
    iterations: int
    function_evaluations: int
    derivative_evaluations: int
    converged: bool
    status: str
    passed: bool
    history: tuple
    solver_result: object | None
    error: str | None = None


@dataclass(frozen=True)
class BenchmarkRun:
    """Complete benchmark execution report."""

    benchmark_id: str
    benchmark_name: str
    reference_root: float
    method_results: tuple[BenchmarkMethodResult, ...]
    all_passed: bool


def _fixed_point_mapping(benchmark_id, function):
    """Return a contractive fixed-point mapping for a benchmark."""

    relaxation_factors = {
        "linear": 0.5,
        "quadratic": 0.2,
        "cubic": 0.1,
        "exponential": 0.2,
    }

    if benchmark_id in relaxation_factors:
        factor = relaxation_factors[benchmark_id]
        return lambda x: x - factor * function(x)

    if benchmark_id == "multiple_root":
        # Since f(x) = (x - 2)^3, its real cube root is x - 2.
        # This produces a contraction with factor 0.5.
        def mapping(x):
            value = function(x)
            cube_root = math.copysign(abs(value) ** (1.0 / 3.0), value)
            return x - 0.5 * cube_root

        return mapping

    raise ValueError(
        f"No fixed-point mapping configured for '{benchmark_id}'."
    )


def run_benchmark(
    benchmark_id,
    root_tolerance=1e-8,
    residual_tolerance=1e-8,
    abs_tol=1e-12,
    rel_tol=1e-12,
    max_iterations=1000,
):
    """Run all seven root-finding methods on one benchmark."""

    for name, value in (
        ("root_tolerance", root_tolerance),
        ("residual_tolerance", residual_tolerance),
        ("abs_tol", abs_tol),
        ("rel_tol", rel_tol),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real number.")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")

    if root_tolerance == 0 or residual_tolerance == 0:
        raise ValueError("Validation tolerances must be positive.")

    if abs_tol == 0 and rel_tol == 0:
        raise ValueError("At least one solver tolerance must be positive.")

    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be an integer.")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive.")

    benchmark = get_benchmark(benchmark_id)
    function = benchmark.function

    fixed_mapping = _fixed_point_mapping(benchmark_id, function)

    configurations = (
        (
            "Bisection",
            lambda: bisection(
                function,
                *benchmark.interval,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
                max_iterations=max_iterations,
            ),
        ),
        (
            "Regula Falsi",
            lambda: regula_falsi(
                function,
                *benchmark.interval,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
                max_iterations=max_iterations,
            ),
        ),
        (
            "Fixed-Point",
            lambda: fixed_point(
                fixed_mapping,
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
                residual_tol=residual_tolerance,
                max_iterations=max_iterations,
            ),
        ),
        (
            "Secant",
            lambda: secant(
                function,
                *benchmark.secant_guesses,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
                residual_tol=residual_tolerance,
                max_iterations=max_iterations,
            ),
        ),
        (
            "Brent",
            lambda: brent(
                function,
                *benchmark.interval,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
                max_iterations=max_iterations,
            ),
        ),
        (
            "Ridder",
            lambda: ridder(
                function,
                *benchmark.interval,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
                max_iterations=max_iterations,
            ),
        ),
    )

    method_results = []

    for method_name, execute in configurations:
        try:
            result = execute()
            root = result.root

            absolute_error = abs(root - benchmark.reference_root)
            absolute_residual = abs(function(root))

            passed = (
                result.converged
                and absolute_error <= root_tolerance
                and absolute_residual <= residual_tolerance
            )

            method_results.append(
                BenchmarkMethodResult(
                    method=method_name,
                    root=root,
                    absolute_error=absolute_error,
                    absolute_residual=absolute_residual,
                    iterations=result.iterations,
                    function_evaluations=result.function_evaluations,
                    derivative_evaluations=getattr(
                        result, "derivative_evaluations", 0
                    ),
                    converged=result.converged,
                    status=result.status,
                    passed=passed,
                    history=result.history,
                    solver_result=result,
                )
            )

        except Exception as exc:
            method_results.append(
                BenchmarkMethodResult(
                    method=method_name,
                    root=None,
                    absolute_error=None,
                    absolute_residual=None,
                    iterations=0,
                    function_evaluations=0,
                    derivative_evaluations=0,
                    converged=False,
                    status="execution_error",
                    passed=False,
                    history=(),
                    solver_result=None,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    results = tuple(method_results)

    return BenchmarkRun(
        benchmark_id=benchmark_id,
        benchmark_name=benchmark.name,
        reference_root=benchmark.reference_root,
        method_results=results,
        all_passed=all(item.passed for item in results),
    )


def run_all_benchmarks(
    root_tolerance=1e-8,
    residual_tolerance=1e-8,
    abs_tol=1e-12,
    rel_tol=1e-12,
    max_iterations=1000,
):
    """Run every registered benchmark."""

    return tuple(
        run_benchmark(
            benchmark_id,
            root_tolerance=root_tolerance,
            residual_tolerance=residual_tolerance,
            abs_tol=abs_tol,
            rel_tol=rel_tol,
            max_iterations=max_iterations,
        )
        for benchmark_id in list_benchmarks()
    )
