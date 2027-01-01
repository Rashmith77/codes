"""Run SciPy and reference solvers against numerical robustness cases."""

import math
import sys
from dataclasses import dataclass

from scipy import optimize

from .robustness_benchmarks import (
    get_robustness_benchmark,
    list_robustness_benchmarks,
)


@dataclass(frozen=True)
class ScipyRobustnessMethodResult:
    """Result and validation metrics for one SciPy/reference solver."""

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
class ScipyRobustnessRun:
    """SciPy/reference results for one robustness benchmark."""

    benchmark_id: str
    benchmark_name: str
    stress_category: str
    reference_root: float
    method_results: tuple[ScipyRobustnessMethodResult, ...]
    all_passed: bool


def _reference_regula_falsi(function, left, right, abs_tol, rel_tol, maxiter):
    """Independent Regula Falsi reference using project-equivalent criteria."""

    f_left = function(left)
    f_right = function(right)
    calls = 2

    if f_left == 0:
        return left, 0, calls, True, "endpoint_root"
    if f_right == 0:
        return right, 0, calls, True, "endpoint_root"
    if math.copysign(1.0, f_left) == math.copysign(1.0, f_right):
        raise ValueError("Regula Falsi requires a sign-changing interval.")

    previous = None
    estimate = None

    for iteration in range(1, maxiter + 1):
        scale = max(abs(f_left), abs(f_right))
        weight_left = abs(f_right) / scale
        weight_right = abs(f_left) / scale

        estimate = (
            left * weight_left + right * weight_right
        ) / (weight_left + weight_right)

        if not left < estimate < right:
            function(estimate)
            calls += 1
            return estimate, iteration - 1, calls, False, "floating_point_limit"

        f_estimate = function(estimate)
        calls += 1

        if f_estimate == 0:
            return estimate, iteration, calls, True, "exact_root"

        error_estimate = (
            abs(estimate - previous) if previous is not None
            else (right - left) / 2.0
        )

        tolerance = abs_tol + rel_tol * abs(estimate)

        if previous is not None and error_estimate <= tolerance:
            return estimate, iteration, calls, True, "converged"

        if math.copysign(1.0, f_left) != math.copysign(1.0, f_estimate):
            right, f_right = estimate, f_estimate
        else:
            left, f_left = estimate, f_estimate

        previous = estimate

    return estimate, maxiter, calls, False, "maximum_iterations_reached"


def run_scipy_robustness_benchmark(
    benchmark_id,
    abs_tol=1e-12,
    rel_tol=1e-12,
    root_tolerance=1e-8,
    residual_tolerance=1e-8,
    max_iterations=1000,
):
    """Run seven SciPy/reference methods against one stress benchmark."""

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

    results = []

    def execute(method, solver):
        function_calls = 0
        derivative_calls = 0

        def counted_function(x):
            nonlocal function_calls
            function_calls += 1
            return function(x)

        def counted_derivative(x):
            nonlocal derivative_calls
            derivative_calls += 1
            return benchmark.derivative(x)

        try:
            root, iterations, converged, native_status = solver(
                counted_function, counted_derivative
            )

            root = float(root)
            if not math.isfinite(root):
                raise ArithmeticError("Solver returned a non-finite root.")

            residual = abs(function(root))
            error = abs(root - benchmark.reference_root)
            normalized_residual = residual / endpoint_scale

            accuracy_validated = (
                error <= root_tolerance
                and normalized_residual <= residual_tolerance
            )
            passed = bool(converged) and accuracy_validated

            status = native_status
            if converged and not accuracy_validated:
                status = "validation_failed"

            if method == "Fixed-Point (SciPy)":
                function_calls = scipy_fixed_point.mapping_calls

            results.append(ScipyRobustnessMethodResult(
                method=method,
                root=root,
                absolute_error=error,
                absolute_residual=residual,
                normalized_residual=normalized_residual,
                iterations=iterations,
                function_evaluations=function_calls,
                derivative_evaluations=derivative_calls,
                converged=bool(converged),
                accuracy_validated=accuracy_validated,
                status=status,
                passed=passed,
            ))

        except Exception as exc:
            status = (
                "maximum_iterations_reached"
                if isinstance(exc, RuntimeError)
                else "execution_error"
            )
            results.append(ScipyRobustnessMethodResult(
                method=method,
                root=None,
                absolute_error=None,
                absolute_residual=None,
                normalized_residual=None,
                iterations=None,
                function_evaluations=function_calls,
                derivative_evaluations=derivative_calls,
                converged=False,
                accuracy_validated=False,
                status=status,
                passed=False,
                error=f"{type(exc).__name__}: {exc}",
            ))

    def scipy_bisection(f, df):
        root, info = optimize.bisect(
            f, left, right,
            xtol=abs_tol,
            rtol=max(rel_tol, 4 * math.ulp(1.0)),
            maxiter=max_iterations,
            full_output=True,
            disp=False,
        )
        status = "converged" if info.converged else "maximum_iterations_reached"
        return root, info.iterations, info.converged, status

    def reference_regula_falsi(f, df):
        root, iterations, _, converged, status = _reference_regula_falsi(
            f, left, right, abs_tol, rel_tol, max_iterations
        )
        return root, iterations, converged, status

    def scipy_fixed_point(f, df):
        # Match the project's fixed-point evaluation metric: mapping calls.
        mapping_calls = 0

        def counted_mapping(x):
            nonlocal mapping_calls
            mapping_calls += 1
            return benchmark.fixed_point_mapping(x)

        root = optimize.fixed_point(
            counted_mapping,
            benchmark.initial_guess,
            xtol=abs_tol + rel_tol * abs(benchmark.initial_guess),
            maxiter=max_iterations,
            method="iteration",
        )

        # SciPy does not expose the iteration count, but mapping calls
        # are counted directly, including any internal repeated calls.
        scipy_fixed_point.mapping_calls = mapping_calls
        return root, None, True, "converged"

    def scipy_newton(f, df):
        root, info = optimize.newton(
            f,
            benchmark.initial_guess,
            fprime=df,
            tol=abs_tol,
            rtol=rel_tol,
            maxiter=max_iterations,
            full_output=True,
            disp=False,
        )
        status = "converged" if info.converged else "maximum_iterations_reached"
        return root, info.iterations, info.converged, status

    def scipy_secant(f, df):
        root, info = optimize.newton(
            f,
            benchmark.secant_guesses[0],
            x1=benchmark.secant_guesses[1],
            tol=abs_tol,
            rtol=rel_tol,
            maxiter=max_iterations,
            full_output=True,
            disp=False,
        )
        status = "converged" if info.converged else "maximum_iterations_reached"
        return root, info.iterations, info.converged, status

    def scipy_brent(f, df):
        root, info = optimize.brentq(
            f, left, right,
            xtol=abs_tol,
            rtol=max(rel_tol, 4 * math.ulp(1.0)),
            maxiter=max_iterations,
            full_output=True,
            disp=False,
        )
        status = "converged" if info.converged else "maximum_iterations_reached"
        return root, info.iterations, info.converged, status

    def scipy_ridder(f, df):
        root, info = optimize.ridder(
            f, left, right,
            xtol=abs_tol,
            rtol=max(rel_tol, 4 * math.ulp(1.0)),
            maxiter=max_iterations,
            full_output=True,
            disp=False,
        )
        status = "converged" if info.converged else "maximum_iterations_reached"
        return root, info.iterations, info.converged, status

    configurations = (
        ("Bisection (SciPy)", scipy_bisection),
        ("Regula Falsi (reference)", reference_regula_falsi),
        ("Fixed-Point (SciPy)", scipy_fixed_point),
        ("Newton-Raphson (SciPy)", scipy_newton),
        ("Secant (SciPy)", scipy_secant),
        ("Brent (SciPy)", scipy_brent),
        ("Ridder (SciPy)", scipy_ridder),
    )

    for method, solver in configurations:
        execute(method, solver)

    method_results = tuple(results)

    return ScipyRobustnessRun(
        benchmark_id=benchmark_id,
        benchmark_name=benchmark.name,
        stress_category=benchmark.stress_category,
        reference_root=benchmark.reference_root,
        method_results=method_results,
        all_passed=all(item.passed for item in method_results),
    )


def run_all_scipy_robustness_benchmarks(**kwargs):
    """Run SciPy/reference methods against every robustness benchmark."""

    return tuple(
        run_scipy_robustness_benchmark(benchmark_id, **kwargs)
        for benchmark_id in list_robustness_benchmarks()
    )
