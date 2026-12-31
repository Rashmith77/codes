"""Independent comparison of project solvers against SciPy."""

import math
from dataclasses import dataclass

from scipy import optimize

from .benchmarks import get_benchmark, list_benchmarks
from .benchmark_runner import _fixed_point_mapping


@dataclass(frozen=True)
class ScipyMethodResult:
    """Result from one independent reference solver."""

    method: str
    root: float | None
    absolute_error: float | None
    absolute_residual: float | None
    iterations: int | None
    function_evaluations: int
    derivative_evaluations: int
    converged: bool
    status: str
    error: str | None = None


@dataclass(frozen=True)
class ScipyBenchmarkRun:
    """SciPy comparison results for one benchmark equation."""

    benchmark_id: str
    benchmark_name: str
    reference_root: float
    method_results: tuple[ScipyMethodResult, ...]
    all_passed: bool


def _regula_falsi(
    function,
    left,
    right,
    abs_tol,
    rel_tol,
    max_iterations,
):
    """Independent classical Regula Falsi reference implementation."""

    f_left = function(left)
    f_right = function(right)
    evaluations = 2

    if f_left == 0:
        return left, 0, evaluations, True

    if f_right == 0:
        return right, 0, evaluations, True

    if math.copysign(1, f_left) == math.copysign(1, f_right):
        raise ValueError("Regula Falsi requires a sign-changing interval.")

    for iteration in range(1, max_iterations + 1):
        denominator = f_right - f_left

        if denominator == 0:
            raise ArithmeticError("Regula Falsi denominator became zero.")

        estimate = (
            left * f_right - right * f_left
        ) / denominator

        f_estimate = function(estimate)
        evaluations += 1

        tolerance = abs_tol + rel_tol * abs(estimate)

        if f_estimate == 0 or abs(right - left) <= tolerance:
            return estimate, iteration, evaluations, True

        if math.copysign(1, f_left) != math.copysign(1, f_estimate):
            right, f_right = estimate, f_estimate
        else:
            left, f_left = estimate, f_estimate

    return estimate, max_iterations, evaluations, False


def run_scipy_benchmark(
    benchmark_id,
    abs_tol=1e-12,
    rel_tol=1e-12,
    root_tolerance=1e-8,
    residual_tolerance=1e-8,
    max_iterations=1000,
):
    """Compare independent SciPy/reference implementations."""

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

    benchmark = get_benchmark(benchmark_id)
    function = benchmark.function
    left, right = benchmark.interval

    results = []

    def execute(method, solver):
        """Execute a solver while counting function and derivative calls."""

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
            root, iterations, converged = solver(
                counted_function,
                counted_derivative,
            )

            residual = abs(function(root))
            error = abs(root - benchmark.reference_root)

            passed = (
                converged
                and error <= root_tolerance
                and residual <= residual_tolerance
            )

            results.append(
                ScipyMethodResult(
                    method=method,
                    root=float(root),
                    absolute_error=error,
                    absolute_residual=residual,
                    iterations=iterations,
                    function_evaluations=function_calls,
                    derivative_evaluations=derivative_calls,
                    converged=converged,
                    status="converged" if passed else "validation_failed",
                )
            )

        except Exception as exc:
            results.append(
                ScipyMethodResult(
                    method=method,
                    root=None,
                    absolute_error=None,
                    absolute_residual=None,
                    iterations=None,
                    function_evaluations=function_calls,
                    derivative_evaluations=derivative_calls,
                    converged=False,
                    status="execution_error",
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    def scipy_bisection(f, df):
        root, info = optimize.bisect(
            f, left, right,
            xtol=abs_tol,
            rtol=max(rel_tol, 4 * math.ulp(1.0)),
            maxiter=max_iterations,
            full_output=True,
        )
        return root, info.iterations, info.converged

    def scipy_regula_falsi(f, df):
        root, iterations, calls, converged = _regula_falsi(
            f, left, right, abs_tol, rel_tol, max_iterations
        )
        # The outer counter also tracks the reference implementation.
        return root, iterations, converged

    def scipy_fixed_point(f, df):
        mapping = _fixed_point_mapping(benchmark_id, f)
        root = optimize.fixed_point(
            mapping,
            benchmark.initial_guess,
            xtol=abs_tol + rel_tol * abs(benchmark.initial_guess),
            maxiter=max_iterations,
            method="iteration",
        )
        # SciPy's fixed_point API does not expose iteration counts.
        return root, None, True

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
        return root, info.iterations, info.converged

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
        return root, info.iterations, info.converged

    def scipy_brent(f, df):
        root, info = optimize.brentq(
            f, left, right,
            xtol=abs_tol,
            rtol=max(rel_tol, 4 * math.ulp(1.0)),
            maxiter=max_iterations,
            full_output=True,
            disp=False,
        )
        return root, info.iterations, info.converged

    def scipy_ridder(f, df):
        root, info = optimize.ridder(
            f, left, right,
            xtol=abs_tol,
            rtol=max(rel_tol, 4 * math.ulp(1.0)),
            maxiter=max_iterations,
            full_output=True,
            disp=False,
        )
        return root, info.iterations, info.converged

    configurations = (
        ("Bisection (SciPy)", scipy_bisection),
        ("Regula Falsi (reference)", scipy_regula_falsi),
        ("Fixed-Point (SciPy)", scipy_fixed_point),
        ("Newton-Raphson (SciPy)", scipy_newton),
        ("Secant (SciPy)", scipy_secant),
        ("Brent (SciPy)", scipy_brent),
        ("Ridder (SciPy)", scipy_ridder),
    )

    for method, solver in configurations:
        execute(method, solver)

    method_results = tuple(results)

    return ScipyBenchmarkRun(
        benchmark_id=benchmark_id,
        benchmark_name=benchmark.name,
        reference_root=benchmark.reference_root,
        method_results=method_results,
        all_passed=all(item.converged and item.absolute_error is not None
                       and item.absolute_error <= root_tolerance
                       and item.absolute_residual <= residual_tolerance
                       for item in method_results),
    )


def run_all_scipy_benchmarks(**kwargs):
    """Run the SciPy comparison against every registered benchmark."""

    return tuple(
        run_scipy_benchmark(benchmark_id, **kwargs)
        for benchmark_id in list_benchmarks()
    )
