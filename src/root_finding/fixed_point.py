"""Fixed-Point Iteration method for numerical root finding."""

from dataclasses import dataclass
import math

from .validation import evaluate_function


@dataclass(frozen=True)
class FixedPointIteration:
    """Details of one fixed-point iteration."""

    iteration: int
    current_estimate: float
    next_estimate: float
    error_estimate: float


@dataclass(frozen=True)
class FixedPointResult:
    """Information returned by the fixed-point solver."""

    root: float
    function_value: float
    iterations: int
    converged: bool
    status: str
    error_estimate: float
    function_evaluations: int
    history: tuple[FixedPointIteration, ...]


def _validate_inputs(g, x0, abs_tol, rel_tol, max_iterations):
    """Validate fixed-point solver inputs."""

    if not callable(g):
        raise TypeError("g must be callable.")

    for name, value in (
        ("x0", x0),
        ("abs_tol", abs_tol),
        ("rel_tol", rel_tol),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real number.")

        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")

    if abs_tol < 0 or rel_tol < 0:
        raise ValueError("Tolerances must be non-negative.")

    if abs_tol == 0 and rel_tol == 0:
        raise ValueError("At least one tolerance must be positive.")

    if isinstance(max_iterations, bool) or not isinstance(
        max_iterations, int
    ):
        raise TypeError("max_iterations must be an integer.")

    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive.")


def fixed_point(
    g,
    x0,
    abs_tol=1e-12,
    rel_tol=1e-12,
    max_iterations=1000,
):
    """Approximate a fixed point using fixed-point iteration.

    Iteration:
        x_next = g(x_current)

    Convergence criterion:
        abs(x_next - x_current)
        <= abs_tol + rel_tol * abs(x_next)

    The error estimate is the difference between successive
    iterates. It is not necessarily a guaranteed true-error bound.

    Convergence depends on the behaviour of g near the fixed point.
    A common sufficient local condition is |g'(x)| < 1.
    """

    _validate_inputs(g, x0, abs_tol, rel_tol, max_iterations)

    current = float(x0)
    abs_tol = float(abs_tol)
    rel_tol = float(rel_tol)

    history = []
    function_evaluations = 0

    for iteration in range(1, max_iterations + 1):
        next_estimate = evaluate_function(g, current)
        function_evaluations += 1

        error_estimate = abs(next_estimate - current)

        history.append(
            FixedPointIteration(
                iteration=iteration,
                current_estimate=current,
                next_estimate=next_estimate,
                error_estimate=error_estimate,
            )
        )

        if next_estimate == current:
            return FixedPointResult(
                root=next_estimate,
                function_value=0.0,
                iterations=iteration,
                converged=True,
                status="exact_fixed_point",
                error_estimate=0.0,
                function_evaluations=function_evaluations,
                history=tuple(history),
            )

        tolerance = abs_tol + rel_tol * abs(next_estimate)

        if error_estimate <= tolerance:
            return FixedPointResult(
                root=next_estimate,
                function_value=next_estimate - current,
                iterations=iteration,
                converged=True,
                status="converged",
                error_estimate=error_estimate,
                function_evaluations=function_evaluations,
                history=tuple(history),
            )

        current = next_estimate

    return FixedPointResult(
        root=current,
        function_value=history[-1].next_estimate - history[-1].current_estimate,
        iterations=max_iterations,
        converged=False,
        status="maximum_iterations_reached",
        error_estimate=history[-1].error_estimate,
        function_evaluations=function_evaluations,
        history=tuple(history),
    )
