"""Secant method for numerical root finding."""

from dataclasses import dataclass
import math

from .validation import evaluate_function


@dataclass(frozen=True)
class SecantIteration:
    """Details of one Secant iteration."""

    iteration: int
    previous_estimate: float
    current_estimate: float
    previous_function_value: float
    current_function_value: float
    next_estimate: float
    error_estimate: float


@dataclass(frozen=True)
class SecantResult:
    """Information returned by the Secant solver."""

    root: float
    function_value: float
    iterations: int
    converged: bool
    status: str
    error_estimate: float
    function_evaluations: int
    history: tuple[SecantIteration, ...]


def secant(
    f,
    x0,
    x1,
    abs_tol=1e-12,
    rel_tol=1e-12,
    residual_tol=1e-10,
    max_iterations=1000,
):
    """Approximate a root using the Secant method.

    Two initial estimates are required.

    Convergence requires both:
        abs(x_next - x_current)
            <= abs_tol + rel_tol * abs(x_next)

        abs(f(x_next)) <= residual_tol

    Unlike Bisection and Regula Falsi, the Secant method does not
    maintain a guaranteed root-bracketing interval.
    """

    if not callable(f):
        raise TypeError("f must be callable.")

    for name, value in (
        ("x0", x0),
        ("x1", x1),
        ("abs_tol", abs_tol),
        ("rel_tol", rel_tol),
        ("residual_tol", residual_tol),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real number.")

        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")

    if x0 == x1:
        raise ValueError("Initial estimates x0 and x1 must be different.")

    if abs_tol < 0 or rel_tol < 0 or residual_tol < 0:
        raise ValueError("Tolerances must be non-negative.")

    if abs_tol == 0 and rel_tol == 0:
        raise ValueError("At least one step tolerance must be positive.")

    if residual_tol == 0:
        raise ValueError("residual_tol must be positive.")

    if isinstance(max_iterations, bool) or not isinstance(
        max_iterations, int
    ):
        raise TypeError("max_iterations must be an integer.")

    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive.")

    previous = float(x0)
    current = float(x1)

    abs_tol = float(abs_tol)
    rel_tol = float(rel_tol)
    residual_tol = float(residual_tol)

    history = []
    function_evaluations = 0

    f_previous = evaluate_function(f, previous)
    function_evaluations += 1

    if abs(f_previous) <= residual_tol:
        return SecantResult(
            previous, f_previous, 0, True,
            "initial_guess_is_root", 0.0,
            function_evaluations, tuple(history)
        )

    f_current = evaluate_function(f, current)
    function_evaluations += 1

    if abs(f_current) <= residual_tol:
        return SecantResult(
            current, f_current, 0, True,
            "initial_guess_is_root", 0.0,
            function_evaluations, tuple(history)
        )

    for iteration in range(1, max_iterations + 1):

        denominator = f_current - f_previous

        if denominator == 0:
            return SecantResult(
                current, f_current, iteration - 1, False,
                "zero_denominator", 0.0,
                function_evaluations, tuple(history)
            )

        next_estimate = (
            current
            - f_current * (current - previous) / denominator
        )

        if not math.isfinite(next_estimate):
            return SecantResult(
                current, f_current, iteration - 1, False,
                "non_finite_estimate", float("inf"),
                function_evaluations, tuple(history)
            )

        next_value = evaluate_function(f, next_estimate)
        function_evaluations += 1

        error_estimate = abs(next_estimate - current)

        history.append(
            SecantIteration(
                iteration=iteration,
                previous_estimate=previous,
                current_estimate=current,
                previous_function_value=f_previous,
                current_function_value=f_current,
                next_estimate=next_estimate,
                error_estimate=error_estimate,
            )
        )

        tolerance = abs_tol + rel_tol * abs(next_estimate)

        if (
            error_estimate <= tolerance
            and abs(next_value) <= residual_tol
        ):
            return SecantResult(
                next_estimate, next_value, iteration, True,
                "converged", error_estimate,
                function_evaluations, tuple(history)
            )

        previous, current = current, next_estimate
        f_previous, f_current = f_current, next_value

    return SecantResult(
        current, f_current, max_iterations, False,
        "maximum_iterations_reached",
        history[-1].error_estimate,
        function_evaluations, tuple(history)
    )
