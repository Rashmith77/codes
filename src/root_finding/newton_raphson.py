"""Newton-Raphson method for numerical root finding."""

from dataclasses import dataclass
import math
import sys

from .validation import evaluate_function


@dataclass(frozen=True)
class NewtonRaphsonIteration:
    """Details of one Newton-Raphson iteration."""

    iteration: int
    current_estimate: float
    function_value: float
    derivative_value: float
    next_estimate: float
    error_estimate: float


@dataclass(frozen=True)
class NewtonRaphsonResult:
    """Information returned by the Newton-Raphson solver."""

    root: float
    function_value: float
    iterations: int
    converged: bool
    status: str
    error_estimate: float
    function_evaluations: int
    derivative_evaluations: int
    history: tuple[NewtonRaphsonIteration, ...]


def _numerical_derivative(f, x):
    """Estimate the derivative using central differences."""

    h = math.sqrt(sys.float_info.epsilon) * max(1.0, abs(x))

    if x + h == x or x - h == x:
        raise ArithmeticError(
            "Unable to calculate a numerical derivative at this value."
        )

    forward = evaluate_function(f, x + h)
    backward = evaluate_function(f, x - h)

    derivative = (forward - backward) / (2.0 * h)

    if not math.isfinite(derivative):
        raise ArithmeticError("Numerical derivative is non-finite.")

    return derivative, 2


def newton_raphson(
    f,
    x0,
    df=None,
    abs_tol=1e-12,
    rel_tol=1e-12,
    residual_tol=1e-10,
    max_iterations=1000,
):
    """Approximate a root using Newton-Raphson iteration.

    Parameters
    ----------
    f : callable
        Function whose root is sought.
    x0 : float
        Initial estimate.
    df : callable, optional
        Analytical derivative. Central differences are used if omitted.
    abs_tol, rel_tol : float
        Tolerances for successive estimates.
    residual_tol : float
        Absolute tolerance for the function residual.
    max_iterations : int
        Maximum number of iterations.

    Convergence requires both a sufficiently small step and
    a sufficiently small absolute function residual.
    """

    if not callable(f):
        raise TypeError("f must be callable.")

    if df is not None and not callable(df):
        raise TypeError("df must be callable when provided.")

    for name, value in (
        ("x0", x0),
        ("abs_tol", abs_tol),
        ("rel_tol", rel_tol),
        ("residual_tol", residual_tol),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real number.")

        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")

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

    current = float(x0)
    abs_tol = float(abs_tol)
    rel_tol = float(rel_tol)
    residual_tol = float(residual_tol)

    history = []
    function_evaluations = 0
    derivative_evaluations = 0

    fx = evaluate_function(f, current)
    function_evaluations += 1

    if abs(fx) <= residual_tol:
        return NewtonRaphsonResult(
            current, fx, 0, True, "initial_guess_is_root",
            0.0, function_evaluations, derivative_evaluations,
            tuple(history)
        )

    for iteration in range(1, max_iterations + 1):

        if df is None:
            derivative, extra_calls = _numerical_derivative(f, current)
            function_evaluations += extra_calls
        else:
            derivative = evaluate_function(df, current)

        derivative_evaluations += 1

        if derivative == 0:
            return NewtonRaphsonResult(
                current, fx, iteration - 1, False,
                "zero_derivative", 0.0,
                function_evaluations, derivative_evaluations,
                tuple(history)
            )

        next_estimate = current - fx / derivative

        if not math.isfinite(next_estimate):
            return NewtonRaphsonResult(
                current, fx, iteration - 1, False,
                "non_finite_estimate", float("inf"),
                function_evaluations, derivative_evaluations,
                tuple(history)
            )

        next_value = evaluate_function(f, next_estimate)
        function_evaluations += 1

        error_estimate = abs(next_estimate - current)

        history.append(
            NewtonRaphsonIteration(
                iteration=iteration,
                current_estimate=current,
                function_value=fx,
                derivative_value=derivative,
                next_estimate=next_estimate,
                error_estimate=error_estimate,
            )
        )

        tolerance = abs_tol + rel_tol * abs(next_estimate)

        if (
            error_estimate <= tolerance
            and abs(next_value) <= residual_tol
        ):
            return NewtonRaphsonResult(
                next_estimate, next_value, iteration, True,
                "converged", error_estimate,
                function_evaluations, derivative_evaluations,
                tuple(history)
            )

        current = next_estimate
        fx = next_value

    return NewtonRaphsonResult(
        current, fx, max_iterations, False,
        "maximum_iterations_reached",
        history[-1].error_estimate,
        function_evaluations, derivative_evaluations,
        tuple(history)
    )
