"""Bisection method for numerical root finding."""

from dataclasses import dataclass

from .validation import evaluate_function, validate_common_inputs


@dataclass(frozen=True)
class BisectionIteration:
    """Details of one bisection iteration."""

    iteration: int
    left: float
    right: float
    midpoint: float
    function_value: float
    error_bound: float


@dataclass(frozen=True)
class BisectionResult:
    """Information returned by the bisection solver."""

    root: float
    function_value: float
    iterations: int
    converged: bool
    status: str
    final_interval: tuple[float, float]
    error_bound: float
    function_evaluations: int
    history: tuple[BisectionIteration, ...]


def _midpoint(a, b):
    """Calculate a midpoint without overflowing for finite endpoints."""
    return a / 2.0 + b / 2.0


def _half_width(a, b):
    """Calculate half the interval width without avoidable overflow."""
    difference = b - a

    if difference == float("inf"):
        return b / 2.0 - a / 2.0

    return difference / 2.0


def bisection(
    f,
    a,
    b,
    abs_tol=1e-12,
    rel_tol=1e-12,
    max_iterations=1000,
):
    """Approximate a root using the bisection method.

    The function must be continuous on [a, b], and its endpoint
    values must have opposite signs unless an endpoint is a root.

    Convergence is determined by:
        error_bound <= abs_tol + rel_tol * abs(root)

    The returned history records each evaluated midpoint.
    """

    validate_common_inputs(
        f, a, b, abs_tol, rel_tol, max_iterations
    )

    a = float(a)
    b = float(b)
    abs_tol = float(abs_tol)
    rel_tol = float(rel_tol)

    history = []
    function_evaluations = 0

    fa = evaluate_function(f, a)
    function_evaluations += 1

    if fa == 0:
        return BisectionResult(
            a, fa, 0, True, "endpoint_root",
            (a, a), 0.0, function_evaluations, tuple(history)
        )

    fb = evaluate_function(f, b)
    function_evaluations += 1

    if fb == 0:
        return BisectionResult(
            b, fb, 0, True, "endpoint_root",
            (b, b), 0.0, function_evaluations, tuple(history)
        )

    if (fa > 0) == (fb > 0):
        raise ValueError(
            "The function values at the endpoints must have opposite signs."
        )

    for iteration in range(1, max_iterations + 1):
        midpoint = _midpoint(a, b)

        if midpoint == a or midpoint == b:
            root = midpoint
            return BisectionResult(
                root,
                fa if root == a else fb,
                iteration - 1,
                False,
                "floating_point_limit",
                (a, b),
                _half_width(a, b),
                function_evaluations,
                tuple(history),
            )

        fm = evaluate_function(f, midpoint)
        function_evaluations += 1

        error_bound = _half_width(a, b)

        history.append(
            BisectionIteration(
                iteration=iteration,
                left=a,
                right=b,
                midpoint=midpoint,
                function_value=fm,
                error_bound=error_bound,
            )
        )

        if fm == 0:
            return BisectionResult(
                midpoint,
                fm,
                iteration,
                True,
                "exact_midpoint_root",
                (midpoint, midpoint),
                0.0,
                function_evaluations,
                tuple(history),
            )

        if (fa > 0) != (fm > 0):
            b, fb = midpoint, fm
        else:
            a, fa = midpoint, fm

        root = _midpoint(a, b)
        error_bound = _half_width(a, b)
        tolerance = abs_tol + rel_tol * abs(root)

        if error_bound <= tolerance:
            final_value = evaluate_function(f, root)
            function_evaluations += 1

            return BisectionResult(
                root,
                final_value,
                iteration,
                True,
                "converged",
                (a, b),
                error_bound,
                function_evaluations,
                tuple(history),
            )

    root = _midpoint(a, b)
    final_value = evaluate_function(f, root)
    function_evaluations += 1

    return BisectionResult(
        root,
        final_value,
        max_iterations,
        False,
        "maximum_iterations_reached",
        (a, b),
        _half_width(a, b),
        function_evaluations,
        tuple(history),
    )
