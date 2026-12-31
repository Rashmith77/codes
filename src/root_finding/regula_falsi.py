"""Regula Falsi (False Position) method for numerical root finding."""

from dataclasses import dataclass

from .validation import evaluate_function, validate_common_inputs


@dataclass(frozen=True)
class RegulaFalsiIteration:
    """Details of one Regula Falsi iteration."""

    iteration: int
    left: float
    right: float
    estimate: float
    function_value: float
    error_bound: float


@dataclass(frozen=True)
class RegulaFalsiResult:
    """Information returned by the Regula Falsi solver."""

    root: float
    function_value: float
    iterations: int
    converged: bool
    status: str
    final_interval: tuple[float, float]
    error_bound: float
    function_evaluations: int
    history: tuple[RegulaFalsiIteration, ...]


def _false_position(a, b, fa, fb):
    """Calculate the false-position estimate using scaled weights."""

    scale = max(abs(fa), abs(fb))

    weight_a = abs(fb) / scale
    weight_b = abs(fa) / scale

    return (
        a * weight_a + b * weight_b
    ) / (weight_a + weight_b)


def _half_width(a, b):
    """Calculate half-width without avoidable overflow."""

    difference = b - a

    if difference == float("inf"):
        return b / 2.0 - a / 2.0

    return difference / 2.0


def regula_falsi(
    f,
    a,
    b,
    abs_tol=1e-12,
    rel_tol=1e-12,
    max_iterations=1000,
):
    """Approximate a root using the Regula Falsi method.

    The function must be continuous on [a, b], and its endpoint
    values must have opposite signs unless an endpoint is a root.

    The stopping criterion is based on the change in successive
    root estimates, together with the function residual.

    Note that classical Regula Falsi can converge slowly when one
    endpoint remains fixed for many iterations.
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
    previous_estimate = None

    fa = evaluate_function(f, a)
    function_evaluations += 1

    if fa == 0:
        return RegulaFalsiResult(
            a, fa, 0, True, "endpoint_root",
            (a, a), 0.0, function_evaluations, tuple(history)
        )

    fb = evaluate_function(f, b)
    function_evaluations += 1

    if fb == 0:
        return RegulaFalsiResult(
            b, fb, 0, True, "endpoint_root",
            (b, b), 0.0, function_evaluations, tuple(history)
        )

    if (fa > 0) == (fb > 0):
        raise ValueError(
            "The function values at the endpoints must have opposite signs."
        )

    for iteration in range(1, max_iterations + 1):

        estimate = _false_position(a, b, fa, fb)

        if not a < estimate < b:
            return RegulaFalsiResult(
                estimate,
                evaluate_function(f, estimate),
                iteration - 1,
                False,
                "floating_point_limit",
                (a, b),
                _half_width(a, b),
                function_evaluations + 1,
                tuple(history),
            )

        fc = evaluate_function(f, estimate)
        function_evaluations += 1

        if previous_estimate is None:
            error_bound = _half_width(a, b)
        else:
            error_bound = abs(estimate - previous_estimate)

        history.append(
            RegulaFalsiIteration(
                iteration=iteration,
                left=a,
                right=b,
                estimate=estimate,
                function_value=fc,
                error_bound=error_bound,
            )
        )

        if fc == 0:
            return RegulaFalsiResult(
                estimate,
                fc,
                iteration,
                True,
                "exact_root",
                (estimate, estimate),
                0.0,
                function_evaluations,
                tuple(history),
            )

        tolerance = abs_tol + rel_tol * abs(estimate)

        if previous_estimate is not None and error_bound <= tolerance:
            return RegulaFalsiResult(
                estimate,
                fc,
                iteration,
                True,
                "converged",
                (a, b),
                error_bound,
                function_evaluations,
                tuple(history),
            )

        if (fa > 0) != (fc > 0):
            b, fb = estimate, fc
        else:
            a, fa = estimate, fc

        previous_estimate = estimate

    return RegulaFalsiResult(
        previous_estimate,
        history[-1].function_value,
        max_iterations,
        False,
        "maximum_iterations_reached",
        (a, b),
        history[-1].error_bound,
        function_evaluations,
        tuple(history),
    )
