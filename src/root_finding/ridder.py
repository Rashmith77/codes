"""Ridder's numerical root-finding method."""

from dataclasses import dataclass
import math

from .validation import evaluate_function


@dataclass(frozen=True)
class RidderIteration:
    """Information recorded during one Ridder iteration."""

    iteration: int
    left: float
    right: float
    midpoint: float
    estimate: float
    function_value: float
    error_bound: float


@dataclass(frozen=True)
class RidderResult:
    """Complete result returned by Ridder's method."""

    root: float
    function_value: float
    iterations: int
    converged: bool
    status: str
    final_interval: tuple
    error_bound: float
    function_evaluations: int
    history: tuple


def ridder(
    f,
    a,
    b,
    abs_tol=1e-12,
    rel_tol=1e-12,
    max_iterations=1000,
):
    """Find a root using the safeguarded Ridder method."""

    if not callable(f):
        raise TypeError("f must be callable.")

    for name, value in (("a", a), ("b", b)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real number.")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")

    for name, value in (("abs_tol", abs_tol), ("rel_tol", rel_tol)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real number.")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")

    if abs_tol == 0 and rel_tol == 0:
        raise ValueError("At least one tolerance must be positive.")

    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be an integer.")

    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive.")

    a, b = float(a), float(b)

    if a == b:
        raise ValueError("Interval endpoints must be different.")

    if a > b:
        a, b = b, a

    function_evaluations = 0

    fa = evaluate_function(f, a)
    function_evaluations += 1

    fb = evaluate_function(f, b)
    function_evaluations += 1

    if fa == 0:
        return RidderResult(
            a, fa, 0, True, "exact_left_endpoint",
            (a, b), 0.0, function_evaluations, (),
        )

    if fb == 0:
        return RidderResult(
            b, fb, 0, True, "exact_right_endpoint",
            (a, b), 0.0, function_evaluations, (),
        )

    if math.copysign(1.0, fa) == math.copysign(1.0, fb):
        raise ValueError("Function values must have opposite signs.")

    history = []
    estimate = a
    f_estimate = fa
    error_bound = b - a

    for iteration in range(1, max_iterations + 1):
        midpoint = a + (b - a) / 2

        fm = evaluate_function(f, midpoint)
        function_evaluations += 1

        if fm == 0:
            history.append(
                RidderIteration(
                    iteration, midpoint, midpoint, midpoint,
                    midpoint, fm, 0.0,
                )
            )
            return RidderResult(
                midpoint, fm, iteration, True,
                "exact_midpoint", (midpoint, midpoint),
                0.0, function_evaluations, tuple(history),
            )

        # Scale function values to reduce overflow in the radicand.
        scale = max(abs(fa), abs(fb), abs(fm))
        scaled_a = fa / scale
        scaled_b = fb / scale
        scaled_m = fm / scale

        radicand = scaled_m**2 - scaled_a * scaled_b

        if not math.isfinite(radicand) or radicand <= 0:
            raise ArithmeticError(
                "Ridder interpolation encountered an invalid radicand."
            )

        denominator = math.sqrt(radicand)
        sign = 1.0 if fa >= fb else -1.0

        correction = (
            sign * (midpoint - a) * scaled_m / denominator
        )
        estimate = midpoint + correction

        if not math.isfinite(estimate) or not a <= estimate <= b:
            estimate = midpoint

        f_estimate = evaluate_function(f, estimate)
        function_evaluations += 1

        if f_estimate == 0:
            history.append(
                RidderIteration(
                    iteration, estimate, estimate, midpoint,
                    estimate, f_estimate, 0.0,
                )
            )
            return RidderResult(
                estimate, f_estimate, iteration, True,
                "exact_root", (estimate, estimate),
                0.0, function_evaluations, tuple(history),
            )

        # Sort all evaluated points and retain an adjacent
        # sign-changing pair. This preserves bracket ordering
        # regardless of which side of the midpoint the estimate lies.
        candidates = sorted(
            [
                (a, fa),
                (midpoint, fm),
                (estimate, f_estimate),
                (b, fb),
            ],
            key=lambda item: item[0],
        )

        new_bracket = None

        for left_point, right_point in zip(candidates, candidates[1:]):
            left_x, left_fx = left_point
            right_x, right_fx = right_point

            if (
                math.copysign(1.0, left_fx)
                != math.copysign(1.0, right_fx)
            ):
                new_bracket = (
                    left_x, left_fx, right_x, right_fx
                )
                break

        if new_bracket is None:
            raise ArithmeticError(
                "Unable to preserve a sign-changing root bracket."
            )

        a, fa, b, fb = new_bracket

        # Conservative bound: the root is inside [a, b].
        error_bound = max(
            abs(estimate - a),
            abs(b - estimate),
        )

        history.append(
            RidderIteration(
                iteration,
                a,
                b,
                midpoint,
                estimate,
                f_estimate,
                error_bound,
            )
        )

        tolerance = abs_tol + rel_tol * abs(estimate)

        if error_bound <= tolerance:
            return RidderResult(
                estimate,
                f_estimate,
                iteration,
                True,
                "converged",
                (a, b),
                error_bound,
                function_evaluations,
                tuple(history),
            )

    return RidderResult(
        estimate,
        f_estimate,
        max_iterations,
        False,
        "maximum_iterations",
        (a, b),
        error_bound,
        function_evaluations,
        tuple(history),
    )
