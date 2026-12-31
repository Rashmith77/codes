"""Brent-Dekker root-finding method."""

from dataclasses import dataclass
import math
from numbers import Real
from typing import Callable


@dataclass(frozen=True)
class BrentIteration:
    iteration: int
    left: float
    right: float
    estimate: float
    function_value: float
    error_bound: float
    interpolation: str


@dataclass(frozen=True)
class BrentResult:
    root: float
    function_value: float
    iterations: int
    converged: bool
    status: str
    final_interval: tuple[float, float]
    error_bound: float
    function_evaluations: int
    history: tuple[BrentIteration, ...]


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")

    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")

    return result


def brent(
    f: Callable[[float], float],
    a: float,
    b: float,
    abs_tol: float = 1e-12,
    rel_tol: float = 1e-12,
    max_iterations: int = 1000,
) -> BrentResult:
    """Find a bracketed real root using Brent-Dekker iteration."""

    if not callable(f):
        raise TypeError("f must be callable.")

    a = _finite_real(a, "a")
    b = _finite_real(b, "b")
    abs_tol = _finite_real(abs_tol, "abs_tol")
    rel_tol = _finite_real(rel_tol, "rel_tol")

    if a == b:
        raise ValueError("The interval endpoints must be different.")
    if abs_tol < 0 or rel_tol < 0 or abs_tol + rel_tol == 0:
        raise ValueError("Tolerances must be non-negative and not both zero.")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
        raise TypeError("max_iterations must be an integer.")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive.")

    def evaluate(x: float) -> float:
        value = f(x)
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("The function must return real numeric values.")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("The function returned a non-finite value.")
        return value

    fa = evaluate(a)
    fb = evaluate(b)
    evaluations = 2

    if fa == 0:
        return BrentResult(
            a, fa, 0, True, "converged", (a, a), 0.0,
            evaluations, (),
        )

    if fb == 0:
        return BrentResult(
            b, fb, 0, True, "converged", (b, b), 0.0,
            evaluations, (),
        )

    if (fa > 0) == (fb > 0):
        raise ValueError("The interval must bracket a sign-changing root.")

    # Keep b as the endpoint with the smaller absolute function value.
    if abs(fa) < abs(fb):
        a, b = b, a
        fa, fb = fb, fa

    c = a
    fc = fa
    d = c
    mflag = True
    history: list[BrentIteration] = []

    for iteration in range(1, max_iterations + 1):
        tolerance = abs_tol + rel_tol * abs(b)

        # The bracket is sufficiently narrow.
        if abs(b - a) <= 2.0 * tolerance:
            return BrentResult(
                b, fb, iteration - 1, True, "converged",
                (min(a, b), max(a, b)),
                abs(b - a) / 2.0,
                evaluations, tuple(history),
            )

        interpolation = "secant"

        # Inverse quadratic interpolation when three distinct
        # function values are available; otherwise use the secant step.
        if fa != fc and fb != fc:
            s = (
                a * fb * fc / ((fa - fb) * (fa - fc))
                + b * fa * fc / ((fb - fa) * (fb - fc))
                + c * fa * fb / ((fc - fa) * (fc - fb))
            )
            interpolation = "inverse_quadratic"
        else:
            s = b - fb * (b - a) / (fb - fa)

        lower = min((3.0 * a + b) / 4.0, b)
        upper = max((3.0 * a + b) / 4.0, b)

        # Reject interpolation steps that are too aggressive or
        # do not make adequate progress. Bisection is the safe fallback.
        unsafe = (
            not math.isfinite(s)
            or not (lower < s < upper)
            or (mflag and abs(s - b) >= abs(b - c) / 2.0)
            or (not mflag and abs(s - b) >= abs(c - d) / 2.0)
            or (mflag and abs(b - c) < tolerance)
            or (not mflag and abs(c - d) < tolerance)
        )

        if unsafe:
            s = (a + b) / 2.0
            interpolation = "bisection"
            mflag = True
        else:
            mflag = False

        fs = evaluate(s)
        evaluations += 1

        d, c, fc = c, b, fb

        if fs == 0:
            history.append(
                BrentIteration(
                    iteration, min(a, b), max(a, b),
                    s, fs, 0.0, interpolation,
                )
            )
            return BrentResult(
                s, fs, iteration, True, "converged",
                (s, s), 0.0, evaluations, tuple(history),
            )

        if (fa > 0) != (fs > 0):
            b, fb = s, fs
        else:
            a, fa = s, fs

        # Keep b as the endpoint with the smaller residual.
        if abs(fa) < abs(fb):
            a, b = b, a
            fa, fb = fb, fa

        error_bound = abs(b - a) / 2.0

        history.append(
            BrentIteration(
                iteration,
                min(a, b),
                max(a, b),
                b,
                fb,
                error_bound,
                interpolation,
            )
        )

        if error_bound <= abs_tol + rel_tol * abs(b):
            return BrentResult(
                b, fb, iteration, True, "converged",
                (min(a, b), max(a, b)),
                error_bound, evaluations, tuple(history),
            )

    return BrentResult(
        b,
        fb,
        max_iterations,
        False,
        "maximum_iterations_reached",
        (min(a, b), max(a, b)),
        abs(b - a) / 2.0,
        evaluations,
        tuple(history),
    )
