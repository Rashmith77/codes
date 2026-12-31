
"""Error analysis utilities for numerical root-finding methods."""

import math
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class ErrorMetrics:
    """Accuracy measurements for an approximate numerical root."""

    absolute_error: float
    relative_error: float | None
    absolute_residual: float


def calculate_absolute_error(
    approximate_root: float,
    reference_root: float,
) -> float:
    """Calculate absolute error."""

    _validate_root(approximate_root, "approximate_root")
    _validate_root(reference_root, "reference_root")

    return abs(approximate_root - reference_root)


def calculate_relative_error(
    approximate_root: float,
    reference_root: float,
) -> float | None:
    """Calculate relative error.

    Returns None when the reference root is zero.
    """

    absolute_error = calculate_absolute_error(
        approximate_root,
        reference_root,
    )

    if reference_root == 0:
        return None

    return absolute_error / abs(reference_root)


def calculate_absolute_residual(
    function: Callable[[float], float],
    approximate_root: float,
) -> float:
    """Calculate the absolute residual |f(x)|."""

    if not callable(function):
        raise TypeError("function must be callable.")

    _validate_root(approximate_root, "approximate_root")

    value = function(approximate_root)

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Function must return a real number.")

    if not math.isfinite(value):
        raise ValueError("Function returned a non-finite value.")

    return abs(float(value))


def calculate_error_metrics(
    function: Callable[[float], float],
    approximate_root: float,
    reference_root: float,
) -> ErrorMetrics:
    """Calculate all three numerical error measurements."""

    return ErrorMetrics(
        absolute_error=calculate_absolute_error(
            approximate_root,
            reference_root,
        ),
        relative_error=calculate_relative_error(
            approximate_root,
            reference_root,
        ),
        absolute_residual=calculate_absolute_residual(
            function,
            approximate_root,
        ),
    )


def _validate_root(value: float, name: str) -> None:
    """Validate a finite real-valued root."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number.")

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")

