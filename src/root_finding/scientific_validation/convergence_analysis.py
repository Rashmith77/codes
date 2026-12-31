"""Convergence analysis utilities for iterative numerical methods."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ConvergenceAnalysis:
    """Summary of observed convergence behaviour."""

    convergence_order: float | None
    error_values: tuple[float, ...]
    observed_orders: tuple[float, ...]
    classification: str


def _validate_errors(errors):
    """Validate and normalize an error sequence."""

    if not isinstance(errors, (list, tuple)):
        raise TypeError("Errors must be supplied as a list or tuple.")

    validated = []

    for error in errors:
        if isinstance(error, bool) or not isinstance(error, (int, float)):
            raise TypeError("Errors must be real numbers.")

        if not math.isfinite(error) or error < 0:
            raise ValueError("Errors must be finite and non-negative.")

        validated.append(float(error))

    return tuple(validated)


def estimate_convergence_order(errors):
    """Estimate convergence order from consecutive nonzero errors."""

    validated = _validate_errors(errors)

    if len(validated) < 3:
        return None

    orders = []

    for previous, current, following in zip(
        validated,
        validated[1:],
        validated[2:],
    ):
        if previous == 0 or current == 0 or following == 0:
            continue

        denominator = math.log(current / previous)

        if denominator == 0:
            continue

        order = math.log(following / current) / denominator

        if math.isfinite(order):
            orders.append(order)

    if not orders:
        return None

    return sum(orders) / len(orders)


def classify_convergence(order):
    """Classify convergence using an estimated order."""

    if order is None:
        return "insufficient_data"

    if isinstance(order, bool) or not isinstance(order, (int, float)):
        raise TypeError("Convergence order must be a real number.")

    if not math.isfinite(order) or order <= 0:
        return "non_convergent_or_unreliable"

    if math.isclose(order, 1.0, rel_tol=0.15):
        return "linear"

    if math.isclose(order, 2.0, rel_tol=0.15):
        return "quadratic"

    if order > 1.0:
        return "superlinear"

    return "sublinear"


def analyze_convergence(errors):
    """Analyze observed convergence from a sequence of errors."""

    validated_errors = _validate_errors(errors)
    order = estimate_convergence_order(validated_errors)

    observed_orders = []

    for index in range(2, len(validated_errors)):
        local_order = estimate_convergence_order(
            validated_errors[index - 2:index + 1]
        )

        if local_order is not None:
            observed_orders.append(local_order)

    return ConvergenceAnalysis(
        convergence_order=order,
        error_values=validated_errors,
        observed_orders=tuple(observed_orders),
        classification=classify_convergence(order),
    )
