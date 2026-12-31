"""Input validation utilities for root-finding algorithms."""

import math


def validate_common_inputs(f, a, b, abs_tol, rel_tol, max_iterations):
    """Validate common bisection solver inputs."""

    if not callable(f):
        raise TypeError("f must be callable.")

    for name, value in (("a", a), ("b", b)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real number.")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")

    if a >= b:
        raise ValueError("The interval must satisfy a < b.")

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


def evaluate_function(f, x):
    """Evaluate a function and reject non-finite results."""

    value = f(x)

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("The function must return a real number.")

    if not math.isfinite(value):
        raise ValueError("The function returned a non-finite value.")

    return float(value)
