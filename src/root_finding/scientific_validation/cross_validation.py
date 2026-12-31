"""Cross-validation utilities for numerical root-finding methods."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class MethodValidation:
    """Validation results for one numerical method."""

    method: str
    approximate_root: float
    absolute_error: float
    absolute_residual: float
    root_accurate: bool
    residual_acceptable: bool
    passed: bool


@dataclass(frozen=True)
class CrossValidationReport:
    """Combined validation report for multiple numerical methods."""

    reference_root: float
    validations: tuple[MethodValidation, ...]
    all_passed: bool


def _validate_finite_number(value, name):
    """Ensure a value is a finite real number."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number.")

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    return float(value)


def cross_validate_roots(
    function,
    reference_root,
    approximations,
    root_tolerance=1e-8,
    residual_tolerance=1e-8,
):
    """Validate approximate roots against a reference and residual tolerance."""

    if not callable(function):
        raise TypeError("Function must be callable.")

    reference_root = _validate_finite_number(
        reference_root, "Reference root"
    )
    root_tolerance = _validate_finite_number(
        root_tolerance, "Root tolerance"
    )
    residual_tolerance = _validate_finite_number(
        residual_tolerance, "Residual tolerance"
    )

    if root_tolerance < 0 or residual_tolerance < 0:
        raise ValueError("Tolerances must be non-negative.")

    if not isinstance(approximations, dict):
        raise TypeError("Approximations must be supplied as a dictionary.")

    if not approximations:
        raise ValueError("At least one approximation is required.")

    validations = []

    for method, approximate_root in approximations.items():
        if not isinstance(method, str) or not method.strip():
            raise ValueError("Method names must be non-empty strings.")

        approximate_root = _validate_finite_number(
            approximate_root, f"Approximate root for {method}"
        )

        absolute_error = abs(approximate_root - reference_root)

        residual = function(approximate_root)

        residual = _validate_finite_number(
            residual, f"Residual for {method}"
        )
        absolute_residual = abs(residual)

        root_accurate = absolute_error <= root_tolerance
        residual_acceptable = absolute_residual <= residual_tolerance

        validations.append(
            MethodValidation(
                method=method,
                approximate_root=approximate_root,
                absolute_error=absolute_error,
                absolute_residual=absolute_residual,
                root_accurate=root_accurate,
                residual_acceptable=residual_acceptable,
                passed=root_accurate and residual_acceptable,
            )
        )

    validation_records = tuple(validations)

    return CrossValidationReport(
        reference_root=reference_root,
        validations=validation_records,
        all_passed=all(item.passed for item in validation_records),
    )
