"""Tests for numerical root-finding cross-validation."""

import math

import pytest

from src.root_finding.scientific_validation.cross_validation import (
    CrossValidationReport,
    MethodValidation,
    cross_validate_roots,
)


def test_valid_roots_pass_cross_validation():
    report = cross_validate_roots(
        lambda x: x**2 - 4,
        2.0,
        {"Newton": 2.0, "Secant": 2.000000001},
    )

    assert isinstance(report, CrossValidationReport)
    assert report.all_passed
    assert len(report.validations) == 2


def test_validation_records_are_immutable():
    report = cross_validate_roots(
        lambda x: x - 3,
        3.0,
        {"Bisection": 3.0},
    )

    with pytest.raises(AttributeError):
        report.validations[0].passed = False


def test_method_validation_record():
    report = cross_validate_roots(
        lambda x: x - 3,
        3.0,
        {"Newton": 3.0},
    )

    result = report.validations[0]

    assert isinstance(result, MethodValidation)
    assert result.method == "Newton"
    assert result.absolute_error == 0
    assert result.absolute_residual == 0
    assert result.passed


def test_inaccurate_root_fails():
    report = cross_validate_roots(
        lambda x: x**2 - 4,
        2.0,
        {"Method A": 2.1},
    )

    assert not report.all_passed
    assert not report.validations[0].root_accurate


def test_residual_failure_is_detected():
    report = cross_validate_roots(
        lambda x: x**2 - 4,
        2.0,
        {"Method A": 2.001},
        root_tolerance=0.01,
        residual_tolerance=1e-8,
    )

    result = report.validations[0]

    assert result.root_accurate
    assert not result.residual_acceptable
    assert not result.passed


def test_root_error_failure_is_detected():
    report = cross_validate_roots(
        lambda x: x - 2,
        2.0,
        {"Method A": 2.1},
        root_tolerance=1e-8,
        residual_tolerance=1.0,
    )

    result = report.validations[0]

    assert not result.root_accurate
    assert result.residual_acceptable
    assert not result.passed


def test_zero_tolerances_are_allowed():
    report = cross_validate_roots(
        lambda x: x - 2,
        2.0,
        {"Exact": 2.0},
        root_tolerance=0,
        residual_tolerance=0,
    )

    assert report.all_passed


def test_negative_tolerance_is_rejected():
    with pytest.raises(ValueError):
        cross_validate_roots(
            lambda x: x - 2,
            2.0,
            {"Method": 2.0},
            root_tolerance=-1,
        )


def test_non_callable_function_is_rejected():
    with pytest.raises(TypeError):
        cross_validate_roots(
            "not callable",
            2.0,
            {"Method": 2.0},
        )


def test_empty_approximations_are_rejected():
    with pytest.raises(ValueError):
        cross_validate_roots(lambda x: x - 2, 2.0, {})


def test_non_dictionary_approximations_are_rejected():
    with pytest.raises(TypeError):
        cross_validate_roots(
            lambda x: x - 2,
            2.0,
            [2.0],
        )


@pytest.mark.parametrize("value", [True, "2", None])
def test_invalid_reference_root_is_rejected(value):
    with pytest.raises(TypeError):
        cross_validate_roots(
            lambda x: x - 2,
            value,
            {"Method": 2.0},
        )


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_reference_root_is_rejected(value):
    with pytest.raises(ValueError):
        cross_validate_roots(
            lambda x: x - 2,
            value,
            {"Method": 2.0},
        )


@pytest.mark.parametrize("value", [True, "2", None])
def test_invalid_approximate_root_is_rejected(value):
    with pytest.raises(TypeError):
        cross_validate_roots(
            lambda x: x - 2,
            2.0,
            {"Method": value},
        )


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_approximate_root_is_rejected(value):
    with pytest.raises(ValueError):
        cross_validate_roots(
            lambda x: x - 2,
            2.0,
            {"Method": value},
        )


def test_non_finite_function_output_is_rejected():
    with pytest.raises(ValueError):
        cross_validate_roots(
            lambda x: math.nan,
            2.0,
            {"Method": 2.0},
        )


def test_non_numeric_function_output_is_rejected():
    with pytest.raises(TypeError):
        cross_validate_roots(
            lambda x: "invalid",
            2.0,
            {"Method": 2.0},
        )


def test_invalid_method_name_is_rejected():
    with pytest.raises(ValueError):
        cross_validate_roots(
            lambda x: x - 2,
            2.0,
            {"": 2.0},
        )


def test_multiple_methods_are_checked_independently():
    report = cross_validate_roots(
        lambda x: x - 2,
        2.0,
        {
            "Accurate method": 2.0,
            "Inaccurate method": 2.5,
        },
    )

    assert report.validations[0].passed
    assert not report.validations[1].passed
    assert not report.all_passed
