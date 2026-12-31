"""Unified scientific-validation workflow for root-finding methods."""

from dataclasses import dataclass

from src.root_finding.scientific_validation.benchmarks import get_benchmark
from src.root_finding.scientific_validation.error_analysis import (
    calculate_error_metrics,
)
from src.root_finding.scientific_validation.convergence_analysis import (
    analyze_convergence,
)
from src.root_finding.scientific_validation.cross_validation import (
    cross_validate_roots,
    MethodValidation,
)


@dataclass(frozen=True)
class MethodScientificReport:
    """Complete scientific-validation results for one method."""

    method: str
    error_metrics: object
    cross_validation: MethodValidation
    convergence_analysis: object | None


@dataclass(frozen=True)
class ScientificValidationReport:
    """Complete validation report for a benchmark."""

    benchmark_name: str
    reference_root: float
    method_reports: tuple[MethodScientificReport, ...]
    all_passed: bool


def run_scientific_validation(
    benchmark_name,
    approximations,
    convergence_errors=None,
    root_tolerance=1e-8,
    residual_tolerance=1e-8,
):
    """Run error, convergence, and cross-validation analyses."""

    benchmark = get_benchmark(benchmark_name)

    if not isinstance(approximations, dict):
        raise TypeError("Approximations must be supplied as a dictionary.")

    if convergence_errors is not None:
        if not isinstance(convergence_errors, dict):
            raise TypeError("Convergence errors must be a dictionary.")

        unknown_methods = set(convergence_errors) - set(approximations)

        if unknown_methods:
            raise ValueError(
                f"Convergence errors contain unknown methods: "
                f"{sorted(unknown_methods)}"
            )

    validation = cross_validate_roots(
        function=benchmark.function,
        reference_root=benchmark.reference_root,
        approximations=approximations,
        root_tolerance=root_tolerance,
        residual_tolerance=residual_tolerance,
    )

    validation_by_method = {
        item.method: item for item in validation.validations
    }

    method_reports = []

    for method, approximate_root in approximations.items():
        metrics = calculate_error_metrics(
            benchmark.function,
            approximate_root,
            benchmark.reference_root,
        )

        convergence = None

        if convergence_errors is not None and method in convergence_errors:
            convergence = analyze_convergence(convergence_errors[method])

        method_reports.append(
            MethodScientificReport(
                method=method,
                error_metrics=metrics,
                cross_validation=validation_by_method[method],
                convergence_analysis=convergence,
            )
        )

    reports = tuple(method_reports)

    return ScientificValidationReport(
        benchmark_name=benchmark_name,
        reference_root=benchmark.reference_root,
        method_reports=reports,
        all_passed=validation.all_passed,
    )
