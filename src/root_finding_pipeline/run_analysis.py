"""
Module: run_analysis.py

Purpose:
    Execute and archive a comparative numerical
    root-finding experiment.
"""

from datetime import datetime, timezone
from pathlib import Path

from src.root_finding.comparison import compare_root_finding_methods

from src.root_finding_pipeline.data_export import (
    export_comparison_csv,
    export_comparison_json,
)

from src.root_finding_pipeline.reproducibility import (
    collect_environment_metadata,
    export_environment_metadata,
    create_checksum_manifest,
)

from src.reporting.root_finding_report import (
    generate_root_finding_report,
)

from src.visualization.root_finding_plots import (
    plot_convergence_png,
    plot_convergence_html,
    plot_residuals_png,
    plot_residuals_html,
    plot_method_comparison_png,
    plot_method_comparison_html,
    plot_root_approximations_png,
    plot_root_approximations_html,
)


def benchmark_function(x):
    """Benchmark equation: x^3 - x - 2 = 0."""
    return x**3 - x - 2


def benchmark_derivative(x):
    """Analytical derivative of the benchmark equation."""
    return 3 * x**2 - 1


def benchmark_fixed_point(x):
    """Fixed-point mapping for the benchmark equation."""
    return (x + 2) ** (1 / 3)


def run_root_finding_analysis(
    output_root="results/root_finding/runs",
):
    """Run all seven methods and save a complete experiment."""

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_directory = Path(output_root) / f"run_{timestamp}"

    data_directory = run_directory / "data"
    figures_directory = run_directory / "figures"
    html_directory = run_directory / "html"

    for directory in (
        data_directory,
        figures_directory,
        html_directory,
    ):
        directory.mkdir(parents=True, exist_ok=False)

    reference_root = 1.5213797068045676

    comparison = compare_root_finding_methods(
        f=benchmark_function,
        interval=(1.0, 2.0),
        fixed_point_g=benchmark_fixed_point,
        fixed_point_x0=1.5,
        newton_x0=1.5,
        derivative=benchmark_derivative,
        secant_x0=1.0,
        secant_x1=2.0,
        reference_root=reference_root,
        abs_tol=1e-12,
        rel_tol=1e-12,
        residual_tol=1e-10,
        max_iterations=1000,
    )

    # Export structured numerical results.
    json_path = export_comparison_json(
        comparison,
        data_directory / "comparison.json",
    )

    csv_path = export_comparison_csv(
        comparison,
        data_directory / "comparison.csv",
    )

    # Generate static figures.
    plot_convergence_png(
        comparison,
        figures_directory / "convergence.png",
    )

    plot_residuals_png(
        comparison,
        benchmark_function,
        figures_directory / "residuals.png",
    )

    plot_method_comparison_png(
        comparison,
        figures_directory / "method_comparison.png",
    )

    plot_root_approximations_png(
        benchmark_function,
        comparison,
        interval=(1.0, 2.0),
        output_path=figures_directory / "root_approximations.png",
    )

    # Generate interactive HTML visualizations.
    plot_convergence_html(
        comparison,
        html_directory / "convergence.html",
    )

    plot_residuals_html(
        comparison,
        benchmark_function,
        html_directory / "residuals.html",
    )

    plot_method_comparison_html(
        comparison,
        html_directory / "method_comparison.html",
    )

    plot_root_approximations_html(
        benchmark_function,
        comparison,
        interval=(1.0, 2.0),
        output_path=html_directory / "root_approximations.html",
    )

    # Record execution environment.
    metadata = collect_environment_metadata()
    metadata["experiment"] = {
        "equation": "f(x) = x^3 - x - 2",
        "interval": [1.0, 2.0],
        "reference_root": reference_root,
        "methods": list(comparison.keys()),
        "absolute_tolerance": 1e-12,
        "relative_tolerance": 1e-12,
        "residual_tolerance": 1e-10,
        "maximum_iterations": 1000,
    }

    metadata_path = export_environment_metadata(
        metadata,
        data_directory / "environment_metadata.json",
    )

    # Generate the scientific HTML report.
    report_path = generate_root_finding_report(
        comparison,
        metadata,
        run_directory / "report.html",
    )

    # Generate checksums after all experiment files exist.
    checksum_path = create_checksum_manifest(run_directory)

    # Display experiment summary.
    print("\n" + "=" * 76)
    print("NUMERICAL ROOT-FINDING COMPARISON")
    print("=" * 76)

    print(f"{'Method':<18} {'Root':>18} {'Iterations':>12} {'Evaluations':>13}")
    print("-" * 76)

    for name, item in comparison.items():
        print(
            f"{name:<18} "
            f"{item.root:>18.12f} "
            f"{item.iterations:>12} "
            f"{item.function_evaluations:>13}"
        )

    print("-" * 76)

    for name, item in comparison.items():
        print(
            f"{name}: "
            f"converged={item.converged}, "
            f"residual={item.absolute_residual:.6e}, "
            f"status={item.status}"
        )

    print("\nEXPORTED FILES")
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")
    print(f"Figures: {figures_directory}")
    print(f"HTML:    {html_directory}")
    print(f"\nRun archive: {run_directory}")

    return {
        "comparison": comparison,
        "run_directory": run_directory,
        "json_path": json_path,
        "csv_path": csv_path,
    }


if __name__ == "__main__":
    run_root_finding_analysis()
