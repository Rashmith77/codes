"""Run and archive a complete scientific-validation experiment."""

from datetime import datetime, timezone
from pathlib import Path

from src.root_finding.scientific_validation import (
    run_all_benchmarks,
    export_benchmark_json,
    export_benchmark_csv,
    analyze_benchmark_efficiency,
    export_efficiency_csv,
    generate_benchmark_html_report,
)

from src.root_finding_pipeline.reproducibility import (
    collect_environment_metadata,
    export_environment_metadata,
    create_checksum_manifest,
)

from src.visualization.benchmark_plots import (
    plot_benchmark_iterations_png,
    plot_benchmark_evaluations_png,
    plot_benchmark_accuracy_png,
    plot_benchmark_efficiency_png,
    plot_benchmark_convergence_png,
)

from src.visualization.benchmark_interactive import (
    plot_benchmark_iterations_html,
    plot_benchmark_evaluations_html,
    plot_benchmark_accuracy_html,
    plot_benchmark_efficiency_html,
    plot_benchmark_convergence_html,
)


def run_scientific_validation_analysis(
    output_root="results/scientific_validation/runs",
):
    """Execute, visualize, report, and archive all benchmark experiments."""

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    run_directory = Path(output_root) / f"run_{timestamp}"

    data_directory = run_directory / "data"
    figures_directory = run_directory / "figures"

    for directory in (data_directory, figures_directory):
        directory.mkdir(parents=True, exist_ok=False)

    # Run all benchmarks.
    benchmark_runs = run_all_benchmarks()

    # Export benchmark results.
    json_path = export_benchmark_json(
        benchmark_runs,
        data_directory / "benchmarks.json",
    )

    csv_path = export_benchmark_csv(
        benchmark_runs,
        data_directory / "benchmarks.csv",
    )

    # Analyze and export method efficiency.
    efficiency = analyze_benchmark_efficiency(benchmark_runs)

    efficiency_path = export_efficiency_csv(
        benchmark_runs,
        data_directory / "efficiency.csv",
    )

    # Generate static visualizations.
    static_plots = (
        (plot_benchmark_iterations_png, "benchmark_iterations.png"),
        (plot_benchmark_evaluations_png, "benchmark_evaluations.png"),
        (plot_benchmark_accuracy_png, "benchmark_accuracy.png"),
        (plot_benchmark_efficiency_png, "benchmark_efficiency.png"),
        (plot_benchmark_convergence_png, "benchmark_convergence.png"),
    )

    for plot_function, filename in static_plots:
        plot_function(benchmark_runs, figures_directory / filename)

    # Generate interactive visualizations.
    interactive_plots = (
        (plot_benchmark_iterations_html, "benchmark_iterations.html"),
        (plot_benchmark_evaluations_html, "benchmark_evaluations.html"),
        (plot_benchmark_accuracy_html, "benchmark_accuracy.html"),
        (plot_benchmark_efficiency_html, "benchmark_efficiency.html"),
        (plot_benchmark_convergence_html, "benchmark_convergence.html"),
    )

    for plot_function, filename in interactive_plots:
        plot_function(benchmark_runs, figures_directory / filename)

    # Record environment and experiment configuration.
    metadata = collect_environment_metadata()
    metadata["experiment"] = {
        "benchmark_count": len(benchmark_runs),
        "benchmarks": [
            run.benchmark_id for run in benchmark_runs
        ],
        "methods_per_benchmark": 5,
        "total_method_runs": sum(
            len(run.method_results) for run in benchmark_runs
        ),
        "validation": (
            "Reference-root error and original-function residual"
        ),
    }

    metadata_path = export_environment_metadata(
        metadata,
        data_directory / "environment_metadata.json",
    )

    # Generate the integrated HTML report.
    report_path = generate_benchmark_html_report(
        benchmark_runs,
        output_path=run_directory / "report.html",
        figure_dir=figures_directory,
    )

    # Create checksums after every artifact has been generated.
    checksum_path = create_checksum_manifest(run_directory)

    # Print experiment summary.
    print("\n" + "=" * 78)
    print("SCIENTIFIC VALIDATION BENCHMARK SUMMARY")
    print("=" * 78)

    print(
        f"{'Benchmark':<22} {'Method':<20} "
        f"{'Iterations':>11} {'Evaluations':>12} {'Passed':>8}"
    )
    print("-" * 78)

    for run in benchmark_runs:
        for result in run.method_results:
            print(
                f"{run.benchmark_id:<22} "
                f"{result.method:<20} "
                f"{result.iterations:>11} "
                f"{result.function_evaluations:>12} "
                f"{str(result.passed):>8}"
            )

    print("-" * 78)

    total_methods = sum(len(run.method_results) for run in benchmark_runs)
    passed_methods = sum(
        result.passed
        for run in benchmark_runs
        for result in run.method_results
    )

    print(f"Benchmarks:       {len(benchmark_runs)}")
    print(f"Method runs:      {total_methods}")
    print(f"Passed:           {passed_methods}")
    print(f"Failed:           {total_methods - passed_methods}")

    print("\nEXPORTED ARTIFACTS")
    print(f"JSON:       {json_path}")
    print(f"CSV:        {csv_path}")
    print(f"Efficiency: {efficiency_path}")
    print(f"Metadata:   {metadata_path}")
    print(f"Report:     {report_path}")
    print(f"Checksums:  {checksum_path}")
    print(f"Figures:    {figures_directory}")
    print(f"\nRun archive: {run_directory}")

    return {
        "benchmark_runs": benchmark_runs,
        "efficiency": efficiency,
        "run_directory": run_directory,
        "json_path": json_path,
        "csv_path": csv_path,
        "efficiency_path": efficiency_path,
        "metadata_path": metadata_path,
        "report_path": report_path,
        "checksum_path": checksum_path,
    }


if __name__ == "__main__":
    run_scientific_validation_analysis()
