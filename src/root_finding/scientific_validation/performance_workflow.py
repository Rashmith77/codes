from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.root_finding.scientific_validation.unified_comparison import (
    run_unified_comparison,
)
from src.root_finding.scientific_validation.performance_analysis import (
    analyze_unified_performance,
)
from src.root_finding.scientific_validation.performance_reporting import (
    export_performance_json,
    export_performance_csv,
)
from src.visualization.performance_plots import (
    plot_performance_success_png,
    plot_performance_evaluations_png,
    plot_performance_iterations_png,
    plot_performance_accuracy_png,
)
from src.root_finding_pipeline.reproducibility import (
    collect_environment_metadata,
    export_environment_metadata,
    create_checksum_manifest,
)


@dataclass(frozen=True)
class PerformanceWorkflowResult:
    benchmark_runs: tuple
    summaries: tuple
    run_directory: Path
    json_path: Path
    csv_path: Path
    metadata_path: Path
    checksum_path: Path
    figure_paths: tuple


def run_performance_workflow(
    output_root="results/scientific_validation/performance",
    root_tolerance=1e-8,
    residual_tolerance=1e-8,
):
    """Run, analyze, export, and archive unified performance benchmarks."""

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_directory = Path(output_root) / f"run_{timestamp}"
    data_directory = run_directory / "data"
    figures_directory = run_directory / "figures"

    for directory in (data_directory, figures_directory):
        directory.mkdir(parents=True, exist_ok=False)

    benchmark_runs = run_unified_comparison(
        root_tolerance=root_tolerance,
        residual_tolerance=residual_tolerance,
    )

    summaries = analyze_unified_performance(benchmark_runs)

    json_path = export_performance_json(
        summaries,
        data_directory / "performance.json",
    )

    csv_path = export_performance_csv(
        summaries,
        data_directory / "performance.csv",
    )

    figure_paths = (
        plot_performance_success_png(
            summaries,
            figures_directory / "success_rates.png",
        ),
        plot_performance_evaluations_png(
            summaries,
            figures_directory / "function_evaluations.png",
        ),
        plot_performance_iterations_png(
            summaries,
            figures_directory / "iterations.png",
        ),
        plot_performance_accuracy_png(
            summaries,
            figures_directory / "accuracy.png",
        ),
    )

    metadata = collect_environment_metadata()
    metadata["experiment"] = {
        "type": "unified_root_finding_performance",
        "benchmark_count": len(benchmark_runs),
        "method_summary_count": len(summaries),
        "sources": ["project", "scipy"],
        "root_tolerance": root_tolerance,
        "residual_tolerance": residual_tolerance,
        "all_benchmarks_passed": all(
            run.all_passed for run in benchmark_runs
        ),
    }

    metadata_path = export_environment_metadata(
        metadata,
        data_directory / "environment_metadata.json",
    )

    checksum_path = create_checksum_manifest(run_directory)

    print("\n" + "=" * 76)
    print("UNIFIED ROOT-FINDING PERFORMANCE ANALYSIS")
    print("=" * 76)

    print(f"Benchmarks: {len(benchmark_runs)}")
    print(f"Method summaries: {len(summaries)}")
    print(
        "All benchmark results passed: "
        f"{all(run.all_passed for run in benchmark_runs)}"
    )

    print("\nPERFORMANCE SUMMARY")
    print("-" * 76)

    for item in summaries:
        iterations = (
            f"{item.average_iterations:.2f}"
            if item.average_iterations is not None
            else "N/A"
        )

        print(
            f"{item.source:<8} "
            f"{item.method:<25} "
            f"success={item.success_rate:>6.1%} "
            f"iterations={iterations:>8} "
            f"function_evaluations="
            f"{item.average_function_evaluations:.2f}"
        )

    print("\nEXPORTED FILES")
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")
    print(f"Figures: {figures_directory}")
    print(f"Metadata: {metadata_path}")
    print(f"Checksums: {checksum_path}")
    print(f"\nRun archive: {run_directory}")

    return PerformanceWorkflowResult(
        benchmark_runs=benchmark_runs,
        summaries=summaries,
        run_directory=run_directory,
        json_path=json_path,
        csv_path=csv_path,
        metadata_path=metadata_path,
        checksum_path=checksum_path,
        figure_paths=figure_paths,
    )
