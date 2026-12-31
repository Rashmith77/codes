"""Scientific validation tools for numerical root-finding methods."""

from .benchmarks import (
    RootFindingBenchmark,
    get_benchmark,
    list_benchmarks,
)

from .error_analysis import (
    ErrorMetrics,
    calculate_absolute_error,
    calculate_relative_error,
    calculate_absolute_residual,
    calculate_error_metrics,
)

from .convergence_analysis import (
    ConvergenceAnalysis,
    estimate_convergence_order,
    classify_convergence,
    analyze_convergence,
)

from .cross_validation import (
    MethodValidation,
    CrossValidationReport,
    cross_validate_roots,
)

from .workflow import (
    MethodScientificReport,
    ScientificValidationReport,
    run_scientific_validation,
)

__all__ = [
    "RootFindingBenchmark",
    "get_benchmark",
    "list_benchmarks",
    "ErrorMetrics",
    "calculate_absolute_error",
    "calculate_relative_error",
    "calculate_absolute_residual",
    "calculate_error_metrics",
    "ConvergenceAnalysis",
    "estimate_convergence_order",
    "classify_convergence",
    "analyze_convergence",
    "MethodValidation",
    "CrossValidationReport",
    "cross_validate_roots",
    "MethodScientificReport",
    "ScientificValidationReport",
    "run_scientific_validation",
]

from .benchmark_runner import (
    BenchmarkMethodResult,
    BenchmarkRun,
    run_benchmark,
    run_all_benchmarks,
)

__all__.extend([
    "BenchmarkMethodResult",
    "BenchmarkRun",
    "run_benchmark",
    "run_all_benchmarks",
])

from .benchmark_reporting import (
    BenchmarkEfficiency,
    analyze_benchmark_efficiency,
    export_benchmark_json,
    export_benchmark_csv,
    export_efficiency_csv,
)

__all__.extend([
    "BenchmarkEfficiency",
    "analyze_benchmark_efficiency",
    "export_benchmark_json",
    "export_benchmark_csv",
    "export_efficiency_csv",
])

from .benchmark_report import generate_benchmark_html_report

__all__.append("generate_benchmark_html_report")
