from src.root_finding.scientific_validation.unified_comparison import (
    run_unified_comparison,
)


def test_unified_comparison_runs_five_benchmarks():
    runs = run_unified_comparison()

    assert len(runs) == 5


def test_each_benchmark_contains_fourteen_results():
    runs = run_unified_comparison()

    for run in runs:
        assert len(run.method_results) == 14


def test_each_benchmark_contains_seven_project_and_seven_scipy_results():
    runs = run_unified_comparison()

    for run in runs:
        project_results = [
            result for result in run.method_results
            if result.source == "project"
        ]
        scipy_results = [
            result for result in run.method_results
            if result.source == "scipy"
        ]

        assert len(project_results) == 7
        assert len(scipy_results) == 7


def test_all_unified_benchmarks_pass():
    runs = run_unified_comparison()

    assert all(run.all_passed for run in runs)


def test_all_results_have_accuracy_metrics():
    runs = run_unified_comparison()

    for run in runs:
        for result in run.method_results:
            assert result.absolute_error is not None
            assert result.absolute_residual is not None
            assert result.passed


def test_all_results_have_function_evaluation_counts():
    runs = run_unified_comparison()

    for run in runs:
        for result in run.method_results:
            assert result.function_evaluations > 0


def test_fixed_point_scipy_iteration_count_remains_unavailable():
    runs = run_unified_comparison()

    for run in runs:
        result = next(
            result for result in run.method_results
            if result.source == "scipy"
            and result.method == "Fixed-Point (SciPy)"
        )

        assert result.iterations is None


def test_project_and_scipy_results_are_distinguished():
    runs = run_unified_comparison()

    for run in runs:
        sources = {result.source for result in run.method_results}
        assert sources == {"project", "scipy"}


def test_unified_result_preserves_reference_root():
    runs = run_unified_comparison()

    expected_roots = {
        "linear": 3.0,
        "quadratic": 2.0,
        "cubic": 1.5213797068045676,
        "exponential": 1.0986122886681098,
        "multiple_root": 2.0,
    }

    for run in runs:
        assert run.reference_root == expected_roots[run.benchmark_id]
