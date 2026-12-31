from src.root_finding_pipeline.run_analysis import (
    run_root_finding_analysis,
)


def test_complete_pipeline_creates_all_artifacts(tmp_path):
    result = run_root_finding_analysis(output_root=tmp_path)

    run_directory = result["run_directory"]

    expected_files = [
        "data/comparison.json",
        "data/comparison.csv",
        "figures/convergence.png",
        "figures/residuals.png",
        "figures/method_comparison.png",
        "figures/root_approximations.png",
        "html/convergence.html",
        "html/residuals.html",
        "html/method_comparison.html",
        "html/root_approximations.html",
    ]

    for relative_path in expected_files:
        artifact = run_directory / relative_path
        assert artifact.is_file(), f"Missing artifact: {relative_path}"
        assert artifact.stat().st_size > 0

    assert len(result["comparison"]) == 6
    assert all(
        item.converged
        for item in result["comparison"].values()
    )


def test_pipeline_creates_separate_run_archives(tmp_path):
    first = run_root_finding_analysis(output_root=tmp_path)
    second = run_root_finding_analysis(output_root=tmp_path)

    assert first["run_directory"] != second["run_directory"]
    assert first["run_directory"].is_dir()
    assert second["run_directory"].is_dir()
