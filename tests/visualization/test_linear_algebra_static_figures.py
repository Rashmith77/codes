"""Regression tests for the linear algebra static visualizations."""

from pathlib import Path

from linear_algebra_pipeline.demonstrations import run_all_demonstrations
from visualization.linear_algebra_plots import (
    plot_transformation_dashboard,
)


def test_transformation_dashboard_generates_nonempty_png(tmp_path):
    """The transformation dashboard must generate a valid PNG file."""
    results = run_all_demonstrations()
    output_path = tmp_path / "transformation_dashboard.png"

    generated_path = plot_transformation_dashboard(
        results=results,
        output_path=output_path,
        dpi=100,
    )

    assert isinstance(generated_path, Path)
    assert generated_path.is_file()
    assert generated_path.stat().st_size > 0

    with generated_path.open("rb") as image_file:
        assert image_file.read(8) == b"\x89PNG\r\n\x1a\n"
