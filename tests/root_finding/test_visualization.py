"""Tests for root-finding visualization functions."""

import matplotlib
matplotlib.use("Agg")

import pytest

from src.root_finding.comparison import compare_root_finding_methods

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


def f(x):
    return x**3 - x - 2


def g(x):
    return (x + 2) ** (1 / 3)


@pytest.fixture
def comparison():
    return compare_root_finding_methods(
        f,
        interval=(1, 2),
        fixed_point_g=g,
        fixed_point_x0=1.5,
        newton_x0=1.5,
        derivative=lambda x: 3 * x**2 - 1,
        secant_x0=1,
        secant_x1=2,
        reference_root=1.5213797068,
    )


@pytest.mark.parametrize(
    "plot_function",
    [
        plot_convergence_png,
        plot_convergence_html,
        plot_method_comparison_png,
        plot_method_comparison_html,
    ],
)
def test_comparison_visualizations(plot_function, comparison, tmp_path):
    output = tmp_path / "plot_output"

    result = plot_function(comparison, output_path=output)

    assert result.exists()
    assert result.stat().st_size > 0


@pytest.mark.parametrize(
    "plot_function",
    [plot_residuals_png, plot_residuals_html],
)
def test_residual_visualizations(plot_function, comparison, tmp_path):
    output = tmp_path / "residual_output"

    result = plot_function(comparison, f, output_path=output)

    assert result.exists()
    assert result.stat().st_size > 0


@pytest.mark.parametrize(
    "plot_function",
    [
        plot_root_approximations_png,
        plot_root_approximations_html,
    ],
)
def test_root_approximation_visualizations(
    plot_function, comparison, tmp_path
):
    output = tmp_path / "root_output"

    result = plot_function(
        f,
        comparison,
        output_path=output,
    )

    assert result.exists()
    assert result.stat().st_size > 0


def test_visualization_rejects_empty_comparison(tmp_path):
    with pytest.raises(ValueError):
        plot_convergence_png(
            {},
            output_path=tmp_path / "invalid.png",
        )


def test_visualization_rejects_non_callable_function(
    comparison, tmp_path
):
    with pytest.raises(TypeError):
        plot_residuals_png(
            comparison,
            10,
            output_path=tmp_path / "invalid.png",
        )


def test_root_plot_rejects_invalid_interval(comparison, tmp_path):
    with pytest.raises(ValueError):
        plot_root_approximations_png(
            f,
            comparison,
            interval=(2, 1),
            output_path=tmp_path / "invalid.png",
        )
