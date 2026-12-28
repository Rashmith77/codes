import numpy as np
import pytest
import matplotlib.axes
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from src.visualization.polynomial_plots import (
    plot_polynomial_png,
    plot_polynomial_html,
)


@pytest.mark.parametrize(
    "plot_function, extension",
    [
        (plot_polynomial_png, "png"),
        (plot_polynomial_html, "html"),
    ],
)
def test_tiny_imaginary_roots_are_not_plotted_as_real(
    tmp_path, monkeypatch, plot_function, extension
):
    """Tiny but nonzero imaginary components must remain complex."""
    roots = (1e-15j, -1e-15j)
    output = tmp_path / f"tiny_imaginary.{extension}"

    if extension == "png":
        plotted_markers = []

        def capture_scatter(self, *args, **kwargs):
            plotted_markers.append((args, kwargs))

        monkeypatch.setattr(
            matplotlib.axes.Axes, "scatter", capture_scatter
        )

        plot_function(1.0, 0.0, 1e-30, roots, output)

        assert plotted_markers == []

    else:
        captured_figures = []

        def capture_write_html(self, *args, **kwargs):
            captured_figures.append(self)

        monkeypatch.setattr(
            go.Figure, "write_html", capture_write_html
        )

        plot_function(1.0, 0.0, 1e-30, roots, output)

        assert len(captured_figures) == 1
        assert len(captured_figures[0].data) == 1
        assert captured_figures[0].data[0].name == "Polynomial"

    assert output.parent.is_dir()


@pytest.mark.parametrize(
    "plot_function, extension",
    [
        (plot_polynomial_png, "png"),
        (plot_polynomial_html, "html"),
    ],
)
def test_real_roots_are_plotted(
    tmp_path, monkeypatch, plot_function, extension
):
    """Genuine real roots must still appear as intercept markers."""
    roots = (3.0, 2.0)
    output = tmp_path / f"real_roots.{extension}"

    if extension == "png":
        plotted_markers = []

        def capture_scatter(self, *args, **kwargs):
            plotted_markers.append((args, kwargs))

        monkeypatch.setattr(
            matplotlib.axes.Axes, "scatter", capture_scatter
        )

        plot_function(1.0, -5.0, 6.0, roots, output)

        assert len(plotted_markers) == 2

    else:
        captured_figures = []

        def capture_write_html(self, *args, **kwargs):
            captured_figures.append(self)

        monkeypatch.setattr(
            go.Figure, "write_html", capture_write_html
        )

        plot_function(1.0, -5.0, 6.0, roots, output)

        assert len(captured_figures) == 1
        assert len(captured_figures[0].data) == 2
        assert captured_figures[0].data[1].name == "Real roots"


@pytest.mark.parametrize(
    "plot_function",
    [plot_polynomial_png, plot_polynomial_html],
)
@pytest.mark.parametrize(
    "num_points",
    [True, False, 1.5, 2.5, "100", 1, 0, -10],
)
def test_invalid_num_points_rejected(
    tmp_path, plot_function, num_points
):
    """Resolution must be an integer of at least two, excluding bool."""
    with pytest.raises(ValueError, match="integer of at least 2"):
        plot_function(
            1.0,
            0.0,
            -1.0,
            (-1.0, 1.0),
            tmp_path / "invalid.png",
            num_points=num_points,
        )


@pytest.mark.parametrize(
    "plot_function, extension",
    [
        (plot_polynomial_png, "png"),
        (plot_polynomial_html, "html"),
    ],
)
def test_numpy_integer_num_points_accepted(
    tmp_path, plot_function, extension
):
    """NumPy integer resolutions should remain supported."""
    output = tmp_path / f"numpy_integer.{extension}"

    result = plot_function(
        1.0,
        0.0,
        -1.0,
        (-1.0, 1.0),
        output,
        num_points=np.int64(500),
    )

    assert result == output
    assert output.is_file()
    assert output.stat().st_size > 0


@pytest.mark.parametrize(
    "roots",
    [None, "invalid", [True], [float("nan")], [complex(1, float("inf"))]],
)
def test_invalid_roots_rejected(tmp_path, roots):
    with pytest.raises((TypeError, ValueError)):
        plot_polynomial_png(
            1.0, 0.0, -1.0, roots, tmp_path / "invalid.png"
        )


@pytest.mark.parametrize(
    "coefficients",
    [(True, 0.0, 1.0), ("1", 0.0, 1.0), (float("inf"), 0.0, 1.0)],
)
def test_invalid_coefficients_rejected(tmp_path, coefficients):
    a, b, c = coefficients
    with pytest.raises((TypeError, ValueError)):
        plot_polynomial_png(
            a, b, c, (-1.0, 1.0), tmp_path / "invalid.png"
        )


@pytest.mark.parametrize(
    "plot_function, extension",
    [
        (plot_polynomial_png, "png"),
        (plot_polynomial_html, "html"),
    ],
)
def test_tiny_nonzero_imaginary_root_is_not_marked_real(
    tmp_path, monkeypatch, plot_function, extension
):
    roots = (2.0 + 1e-13j, 2.0 - 1e-13j)
    output = tmp_path / f"complex.{extension}"

    if extension == "png":
        markers = []
        monkeypatch.setattr(
            matplotlib.axes.Axes,
            "scatter",
            lambda self, *args, **kwargs: markers.append(args),
        )
        plot_function(1.0, -4.0, 4.0, roots, output)
        assert markers == []
    else:
        figures = []
        monkeypatch.setattr(
            go.Figure,
            "write_html",
            lambda self, *args, **kwargs: figures.append(self),
        )
        plot_function(1.0, -4.0, 4.0, roots, output)
        assert len(figures[0].data) == 1


def test_non_finite_curve_rejected(tmp_path):
    with pytest.raises(OverflowError, match="non-finite values"):
        plot_polynomial_png(
            1e308, 0.0, 1e308, (1e308, -1e308),
            tmp_path / "overflow.png",
        )


def test_png_figure_closed_when_save_fails(tmp_path, monkeypatch):
    figures = []
    original_subplots = plt.subplots

    def capture_subplots(*args, **kwargs):
        fig, ax = original_subplots(*args, **kwargs)
        figures.append(fig)
        return fig, ax

    def fail_save(*args, **kwargs):
        raise OSError("simulated save failure")

    monkeypatch.setattr(plt, "subplots", capture_subplots)
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", fail_save)

    with pytest.raises(OSError, match="simulated save failure"):
        plot_polynomial_png(
            1.0, 0.0, -1.0, (-1.0, 1.0), tmp_path / "failure.png"
        )

    assert figures
    assert not plt.fignum_exists(figures[0].number)
