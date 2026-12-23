"""PlotResult.to_canvas: a plot as a maxplotlib canvas."""

import sys
import warnings

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.artist import Artist  # noqa: E402

pytest.importorskip("maxplotlib")
from maxplotlib import Canvas  # noqa: E402
from plot_cases import CASES, energy, torus_field  # noqa: E402

import plasma_plots  # noqa: E402
from plasma_plots.mpi import SkippedPlot  # noqa: E402
from plasma_plots.plotting import PlotResult  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:The input coordinates to pcolormesh")

# plots that are not still figures
MOVING = {
    "animation",
    "line_animation",
    "viewer",
    "view_viewer",
    "view_animation",
    "ds_animation",
}


@pytest.fixture(autouse=True)
def clean():
    yield
    plt.close("all")


def drawn(canvas):
    """The canvas drawn with Matplotlib."""
    figure = canvas.render(backend="matplotlib")[0]
    figure.canvas.draw()
    return figure


def assert_same_axes(new, old):
    for name in ("xlabel", "ylabel", "title", "xscale", "yscale"):
        assert getattr(new, f"get_{name}")() == getattr(old, f"get_{name}")()
    assert new.get_xlim() == pytest.approx(old.get_xlim())
    assert new.get_ylim() == pytest.approx(old.get_ylim())


@pytest.mark.parametrize("name", sorted(set(CASES) - MOVING))
def test_every_still_plot_converts(name):
    result = CASES[name]()
    result.fig.canvas.draw()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", "The input coordinates to pcolormesh")
        # copying a Matplotlib figure copies an itertools counter
        warnings.filterwarnings("ignore", "Pickle, copy, and deepcopy support")
        canvas = result.to_canvas()
    assert isinstance(canvas, Canvas)
    new = drawn(canvas)
    assert len(new.axes) == len(result.fig.axes)


def test_a_line_plot_keeps_its_labels_limits_and_data():
    result = energy().plasma.plot.timeseries(logy=True)
    new = drawn(result.to_canvas()).axes[0]
    old = result.fig.axes[0]
    assert_same_axes(new, old)
    assert old.get_xlabel() and old.get_ylabel()
    assert len(new.lines) == len(old.lines) > 0
    for a, b in zip(new.lines, old.lines):
        np.testing.assert_array_equal(a.get_xydata(), b.get_xydata())


def test_a_colour_map_keeps_its_values_and_its_colour_bar():
    result = torus_field().isel(t=-1, eta3=0).plasma.plot.slice(x="eta1", y="eta2")
    figure = drawn(result.to_canvas())
    assert len(figure.axes) == len(result.fig.axes) == 2
    assert_same_axes(figure.axes[0], result.fig.axes[0])
    bar, old_bar = figure.axes[1], result.fig.axes[1]
    assert bar.get_ylabel() == old_bar.get_ylabel() != ""
    new, old = (f.axes[0].collections[0] for f in (figure, result.fig))
    np.testing.assert_array_equal(new.get_array(), old.get_array())
    assert new.get_clim() == old.get_clim()
    # the canvas draws the bar over the whole colour range, also where the plot trimmed it
    assert bar.get_ylim() == pytest.approx(new.get_clim())
    assert new.get_cmap().name == old.get_cmap().name


def test_panels_keep_their_places_and_the_canvas_can_be_edited():
    with plasma_plots.figure(2, 2) as fig:
        energy().plasma.plot.timeseries(ax=fig[0])
        energy().plasma.plot.timeseries(logy=True, ax=fig[3])
    canvas = fig.result.to_canvas()
    assert (canvas.nrows, canvas.ncols) == (2, 2)
    canvas.subplot(0, 1).plot([0.0, 1.0], [2.0, 3.0])  # an empty panel
    canvas.subplot(1, 1).set_ylabel("changed")
    axes = drawn(canvas).axes
    assert_same_axes(axes[0], fig.fig.axes[0])
    np.testing.assert_array_equal(axes[1].lines[0].get_ydata(), [2.0, 3.0])
    assert axes[3].get_yscale() == "log"
    assert axes[3].get_ylabel() == "changed"
    assert fig.fig.axes[3].get_ylabel() != "changed"  # the canvas is a copy
    assert not fig.fig.axes[1].lines


def test_a_closed_figure_converts():
    result = energy().plasma.plot.timeseries()
    plt.close(result.fig)
    assert len(drawn(result.to_canvas()).axes[0].lines) == len(result.ax.lines)
    result = energy().plasma.plot.timeseries()
    result.to_canvas(close=True)
    assert not plt.fignum_exists(result.fig.number)


def test_what_cannot_be_converted_is_named():
    class Sparks(Artist):
        """An artist from outside Matplotlib, whose drawing maxplotlib cannot know."""

    result = energy().plasma.plot.timeseries()
    result.fig.axes[0].add_artist(Sparks())
    with pytest.raises(NotImplementedError, match="Sparks"):
        result.to_canvas()
    with pytest.warns(UserWarning, match="Sparks"):
        assert isinstance(result.to_canvas(strict=False), Canvas)


@pytest.mark.parametrize("backend", ["plotly", "tikz"])
def test_a_figure_of_another_backend_is_refused(backend):
    pytest.importorskip("plotly")
    result = energy().plasma.plot.timeseries(backend=backend)
    with pytest.raises(TypeError, match=r"(Plotly figure|TikzFigure) cannot be.*draw"):
        result.to_canvas()


def test_an_animation_is_refused():
    animation = CASES["animation"]()
    with pytest.raises(TypeError, match="Animation cannot be.*the one frame"):
        PlotResult(animation).to_canvas()
    animation._draw_was_started = True  # never shown here
    pytest.importorskip("plotly")
    with pytest.raises(TypeError, match="Plotly figure cannot be.*the one frame"):
        CASES["animation"](backend="plotly").to_canvas()


def test_a_skipped_plot_has_no_canvas():
    skipped = SkippedPlot("plot_slice", rank=1)
    assert skipped.to_canvas() is skipped


def test_without_maxplotlib_the_error_names_the_install_command(monkeypatch):
    monkeypatch.setitem(sys.modules, "maxplotlib", None)
    with pytest.raises(ImportError, match="uv pip install"):
        energy().plasma.plot.timeseries().to_canvas()
