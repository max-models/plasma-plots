"""Interactive output for notebooks and docs: Plotly bundles, 3-D scenes as Plotly figures,
the color bar of vtk.js scenes, decimated exports and the conversion of log scales, filled
contours and paths in axes coordinates."""

import warnings
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

go = pytest.importorskip("plotly.graph_objects")

from maxplotlib.backends.plotly import (  # noqa: E402
    PlotlyConversionWarning,
    plotly_text,
)
from plot_cases import energy  # noqa: E402

import plasma_plots  # noqa: E402
from plasma_plots.plotly_backend import (  # noqa: E402
    PLOTLY_MIME,
    display_bundle,
)
from plasma_plots.plotting import PlotResult  # noqa: E402


@pytest.fixture(autouse=True)
def strict_and_clean():
    with warnings.catch_warnings():
        warnings.simplefilter("error", PlotlyConversionWarning)
        yield
    plt.close("all")


def grid(n=30):
    x = np.linspace(0.0, 1.0, n)
    return np.meshgrid(x, x)


# ---------------------------------------------------------------------------------------------
# Notebook output of Plotly figures
# ---------------------------------------------------------------------------------------------
def test_display_bundle_has_the_plotly_json_html_and_metadata():
    figure = go.Figure(go.Scatter(x=[0, 1], y=[1, 2]))
    data, metadata = display_bundle(figure, title="A line")
    assert set(data) == {PLOTLY_MIME, "text/html", "text/plain"}
    assert data[PLOTLY_MIME]["data"][0]["type"] == "scatter"
    assert "cdn.plot.ly" in data["text/html"]
    assert metadata == {"plotly-figure": {"title": "A line"}}
    assert display_bundle(figure)[1] == {"plotly-figure": {}}


def test_a_plotly_result_displays_its_bundle(monkeypatch):
    import IPython.display

    shown = []
    monkeypatch.setattr(
        IPython.display, "display", lambda *a, **k: shown.append((a, k))
    )
    result = PlotResult(go.Figure(go.Scatter(x=[0], y=[0])), None, [], [], {})
    result._ipython_display_()
    ((args, kwargs),) = shown
    assert PLOTLY_MIME in args[0] and kwargs["raw"] is True
    assert "plotly-figure" in kwargs["metadata"]


# ---------------------------------------------------------------------------------------------
# Conversion of Matplotlib figures
# ---------------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------
# 3-D scenes
# ---------------------------------------------------------------------------------------------
@pytest.fixture
def plotter():
    pv = pytest.importorskip("pyvista")
    pv.OFF_SCREEN = True
    scene = pv.Plotter(off_screen=True)
    sphere = pv.Sphere(theta_resolution=40, phi_resolution=40)
    sphere["v"] = sphere.points[:, 2]
    scene.add_mesh(
        sphere, scalars="v", opacity=0.4, scalar_bar_args={"title": "$B$ [T]"}
    )
    scene.add_mesh(pv.Line((0, 0, 0), (2, 2, 2)), color="black", line_width=2)
    scene.add_points(np.random.default_rng(0).random((6, 3)), color="orange")
    cells = pv.ImageData(dimensions=(4, 4, 4)).extract_surface()
    cells["c"] = np.arange(cells.n_cells, dtype=float)
    scene.add_mesh(cells, scalars="c", show_scalar_bar=False)
    yield scene
    scene.close()


def test_a_scene_converts_to_plotly(plotter):
    from plasma_plots.pyvista_plots import scene_to_plotly

    figure = scene_to_plotly(plotter)
    types = [t.type for t in figure.data]
    assert types.count("mesh3d") == 2 and types.count("scatter3d") == 2
    sphere, *_ = [t for t in figure.data if t.type == "mesh3d"]
    assert sphere.opacity == pytest.approx(0.4)
    assert sphere.intensitymode == "vertex" and sphere.showscale
    assert sphere.colorbar.title.text == plotly_text("$B$ [T]")
    cells = [t for t in figure.data if t.type == "mesh3d"][1]
    assert cells.intensitymode == "cell" and not cells.showscale
    line = next(t for t in figure.data if t.type == "scatter3d" and t.mode == "lines")
    assert np.isnan(line.x[-1])
    points = next(
        t for t in figure.data if t.type == "scatter3d" and t.mode == "markers"
    )
    assert len(points.x) == 6
    assert figure.layout.scene.aspectmode == "data"


def test_large_surfaces_are_decimated_for_plotly(plotter):
    from plasma_plots.pyvista_plots import scene_to_plotly

    sphere = next(
        t for t in scene_to_plotly(plotter, max_faces=500).data if t.type == "mesh3d"
    )
    assert len(sphere.i) <= 600


def test_a_plotly_scene_displays_as_a_plotly_bundle(plotter):
    import plasma_plots

    data, metadata = plasma_plots.scene(
        plotter, backend="plotly", title="Sphere"
    )._repr_mimebundle_()
    assert PLOTLY_MIME in data and metadata == {"plotly-figure": {"title": "Sphere"}}
    assert plasma_plots.scene(plotter).to_plotly().data


def test_scene_options_are_checked(plotter):
    import plasma_plots

    with pytest.raises(ValueError, match="backend"):
        plasma_plots.scene(plotter, backend="three")
    with pytest.raises(ValueError, match="decimate"):
        plasma_plots.scene(plotter, decimate=1.5)


def test_the_vtkjs_page_carries_a_color_bar_and_can_be_decimated(plotter):
    pytest.importorskip("trame_vtk")
    import plasma_plots

    full = plasma_plots.scene(plotter).html()
    assert 'id="pp-bars"' in full and plotly_text("$B$ [T]") in full
    light = plasma_plots.scene(plotter, decimate=0.8).html()
    assert len(light) < len(full)
    sphere = next(iter(plotter.actors.values())).mapper.dataset
    assert sphere.n_points == 40 * 38 + 2  # restored after the export


def test_show_in_a_notebook_displays_the_bundle_once(monkeypatch):
    import IPython.display

    shown = []
    monkeypatch.setattr(
        matplotlib, "get_backend", lambda: "module://matplotlib_inline.backend_inline"
    )
    monkeypatch.setattr(
        IPython.display, "display", lambda *a, **k: shown.append((a, k))
    )
    figure = go.Figure(go.Scatter(x=[0], y=[0]))
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **k: shown.append("own"))
    result = PlotResult(figure, None, [], [], {})
    assert result.show() is result
    result._ipython_display_()  # the cell result: not again
    ((args, kwargs),) = shown
    assert PLOTLY_MIME in args[0] and "plotly-figure" in kwargs["metadata"]


def test_a_figure_block_displays_itself_in_a_notebook(monkeypatch):
    import IPython.display

    shown = []
    monkeypatch.setattr(
        matplotlib, "get_backend", lambda: "module://matplotlib_inline.backend_inline"
    )
    monkeypatch.setattr(
        IPython.display, "display", lambda *a, **k: shown.append((a, k))
    )
    with plasma_plots.figure(1, 2, backend="plotly") as fig:
        energy().plasma.plot.timeseries(ax=fig[0])
        energy().plasma.plot.timeseries(logy=True, ax=fig[1])
    fig._ipython_display_()  # as the cell result: not again
    ((args, kwargs),) = shown
    assert PLOTLY_MIME in args[0] and kwargs["raw"] is True
    with plasma_plots.figure(backend="plotly") as fig:
        pass  # nothing drawn: nothing shown
    assert len(shown) == 1
    monkeypatch.setattr(matplotlib, "get_backend", lambda: "agg")
    with plasma_plots.figure(backend="plotly") as fig:
        energy().plasma.plot.timeseries(ax=fig[0])
    assert len(shown) == 1, "outside a notebook the block shows nothing"


def test_a_figure_block_displays_itself_in_a_kernel_that_draws_off_screen(monkeypatch):
    """A docs build runs the notebooks with the agg backend."""
    import IPython

    shown = []
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **k: shown.append(self))
    monkeypatch.setattr(matplotlib, "get_backend", lambda: "agg")
    for shell, count in (
        (None, 0),
        (SimpleNamespace(), 0),
        (SimpleNamespace(kernel=1), 1),
    ):
        monkeypatch.setattr(IPython, "get_ipython", lambda shell=shell: shell)
        with plasma_plots.figure(backend="plotly") as fig:
            energy().plasma.plot.timeseries(ax=fig[0])
        assert len(shown) == count
