"""backend="plotly": every Matplotlib accessor plot converts to Plotly, showing the same data."""

import functools
import inspect
import re
import warnings

import matplotlib
import numpy as np
import pytest
import xarray as xr

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

go = pytest.importorskip("plotly.graph_objects")

from plot_cases import CASES, energy, orbits, torus_field, wave  # noqa: E402

import plasma_plots  # noqa: E402
from plasma_plots import accessors, output_accessors  # noqa: E402
from plasma_plots.mpi import SkippedPlot  # noqa: E402
from plasma_plots.plotly_backend import (
    ConversionWarning,  # noqa: E402
    plotly_text,
    to_plotly,
)
from plasma_plots.plotting import PlotResult, plot_slice  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:The input coordinates to pcolormesh")


@pytest.fixture(autouse=True)
def strict_and_clean():
    """Every conversion here must be complete, and leave no figures behind."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConversionWarning)
        yield
    plt.close("all")
    assert plasma_plots.get_backend() == "matplotlib"


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_plot_converts_completely(name):
    before = set(plt.get_fignums())
    result = CASES[name](backend="plotly")
    assert isinstance(result, PlotResult)
    assert isinstance(result.fig, go.Figure)
    assert result.ax is None
    assert list(result.artists) == list(result.fig.data)
    assert result.fig.data, "the figure has traces"
    assert set(plt.get_fignums()) == before, (
        "the Matplotlib figures drawn for the conversion are closed"
    )


def test_every_matplotlib_plot_method_has_the_backend_option():
    """New plot methods get it too (with the decorator), except PyVista views, file exports and configuration."""
    without = {
        "ArrayPlots": {
            "volume",
            "isosurface",
            "slices_3d",
            "glyphs",
            "streamlines",
            "movie",
            "view",
            "frames",
        },
        "SliceView": {"save_frames"},
        "DatasetPlots": {
            "orbits_3d",
            "coils_3d",
            # composed figures, saved and converted by plasma_plots.figure; set the backend
            # with plasma_plots.set_backend()
            "density",
            "fields",
            "scalars",
            "overview",
        },
        "OutputPlots": {"equilibrium_3d", "domain_3d", "profile", "__call__"},
    }
    classes = [
        accessors.ArrayPlots,
        accessors.SliceView,
        accessors.DatasetPlots,
        output_accessors.OutputPlots,
    ]
    for cls in classes:
        for name, member in vars(cls).items():
            if (
                name.startswith("_")
                and name != "__call__"
                or not inspect.isfunction(member)
            ):
                continue
            has = "backend" in inspect.signature(member).parameters
            assert has != (name in without[cls.__name__]), f"{cls.__name__}.{name}"
            if has:
                assert hasattr(member, "__wrapped__"), (
                    f"{cls.__name__}.{name} needs @with_backend"
                )


def test_a_logical_slice_is_a_heatmap_of_exactly_the_selected_data_and_limits():
    phi = torus_field()
    result = phi.plasma.plot.slice(
        x="eta1", y="eta2", t=-1, eta3=0, symmetric=True, backend="plotly"
    )
    selected = phi.plasma.data.slice(x="eta1", y="eta2", t=-1, eta3=0)
    heatmap = result.fig.data[0]
    assert heatmap.type == "heatmap"
    np.testing.assert_allclose(np.asarray(heatmap.z), selected.values.T)  # rows along y
    centers = 0.5 * (np.asarray(heatmap.x)[1:] + np.asarray(heatmap.x)[:-1])
    np.testing.assert_allclose(centers, selected.eta1, atol=1e-12)
    bound = float(abs(selected).max())
    axis = result.fig.layout[heatmap.coloraxis]
    assert (axis.cmin, axis.cmax) == pytest.approx((-bound, bound))
    assert axis.colorbar.title.text == "φ [a.u.]"
    assert (
        result.fig.layout.title.text == "φ"
        and result.fig.layout.title.subtitle.text == "synthetic run"
    )


def test_a_physical_slice_is_an_image_under_the_values_at_the_cell_centers():
    phi = torus_field()
    result = phi.plasma.plot.slice(
        coords="physical", plane="RZ", t=-1, eta3=0, backend="plotly"
    )
    (image,) = result.fig.layout.images
    assert image.source.startswith("data:image/png;base64,") and image.xref == "x"
    hover = result.fig.data[0]
    selected = phi.plasma.data.slice(coords="physical", plane="RZ", t=-1, eta3=0)
    assert sorted(np.asarray(hover.marker.color)) == pytest.approx(
        sorted(selected.values.ravel())
    )
    assert hover.marker.opacity == 0
    assert result.fig.layout.yaxis.scaleanchor == "x"  # equal aspect, as in Matplotlib


def test_fits_and_their_data_are_kept():
    series = energy()
    mpl = series.plasma.plot.timeseries(fit=(2.0, 8.0))
    result = series.plasma.plot.timeseries(fit=(2.0, 8.0), backend="plotly")
    assert result.fit_results[0].rate == pytest.approx(mpl.fit_results[0].rate)
    line, fit = result.fig.data[:2]
    np.testing.assert_allclose(np.asarray(line.y), series.values)
    np.testing.assert_allclose(np.asarray(fit.y), mpl.fit_results[0].fitted)
    assert (
        fit.line.dash not in (None, "solid") and fit.line.color == line.line.color
    )  # Matplotlib's dashes, in px
    assert fit.name.startswith("fit: γ = ")
    assert result.fig.layout.yaxis.type == "log"
    (window,) = result.fig.layout.shapes  # the shaded fit window spans the axes' height
    assert (window.x0, window.x1, window.yref) == (2.0, 8.0, "y domain")


def test_animation_frames_are_the_sweep_with_labeled_slider():
    phi = torus_field()
    result = phi.plasma.plot.animation(
        x="eta1", y="eta2", eta3=0, step=2, backend="plotly"
    )
    frames = result.fig.frames
    assert len(frames) == 3  # t positions 0, 2, 4
    slider = result.fig.layout.sliders[0]
    assert slider.currentvalue.prefix == "t = "
    assert [step.label for step in slider.steps] == [
        f"{v:.4g}" for v in phi.t.values[::2]
    ]
    for frame, index in zip(frames, (0, 2, 4)):
        expected = phi.isel(t=index, eta3=0).transpose("eta1", "eta2").values.T
        np.testing.assert_allclose(  # rounded, see FRAME_PRECISION
            np.asarray(frame.data[0].z), expected, atol=1e-3 * np.ptp(phi.values)
        )
    assert result.fig.layout.updatemenus[0].buttons[0].method == "animate"


def test_the_viewer_slides_over_the_one_remaining_dimension():
    phi = torus_field()
    result = phi.plasma.plot.viewer(x="eta1", y="eta2", t=-1, backend="plotly")
    assert len(result.fig.frames) == phi.sizes["eta3"]
    assert result.fig.layout.sliders[0].currentvalue.prefix == "eta3 = "
    assert (
        not result.fig.layout.updatemenus
    )  # a viewer, not an animation: no Play button
    with pytest.raises(ValueError, match="one slider"):
        phi.plasma.plot.viewer(x="eta1", y="eta2", backend="plotly")


def test_an_axes_cannot_be_combined_with_plotly():
    _, ax = plt.subplots()
    with pytest.raises(TypeError, match="ax="):
        energy().plasma.plot.timeseries(ax=ax, backend="plotly")
    with pytest.raises(ValueError, match="unknown backend"):
        energy().plasma.plot.timeseries(backend="bokeh")


def test_the_default_backend_applies_to_every_plot_and_nested_calls_draw_once():
    previous = plasma_plots.set_backend("plotly")
    try:
        result = torus_field().plasma.plot.slice(
            x="eta1", y="eta2", t=-1, eta3=0
        )  # calls SliceView.slice
        assert isinstance(result.fig, go.Figure)
        mpl = torus_field().plasma.plot.slice(
            x="eta1", y="eta2", t=-1, eta3=0, backend="matplotlib"
        )
        assert isinstance(mpl.fig, matplotlib.figure.Figure)
    finally:
        assert plasma_plots.set_backend(previous) == "plotly"


def test_other_mpi_ranks_skip_the_conversion(monkeypatch):
    import sys

    monkeypatch.delitem(
        sys.modules, "mpi4py.MPI", raising=False
    )  # the rank from the launcher variable
    monkeypatch.delenv("STRUPHY_MPI", raising=False)
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "1")
    assert isinstance(energy().plasma.plot.timeseries(backend="plotly"), SkippedPlot)


def test_saving_writes_html_and_json(tmp_path):
    result = energy().plasma.plot.timeseries(backend="plotly")
    html = result.save(tmp_path / "energy.html")
    assert "plotly" in (tmp_path / "energy.html").read_text()[
        :5000
    ].lower() and html.endswith(".html")
    result.save(tmp_path / "energy.json")
    loaded = go.Figure(__import__("json").loads((tmp_path / "energy.json").read_text()))
    assert len(loaded.data) == len(result.fig.data)


def test_a_plotting_function_result_converts_with_to_plotly():
    phi = torus_field().isel(t=-1, eta3=0)
    result = plot_slice(phi)
    converted = result.to_plotly(close=True)
    assert isinstance(converted.fig, go.Figure) and converted.to_plotly() is converted
    assert isinstance(to_plotly(plot_slice(phi).fig), go.Figure)


@pytest.mark.parametrize(
    "text, expected",
    [
        (r"fit: $\gamma$ = 0.1", "fit: γ = 0.1"),
        ("$p_0$", "p<sub>0</sub>"),
        (r"$v_\parallel$", "v<sub>∥</sub>"),
        (r"$\Delta$ wave", "Δ wave"),
        (r"$E_{x}^{2}$", "E<sub>x</sub><sup>2</sup>"),
        ("a < b", "a &lt; b"),
        ("costs $5", "costs $5"),
        (None, ""),
    ],
)
def test_mathtext_becomes_plotly_text(text, expected):
    assert plotly_text(text) == expected


def test_frames_store_what_changes_and_the_figure_what_they_share():
    heatmaps = (
        torus_field()
        .plasma.plot.animation(x="eta1", y="eta2", eta3=0, backend="plotly")
        .fig
    )
    assert all(
        frame.data[0].x is None and frame.data[0].z is not None
        for frame in heatmaps.frames
    )
    assert heatmaps.data[0].x is not None  # the grid, once
    markers = (
        orbits()
        .plasma.plot.animation(x="eta1", y="eta2", step=10, backend="plotly")
        .fig
    )
    positions = [np.asarray(frame.data[0].x) for frame in markers.frames]
    assert len(positions) == 3 and not np.allclose(positions[0], positions[1])


def light_waves():
    """Broadband light waves, omega = |k|, in both directions along z."""
    rng = np.random.default_rng(0)
    t = np.arange(400) * 0.05
    z = np.linspace(0.0, 20.0, 128, endpoint=False)
    T, Z = np.meshgrid(t, z, indexing="ij")
    values = np.zeros_like(T)
    for n in range(1, 40):
        k = 2 * np.pi * n / 20
        for sign in (1, -1):
            values += rng.normal() * np.cos(
                k * Z + sign * k * T + rng.uniform(0, 2 * np.pi)
            )
    return xr.DataArray(values, dims=("t", "z"), coords={"t": t, "z": z}, name="E_x")


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_a_spectrum_plots_its_positive_quadrant_with_branches_and_fits(backend):
    spectrum = light_waves().plasma.analysis.dispersion(dim="z")
    fits = spectrum.plasma.analysis.fit_branches(n_branches=1)
    assert abs(fits[0].velocity - 1) < 0.02
    result = spectrum.plasma.plot.dispersion(
        kmin=0,
        branches={"light": lambda k: k},
        fits=fits,
        dynamic_range=12,
        backend=backend,
    )
    direct = light_waves().plasma.plot.dispersion(
        dim="z", kmin=0, dynamic_range=12, backend=backend
    )
    if backend == "matplotlib":
        mesh, light, fit = result.artists
        assert (
            np.min(mesh.get_coordinates()[..., 0]) >= -np.diff(spectrum.k.values)[0]
        )  # k >= 0 cells only
        np.testing.assert_allclose(
            mesh.get_array(), direct.artists[0].get_array()
        )  # a spectrum, or its field
        assert fit.get_label().startswith("fit, v = ") and fit.get_linestyle() == ":"
        return
    heatmap, light, fit = result.fig.data
    np.testing.assert_allclose(np.asarray(heatmap.z), np.asarray(direct.fig.data[0].z))
    centers = 0.5 * (np.asarray(heatmap.x)[1:] + np.asarray(heatmap.x)[:-1])
    assert (
        centers.min() >= 0
        and np.asarray(heatmap.y).min() >= -np.diff(spectrum.omega.values)[0]
    )
    axis = result.fig.layout[heatmap.coloraxis]
    assert axis.cmax - axis.cmin == pytest.approx(12)
    np.testing.assert_allclose(light.y, light.x)
    assert fit.name.startswith("fit, v = ")


def phase_space_f():
    t, eta1, v1 = (
        np.linspace(0.0, 2.0, 7),
        np.linspace(0.0, 1.0, 8),
        np.linspace(-3.0, 3.0, 6),
    )
    values = np.random.default_rng(1).random((t.size, eta1.size, v1.size))
    return xr.DataArray(
        values,
        dims=("t", "eta1", "v1"),
        coords={"t": t, "eta1": eta1, "v1": v1},
        name="f",
    )


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_slices_take_their_own_axis_and_colorbar_labels(backend):
    f = phase_space_f()
    result = f.mean("eta1").plasma.plot.slice(
        x="t",
        y="v1",
        vmin=0.0,
        xlabel="time [ms]",
        ylabel="v",
        colorbar_label="f(v, t)",
        backend=backend,
    )
    if backend == "matplotlib":
        ax = result.ax
        assert (ax.get_xlabel(), ax.get_ylabel()) == ("time [ms]", "v")
        assert result.fig.axes[-1].get_ylabel() == "f(v, t)"
        return
    layout = result.fig.layout
    assert (layout.xaxis.title.text, layout.yaxis.title.text) == ("time [ms]", "v")
    assert (
        layout.coloraxis.colorbar.title.text == "f(v, t)"
        and layout.coloraxis.cmin == 0.0
    )
    assert np.asarray(result.fig.data[0].z).shape == (
        f.sizes["v1"],
        f.sizes["t"],
    )  # x across, y up


def test_an_animation_keeps_at_most_max_frames_first_and_last_included():
    f = phase_space_f()
    result = f.plasma.plot.animation(
        x="eta1", y="v1", max_frames=3, xlabel="x", backend="plotly"
    )
    frames, steps = result.fig.frames, result.fig.layout.sliders[0].steps
    assert len(frames) == len(steps) == 3
    assert [step.label for step in steps] == [f"{v:.4g}" for v in f.t.values[[0, 3, 6]]]
    np.testing.assert_allclose(
        np.asarray(frames[-1].data[0].z),
        f.isel(t=-1).transpose("v1", "eta1").values,
        atol=1e-3 * np.ptp(f.values),  # rounded, see FRAME_PRECISION
    )
    assert result.fig.layout.xaxis.title.text == "x"
    with pytest.raises(ValueError, match="max_frames"):
        f.plasma.plot.animation(x="eta1", y="v1", max_frames=0, backend="plotly")


def test_the_image_of_an_animation_can_show_a_later_frame(tmp_path, monkeypatch):
    shown = []

    def write_image(self, path, **kwargs):  # kaleido needs a Chrome install
        shown.append(
            (np.asarray(self.data[0].z), self.layout.sliders[0].active, kwargs)
        )
        open(path, "wb").close()

    monkeypatch.setattr(go.Figure, "write_image", write_image)
    f = phase_space_f()
    movie = f.plasma.plot.animation(x="eta1", y="v1", max_frames=3, backend="plotly")
    first = np.asarray(movie.fig.data[0].z).copy()
    movie.save(tmp_path / "movie.png", frame=1, width=800, height=650, scale=2)
    z, active, kwargs = shown[-1]
    np.testing.assert_allclose(z, np.asarray(movie.fig.frames[1].data[0].z))
    assert active == 1 and kwargs == {"width": 800, "height": 650, "scale": 2}
    np.testing.assert_allclose(
        np.asarray(movie.fig.data[0].z), first
    )  # the animation itself is unchanged
    movie.save(tmp_path / "movie.png", frame=-1)
    assert shown[-1][1] == 2
    page = movie.save(tmp_path / "movie.html")
    text = (tmp_path / "movie.html").read_text()
    assert "cdn.plot.ly" in text and page.endswith("movie.html")
    with pytest.raises(ValueError, match="no frames"):
        energy().plasma.plot.timeseries(backend="plotly").save(
            tmp_path / "e.png", frame=0
        )


def test_the_image_of_a_frame_updates_the_traces_the_frame_names(tmp_path, monkeypatch):
    """Frames over a fixed background name the traces they change (go.Frame(traces=[...]))."""
    shown = []
    monkeypatch.setattr(
        go.Figure, "write_image", lambda self, path, **kw: shown.append(self)
    )
    background = go.Scatter(x=[0, 1], y=[0, 0], name="background")
    figure = go.Figure(
        data=[background, go.Scatter(x=[0], y=[0], name="marker")],
        frames=[
            go.Frame(data=[go.Scatter(x=[i], y=[i])], traces=[1], name=str(i))
            for i in range(3)
        ],
    )
    PlotResult(figure).save(tmp_path / "still.png", frame=2)
    still = shown[-1]
    assert (
        list(still.data[0].x) == [0, 1] and still.data[0].name == "background"
    )  # untouched
    assert (list(still.data[1].x), still.data[1].name) == ([2], "marker")


def test_a_figure_of_your_own_saves_with_the_same_defaults_on_rank_zero_only(
    tmp_path, monkeypatch
):
    import sys

    figure = go.Figure(go.Scatter(x=[0, 1], y=[1, 2]))
    PlotResult(figure).save(tmp_path / "own.html")
    assert "cdn.plot.ly" in (tmp_path / "own.html").read_text()
    monkeypatch.delitem(sys.modules, "mpi4py.MPI", raising=False)
    monkeypatch.delenv("STRUPHY_MPI", raising=False)
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "1")
    assert PlotResult(figure).save(tmp_path / "other.html").endswith("other.html")
    assert not (tmp_path / "other.html").exists()


def growing_blob(nt=5):
    t, x = np.linspace(0, 1, nt), np.linspace(0, 1, 20)
    E1, E2 = np.meshgrid(x, x, indexing="ij")
    values = np.stack(
        [(0.2 + ti) * np.exp(-((E1 - 0.5) ** 2 + (E2 - 0.5) ** 2) / 0.05) for ti in t]
    )
    return xr.DataArray(
        values,
        dims=("t", "eta1", "eta2"),
        coords={"t": t, "eta1": x, "eta2": x},
        name="n",
    )


@pytest.mark.parametrize("filled", [False, True])
def test_long_contour_lines_keep_their_shape_on_a_small_domain(filled):
    x, y = np.linspace(0, 1, 300), np.linspace(0, 1, 80)
    ripple = 0.03 * np.sin(2 * np.pi * x)
    fig, ax = plt.subplots()
    draw = ax.contourf if filled else ax.contour
    draw(x, y, y[:, None] - ripple, levels=[0.5, 0.8])
    trace = to_plotly(fig).data[0]
    line_x, line_y = np.asarray(trace.x, float), np.asarray(trace.y, float)
    lower = (np.abs(line_y - 0.5) < 0.1) & (line_x > 0) & (line_x < 1)
    assert lower.sum() > 200
    np.testing.assert_allclose(
        line_y[lower], 0.5 + 0.03 * np.sin(2 * np.pi * line_x[lower]), atol=1e-3
    )


def test_a_contour_level_the_field_reaches_only_later_is_hidden_until_then():
    blob = growing_blob()
    result = blob.plasma.plot.animation(
        x="eta1", y="eta2", levels=[0.9], shared_clim=False, backend="plotly"
    )
    level = next(
        j for j, trace in enumerate(result.fig.data) if trace.name == "level 0.9"
    )
    shown = []
    for frame in result.fig.frames:
        trace = frame.data[list(frame.traces).index(level)]
        shown.append(trace.visible)
    assert (
        shown[0] is False and shown[-1] is True
    )  # the peak reaches 0.9 only after t = 0.7
    assert (
        result.fig.data[level].visible is False
    )  # the figure starts at the first frame


def test_traces_that_never_change_are_stored_once_in_the_figure():
    blob = growing_blob()
    result = blob.plasma.plot.animation(
        x="eta1",
        y="eta2",
        overlays={"boundary": True, "points": {"c": (0.5, 0.5)}},
        backend="plotly",
    )
    figure = result.fig
    heatmap = next(j for j, trace in enumerate(figure.data) if trace.type == "heatmap")
    static = [
        j for j, trace in enumerate(figure.data) if trace.type == "scatter"
    ]  # boundary edges and the point
    assert static and all(set(frame.traces) == {heatmap} for frame in figure.frames)
    # the image of a later frame still shows the static traces with the changed heatmap
    still = result._still(-1)
    assert len(still.data) == len(figure.data)
    np.testing.assert_allclose(
        np.asarray(still.data[heatmap].z), np.asarray(figure.frames[-1].data[0].z)
    )


def travelling_profile():
    t, x = np.linspace(0, 10, 51), np.linspace(0, 1, 32)
    u = xr.DataArray(
        np.exp(-0.1 * t)[:, None] * np.sin(2 * np.pi * (x[None] - 0.1 * t[:, None])),
        dims=("t", "x"),
        coords={"t": t, "x": x},
        name="u",
    )
    tt = np.linspace(0, 10, 201)
    energy = xr.DataArray(
        np.exp(-0.2 * tt),
        dims="t",
        coords={"t": tt},
        name="en_U",
        attrs={"label": "kinetic"},
    )
    return u, energy


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_a_line_animation_runs_companion_panels_in_sync(backend):
    u, energy = travelling_profile()
    n = (1 + u).rename("n")
    result = u.plasma.plot.line_animation(
        x="x",
        alongside=[n, [energy, 0.5 * energy]],
        alongside_logy=True,
        max_frames=6,
        backend=backend,
    )
    if backend == "matplotlib":
        fig = result._fig
        assert len(fig.axes) == 3 and fig.axes[2].get_yscale() == "log"
        frames = list(result.new_frame_seq())
        assert len(frames) == 6 and frames[0] == 0 and frames[-1] == 50
        result._func(frames[-1])
        marker = fig.axes[2].lines[1]  # the whole series, then its marker
        assert marker.get_xdata()[0] == pytest.approx(10.0)
        np.testing.assert_allclose(
            fig.axes[1].lines[0].get_ydata(), n.isel(t=-1).values
        )
        return
    figure = result.fig
    assert len(figure.frames) == 6 and figure.layout.yaxis3.type == "log"
    wholes = [
        j
        for j, trace in enumerate(figure.data)
        if trace.yaxis == "y3" and trace.mode == "lines"
    ]
    assert len(wholes) == 2 and not set(wholes) & set(
        figure.frames[1].traces
    )  # the whole series: stored once
    last = figure.frames[-1]
    moved = [
        trace
        for j, trace in zip(last.traces, last.data)
        if figure.data[j].yaxis == "y3"
    ]
    assert [list(trace.x) for trace in moved] == [[10.0], [10.0]]
    assert list(moved[0].y) == pytest.approx([energy.values[-1]])


def test_a_companion_must_be_a_profile_or_time_series():
    u, energy = travelling_profile()
    with pytest.raises(ValueError, match="alongside panel"):
        u.plasma.plot.line_animation(x="x", alongside=[u.expand_dims(y=[0.0, 1.0])])
    with pytest.raises(ValueError, match="alongside panel"):
        u.plasma.plot.line_animation(x="x", alongside=[[u, energy]])


def banana_orbits(nt=60, nm=4):
    t = np.linspace(0, 10, nt)
    phase = t[:, None] * np.linspace(0.6, 1.4, nm)[None]
    passing = np.arange(nm)[None] % 2 == 0
    angle = np.where(passing, phase, 0.9 * np.sin(phase))
    R, z = 3 + 0.4 * np.cos(angle), 0.4 * np.sin(angle)
    return xr.Dataset(
        {
            "x": (("t", "marker"), R + 0 * t[:, None]),
            "y": (("t", "marker"), 0 * R),
            "z": (("t", "marker"), z),
            "v_par": (("t", "marker"), np.where(passing, 1.0, np.cos(phase))),
        },
        coords={"t": t, "marker": np.arange(nm)},
    )


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_marker_animations_color_categories_and_take_labels_from_attributes(backend):
    rng = np.random.default_rng(0)
    markers = xr.Dataset(
        {
            "vx": (("t", "marker"), rng.normal(size=(4, 6)), {"long_name": "v_x"}),
            "vy": (("t", "marker"), rng.normal(size=(4, 6)), {"long_name": "v_y"}),
            "species": ("marker", ["beam"] * 2 + ["background"] * 4),
        },
        coords={"t": ("t", np.arange(4.0), {"long_name": "time"})},
    )
    result = markers.plasma.plot.animation(
        x="vx", y="vy", color="species", backend=backend
    )
    if backend == "matplotlib":
        ax = result._fig.axes[0]
        assert (ax.get_xlabel(), ax.get_ylabel()) == ("v_x", "v_y")
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            "beam (2)",
            "background (4)",
        ]
        assert ax.get_title().startswith("Markers at time = ")
        return
    figure = result.fig
    assert [t.name for t in figure.data if t.showlegend] == [
        "beam (2)",
        "background (4)",
    ]


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_marker_animations_take_classes_trails_paths_and_major_radius(backend):
    orbits = banana_orbits()
    result = orbits.plasma.plot.animation(
        x="R",
        y="z",
        color="classification",
        trail=10,
        paths=True,
        max_frames=5,
        backend=backend,
    )
    if backend == "matplotlib":
        ax = result._fig.axes[0]
        frames = list(result.new_frame_seq())
        assert len(frames) == 5 and ax.get_xlabel() == "R"
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            "passing (2)",
            "trapped (2)",
        ]
        result._func(frames[-1])
        trails = [line for line in ax.lines if line.get_alpha() == 0.7]
        assert len(trails) == 3  # one per class
        xs = trails[
            0
        ].get_xdata()  # the passing markers' last 10 samples, NaN between markers
        assert np.isfinite(xs).sum() == 2 * 10
        return
    figure = result.fig
    assert len(figure.frames) == 5
    assert [t.name for t in figure.data if t.showlegend] == [
        "passing (2)",
        "trapped (2)",
    ]
    faint = [
        j
        for j, t in enumerate(figure.data)
        if t.type == "scatter"
        and t.mode == "lines"
        and t.opacity is None
        and t.line.color
        and t.line.color.endswith("0.5)")
    ]
    assert faint and not set(faint) & set(
        figure.frames[1].traces
    )  # the whole paths: stored once


def test_a_background_without_time_is_drawn_once():
    orbits = banana_orbits()
    e1, e2 = np.linspace(0.05, 0.9, 8), np.linspace(0, 1, 24)
    E1, E2 = np.meshgrid(e1, e2, indexing="ij")
    psi = xr.DataArray(
        E1**2,
        dims=("eta1", "eta2"),
        coords={
            "eta1": e1,
            "eta2": e2,
            "X": (("eta1", "eta2"), 3 + E1 * np.cos(2 * np.pi * E2)),
            "Y": (("eta1", "eta2"), 0 * E1),
            "Z": (("eta1", "eta2"), E1 * np.sin(2 * np.pi * E2)),
        },
        name="psi",
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "The input coordinates to pcolormesh")
        animation = orbits.plasma.plot.animation(
            x="R", y="z", background=psi, max_frames=4
        )
        mesh = next(
            c
            for c in animation._fig.axes[0].collections
            if type(c).__name__ == "QuadMesh"
        )
        animation._func(list(animation.new_frame_seq())[-1])
    assert mesh in animation._fig.axes[0].collections  # not redrawn


def test_trail_must_be_a_positive_integer():
    with pytest.raises(ValueError, match="trail"):
        banana_orbits().plasma.plot.animation(x="R", y="z", trail=0)


@pytest.mark.parametrize("backend", ["matplotlib", "plotly"])
def test_a_slice_of_contour_lines_only_has_a_colorbar_of_its_colormap(backend):
    result = growing_blob().plasma.plot.slice(
        x="eta1", y="eta2", t=-1, levels=5, fill=False, cmap="magma", backend=backend
    )
    if backend == "matplotlib":
        colorbar = result.fig.axes[-1]._colorbar
        assert colorbar.mappable is not result.artists[0]  # not the transparent mesh
        assert (
            colorbar.mappable.get_cmap().name == "magma"
            and colorbar.mappable.norm.vmax > 0
        )
        return
    axis = result.fig.layout.coloraxis
    assert axis.showscale and axis.cmax > 0
    assert any(
        trace.marker.coloraxis == "coloraxis"
        for trace in result.fig.data
        if trace.type == "scatter"
    )


def test_bars_become_bar_traces():
    """ax.bar and ax.barh become bar traces (not rectangle shapes), histograms too."""
    fig, (left, right) = plt.subplots(1, 2)
    rho = np.array([0.25, 0.5, 0.75])
    left.bar(rho, [1.0, 2.0, 3.0], width=0.25, edgecolor="k", label="volume")
    left.legend()
    right.barh([0, 1], [2.0, 4.0], left=[1.0, 1.0], color="C1")
    right.hist([0.1, 0.2, 0.2, 0.7], bins=[0.0, 0.5, 1.0])
    figure = to_plotly(fig)
    bars = [trace for trace in figure.data if trace.type == "bar"]
    assert len(bars) == 3 and not figure.layout.shapes
    vertical, horizontal, histogram = bars
    assert vertical.orientation == "v"
    assert np.allclose(vertical.x, rho) and np.allclose(vertical.y, [1.0, 2.0, 3.0])
    assert np.allclose(vertical.width, 0.25) and vertical.marker.line.width > 0
    assert vertical.name == "volume" and vertical.showlegend
    assert horizontal.orientation == "h"
    assert np.allclose(horizontal.x, [2.0, 4.0]) and np.allclose(horizontal.y, [0, 1])
    assert np.allclose(horizontal.base, [1.0, 1.0])
    assert np.allclose(histogram.y, [3, 1]) and np.allclose(histogram.x, [0.25, 0.75])
    assert figure.layout.bargap == 0 and figure.layout.barmode == "overlay"


@pytest.mark.parametrize("which", ["x", "y"])
def test_tick_labels_are_kept(which):
    """set_xticks and set_yticks with labels name the ticks, formulas and markup included."""
    fig, ax = plt.subplots()
    ax.plot([0, 2], [0, 2])
    getattr(ax, f"set_{which}ticks")(range(3), ["a", r"$\omega_0$", "b<c"])
    layout = to_plotly(fig).layout
    named, plain = layout.xaxis, layout.yaxis
    if which == "y":
        named, plain = plain, named
    assert named.tickvals == (0, 1, 2)
    assert named.ticktext == ("a", "ω<sub>0</sub>", "b&lt;c")
    assert plain.tickvals is None and plain.ticktext is None


@pytest.mark.parametrize("which", ["x", "y"])
def test_categorical_bars_keep_their_names(which):
    fig, ax = plt.subplots()
    (ax.bar if which == "x" else ax.barh)(["a", "b"], [1, 2])
    layout = to_plotly(fig).layout
    named, plain = layout.xaxis, layout.yaxis
    if which == "y":
        named, plain = plain, named
    assert named.tickvals == (0, 1) and named.ticktext == ("a", "b")
    assert plain.tickvals is None and plain.ticktext is None


def test_labels_of_a_fixed_formatter_follow_the_tick_positions():
    from matplotlib.ticker import FixedFormatter, FixedLocator

    fig, ax = plt.subplots()
    ax.plot([0, 2], [0, 2])
    ax.xaxis.set_major_locator(FixedLocator([0.5, 1.5]))
    ax.xaxis.set_major_formatter(FixedFormatter(["low", "high"]))
    axis = to_plotly(fig).layout.xaxis
    assert axis.tickvals == (0.5, 1.5) and axis.ticktext == ("low", "high")


def test_a_twin_axis_keeps_its_tick_labels():
    """A twin has its own ticks: automatic ones, unless they are named."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    twin = ax.twinx()
    twin.plot([0, 1], [0, 2])
    assert to_plotly(fig).layout.yaxis2.tickmode == "auto"
    twin.set_yticks([0, 2], ["off", "on"])
    axis = to_plotly(fig).layout.yaxis2
    assert axis.tickmode == "array"
    assert axis.tickvals == (0, 2) and axis.ticktext == ("off", "on")


def test_numeric_and_log_ticks_have_no_tick_text():
    from matplotlib.ticker import FuncFormatter

    fig, (left, right) = plt.subplots(1, 2)
    left.plot([0, 2], [0, 2])
    left.set_xticks([0, 1, 2])
    left.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    right.loglog([1, 1000], [1, 1000])
    layout = to_plotly(fig).layout
    assert layout.xaxis.tickvals == (0, 1, 2)
    for axis in (layout.yaxis, layout.xaxis2, layout.yaxis2):
        assert axis.tickvals is None
    assert layout.xaxis2.type == "log" and layout.xaxis2.dtick == 1
    for axis in (layout.xaxis, layout.yaxis, layout.xaxis2, layout.yaxis2):
        assert axis.ticktext is None and axis.tickmode is None


def test_an_unfilled_polygon_keeps_its_outline():
    """A step histogram is an unfilled polygon: its outline is the line, not a transparent fill."""
    fig, ax = plt.subplots()
    ax.hist([0.1, 0.2, 0.7, 0.8, 0.9], bins=[0.0, 0.5, 1.0], histtype="step", label="h")
    ax.fill([0, 1, 1], [0, 0, 1], color="C1", alpha=0.25, label="area")
    ax.legend()
    figure = to_plotly(fig)
    area, outline = sorted(figure.data, key=lambda trace: trace.name)
    assert outline.fill == "none" and outline.line.width > 0
    assert outline.line.color == "rgba(31, 119, 180, 1)" and outline.name == "h"
    assert area.fill == "toself" and area.line.width == 0


def test_panels_with_titles_get_a_top_margin():
    """The titles of the top row of panels need room in pixels, whatever the figure's height."""
    fig, axes = plt.subplots(1, 2)
    for ax in axes:
        ax.plot([0, 1], [0, 1])
    assert to_plotly(fig).layout.margin.t == 8
    axes[0].set_title("left panel")
    assert to_plotly(fig).layout.margin.t == 30


@pytest.mark.parametrize(
    "text, expected",
    [
        (r"$\sigma_s$ [m$^2$]", r"$\sigma_s\text{ [m}^2\text{]}$"),
        (r"fit: $\gamma$ = 0.1", r"$\text{fit: }\gamma\text{ = 0.1}$"),
        (r"$\rho = \sqrt{\psi_n}$", r"$\rho = \sqrt{\psi_n}$"),
        (r"$\mathdefault{10^{2}}$", r"${10^{2}}$"),
        (r"a {b} & 5% <c>", "a {b} &amp; 5% &lt;c&gt;"),  # no formula: as before
        (
            r"50% of $x$ & {y}",
            r"$\text{50}\%\text{ of }x\text{ }\&\text{ }\{\text{y}\}$",
        ),
        ("two\nlines $x$", "two<br>lines x"),  # a formula is one line
    ],
)
def test_latex_labels_are_one_formula(text, expected):
    assert plotly_text(text, math="latex") == expected


def test_set_math_writes_the_labels_as_latex():
    previous = plasma_plots.set_math("latex")
    try:
        assert previous == "unicode" and plasma_plots.get_math() == "latex"
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1], label=r"$n_e$ profile")
        ax.plot([0, 1], [1, 0], label="plain")
        ax.set_xlabel(r"$\rho$")
        ax.set_title(r"$\sigma_s$ [m$^2$]")
        ax.legend()
        figure = to_plotly(fig)
    finally:
        plasma_plots.set_math(previous)
    latex, plain = figure.data
    assert figure.layout.xaxis.title.text == r"$\rho$"
    assert figure.layout.title.text == r"$\sigma_s\text{ [m}^2\text{]}$"
    assert latex.name == r"$n_e\text{ profile}$"
    # plotly.js does not typeset hover labels: the Unicode form there
    assert latex.hovertemplate == "(%{x}, %{y})<extra>n<sub>e</sub> profile</extra>"
    assert plain.name == "plain" and plain.hovertemplate is None
    with pytest.raises(ValueError, match="unknown math mode"):
        plasma_plots.set_math("mathml")


def test_html_of_a_latex_figure_loads_mathjax(tmp_path):
    from plasma_plots.plotly_backend import mathjax_source

    latex = go.Figure(go.Scatter(x=[0, 1], y=[0, 1]), layout={"title": {"text": "$x$"}})
    plain = go.Figure(go.Scatter(x=[0, 1], y=[0, 1]), layout={"title": {"text": "x"}})
    assert mathjax_source(latex) == "cdn" and mathjax_source(plain) is False
    PlotResult(latex).save(tmp_path / "latex.html")
    PlotResult(plain).save(tmp_path / "plain.html")
    # a script that loads MathJax: the version plotly.py pairs with its plotly.js (3.2.2 for
    # plotly.js 4, 2.7.5 for older ones)
    loads_mathjax = re.compile(r"<script[^>]*src=\"[^\"]*mathjax", re.IGNORECASE)
    assert loads_mathjax.search((tmp_path / "latex.html").read_text())
    assert not loads_mathjax.search((tmp_path / "plain.html").read_text())


@pytest.mark.parametrize("origin", ["upper", "lower"])
def test_an_image_is_a_heatmap_over_its_extent(origin):
    values = np.arange(12.0).reshape(3, 4)
    fig, ax = plt.subplots()
    image = ax.imshow(
        values, origin=origin, extent=(0, 4, 0, 3), cmap="magma", alpha=0.5
    )
    fig.colorbar(image, label="value")
    converted = to_plotly(fig, strict=True)
    trace = converted.data[0]
    assert trace.type == "heatmap"
    np.testing.assert_allclose(trace.x, [0, 1, 2, 3, 4])
    np.testing.assert_allclose(trace.y, [0, 1, 2, 3])
    # the bottom row of the heatmap is the row drawn at the bottom of the extent
    bottom = values[-1] if origin == "upper" else values[0]
    np.testing.assert_allclose(np.asarray(trace.z)[0], bottom)
    assert trace.opacity == 0.5
    assert converted.layout.coloraxis.colorbar.title.text == "value"


def test_an_image_on_an_inverted_axis_and_a_log_scale():
    from matplotlib.colors import LogNorm

    values = np.array([[1.0, 10.0], [100.0, 1000.0]])
    fig, ax = plt.subplots()
    ax.imshow(values, norm=LogNorm())  # the default extent: y points down
    trace = to_plotly(fig, strict=True).data[0]
    np.testing.assert_allclose(trace.y, [-0.5, 0.5, 1.5])
    np.testing.assert_allclose(np.asarray(trace.z), np.log10(values))
    np.testing.assert_allclose(np.asarray(trace.customdata), values)


def test_an_rgb_image_is_reported():
    fig, ax = plt.subplots()
    ax.imshow(np.zeros((2, 2, 3)))
    with pytest.warns(ConversionWarning, match="RGB"):
        to_plotly(fig)


def test_a_layer_is_a_second_field_in_its_own_colors_over_every_frame():
    blob = growing_blob()
    hot = blob.where(blob > 0.3).rename("hot")
    result = blob.plasma.plot.animation(
        x="eta1",
        y="eta2",
        overlays={"layers": [{"data": hot, "cmap": "inferno", "colorbar": True}]},
        backend="plotly",
    )
    ground, layer = result.fig.data[:2]
    assert (ground.type, layer.type) == ("heatmap", "heatmap")
    assert ground.coloraxis != layer.coloraxis
    assert result.fig.layout[layer.coloraxis].showscale
    assert "hot" in layer.hovertemplate
    last = np.asarray(result.fig.frames[-1].data[1].z)
    expected = hot.isel(t=-1).transpose("eta2", "eta1").values
    np.testing.assert_allclose(last, expected, atol=2e-3)
    assert np.isnan(last).any()  # the ground shows there


def test_a_layer_keeps_its_own_grid_and_the_axes():
    blob = growing_blob().isel(t=-1)
    fine = blob.interp(eta1=np.linspace(0.4, 0.6, 50), eta2=np.linspace(0.4, 0.6, 50))
    figure = blob.plasma.plot.slice(
        x="eta1", y="eta2", overlays={"layers": fine}, backend="plotly"
    ).fig
    plain = blob.plasma.plot.slice(x="eta1", y="eta2", backend="plotly").fig
    assert np.asarray(figure.data[1].z).shape == (50, 50)
    assert figure.layout.xaxis.range == plain.layout.xaxis.range
    with pytest.raises(ValueError, match="colour"):
        blob.plasma.plot.slice(
            x="eta1", y="eta2", overlays={"layers": {"data": fine, "colour": "r"}}
        )


def test_a_zoom_stores_the_field_once_and_moves_only_the_axes():
    blob = growing_blob().isel(t=-1)
    figure = blob.plasma.plot.zoom(
        (0.25, 0.5), 100, frames=5, x="eta1", y="eta2", backend="plotly"
    ).fig
    assert len(figure.frames) == 5
    assert all(trace.z is None for frame in figure.frames for trace in frame.data)
    first, last = (figure.frames[i].layout.xaxis.range for i in (0, -1))
    assert (last[1] - last[0]) * 100 == pytest.approx(first[1] - first[0])
    place = [(0.25 - low) / (high - low) for low, high in (first, last)]
    assert place[0] == pytest.approx(place[1])  # the point stays where it is
    assert figure.layout.sliders[0].steps[-1].label == "100"
    for point, factor in (((2.0, 0.5), 10), ((0.5, 0.5), 1)):
        with pytest.raises(ValueError):
            blob.plasma.plot.zoom(point, factor, x="eta1", y="eta2")


def test_a_zoom_converts_its_fields_only_once(monkeypatch):
    converted = []
    artists = plasma_plots.plotly_backend._FigureConverter._artists
    monkeypatch.setattr(
        plasma_plots.plotly_backend._FigureConverter,
        "_artists",
        lambda self, axes: converted.append(1) or artists(self, axes),
    )
    blob = growing_blob().isel(t=-1)
    blob.plasma.plot.slice(x="eta1", y="eta2", backend="plotly")
    once = len(converted)
    blob.plasma.plot.zoom(
        (0.25, 0.5), 10, frames=6, x="eta1", y="eta2", backend="plotly"
    )
    assert len(converted) == 2 * once


def test_a_zoom_hides_the_layers_a_frame_does_not_show():
    def square(half, gap=False):
        x = 0.5 + half * np.linspace(-1, 1, 20)
        z = np.ones((20, 20))
        if gap:
            z[0, 0] = np.nan
        return xr.DataArray(z, coords={"x": x, "y": x}, dims=("x", "y"), name="f")

    layers = [square(0.05), square(0.005, gap=True), square(5e-4)]
    figure = (
        square(0.5)
        .plasma.plot.zoom(
            (0.5, 0.5),
            1000,
            frames=4,  # zooms of 1, 10, 100 and 1000
            x="x",
            y="y",
            overlays={"layers": [{"data": data} for data in layers]},
            backend="plotly",
        )
        .fig
    )
    # a layer from a pixel on, until one without gaps fills the axes; the first field always
    shown = [
        {j for j, trace in zip(frame.traces, frame.data) if trace.visible}
        for frame in figure.frames
    ]
    assert shown == [{1, 2}, {1, 2, 3}, {1, 2, 3}, {3}]
    assert figure.data[0].visible is not False
    assert all(trace.z is None for frame in figure.frames for trace in frame.data)


def test_the_frames_are_rounded_to_a_thousandth_in_single_precision(monkeypatch):
    blob = growing_blob()
    draw = functools.partial(
        blob.plasma.plot.animation, x="eta1", y="eta2", backend="plotly"
    )
    exact = blob.isel(t=-1).transpose("eta2", "eta1").values
    z = np.asarray(draw().fig.frames[-1].data[0].z)
    assert z.dtype == np.float32
    assert 0 < np.abs(z - exact).max() <= 0.5e-3 * float(blob.max() - blob.min())
    monkeypatch.setattr(plasma_plots.plotly_backend, "FRAME_PRECISION", 0)
    np.testing.assert_array_equal(np.asarray(draw().fig.frames[-1].data[0].z), exact)


def test_small_changes_on_a_large_mean_are_not_rounded_away():
    blob = 1e6 + 1e-3 * growing_blob()
    figure = blob.plasma.plot.animation(x="eta1", y="eta2", backend="plotly").fig
    exact = blob.isel(t=-1).transpose("eta2", "eta1").values
    np.testing.assert_array_equal(np.asarray(figure.frames[-1].data[0].z), exact)


def test_named_cells_are_in_the_legend_and_leave_the_cursor_to_the_field():
    blob = growing_blob()
    boxes = [np.array([[0, 0, 0.5, 0.5], [0.5, 0, 1, 0.5 + 0.1 * i]]) for i in range(5)]
    figure = blob.plasma.plot.animation(
        x="eta1",
        y="eta2",
        overlays={"cells": boxes, "cell_label": "patches"},
        backend="plotly",
    ).fig
    cells = next(trace for trace in figure.data if trace.name == "patches")
    assert cells.showlegend and cells.hoverinfo == "skip"
    legend = figure.layout.legend  # above the field
    assert (legend.y, legend.yanchor) == (1, "bottom")
    # the color scale of all frames is in the figure only
    assert all(frame.layout.coloraxis.cmin is None for frame in figure.frames)


def test_meshes_at_the_same_place_are_all_drawn():
    """plotly.js draws only one of several images with the same place and size."""
    r, t = np.meshgrid(np.linspace(1, 2, 5), np.linspace(0, 6, 9), indexing="ij")
    x, y = r * np.cos(t), r * np.sin(t)
    values = np.arange(32.0).reshape(4, 8)
    fig, ax = plt.subplots()
    ax.pcolormesh(x, y, np.ma.masked_less(values, 16))
    ax.pcolormesh(x, y, values)
    ax.pcolormesh(x, y, values + 1)
    ax.pcolormesh(x + 100, y, np.full((4, 8), np.nan))
    ax.set_xlim(3, -3)
    images = to_plotly(fig).layout.images
    places = {(i.x, i.y, i.sizex, i.sizey) for i in images}
    assert len(places) == len(images) == 4
    np.testing.assert_allclose(images[2].sizex, images[1].sizex, rtol=1e-5)
    assert images[1].x == pytest.approx(x.min())
    plt.close(fig)
