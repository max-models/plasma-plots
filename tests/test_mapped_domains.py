"""Mapped domains and refined meshes, drawn from stand-ins for patchwork's maps and meshes."""

import matplotlib
import numpy as np
import pytest
import xarray as xr

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from plasma_plots import mapped_domains  # noqa: E402
from plasma_plots.geometry import show  # noqa: E402
from plasma_plots.mapped_domains import plot_mapped_domain  # noqa: E402

TURN = 2.0 * np.pi


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


class Ring:
    """An annulus of the radii 1 and 2, or with ``inner=0`` a disc with a polar axis."""

    ndim = 2

    def __init__(self, inner=1.0, kinks=((), ())):
        self.bounds = ((inner, 2.0), (0.0, TURN))
        self.kinks = kinks

    def physical(self, logical):
        r, t = logical
        return r * np.cos(t), r * np.sin(t)


class Torus:
    ndim = 3
    bounds = ((0.0, 1.0), (0.0, TURN), (0.0, TURN))

    def physical(self, logical):
        r, t, z = logical
        big = 3.0 + r * np.cos(t)
        return big * np.cos(z), -big * np.sin(z), r * np.sin(t)


class Box:
    """The unit cube, bent by nothing."""

    ndim = 3
    bounds = ()

    def physical(self, logical):
        return logical


def dataset(mesh, level, box, fields=()):
    names = ("xi", "eta", "zeta")[: len(box)]
    bounds = mesh.mapping.bounds or ((0.0, 1.0),) * len(box)
    nodes = [
        lo + (hi - lo) * np.arange(a, b + 1) / (n * 2**level)
        for (lo, hi), n, (a, b) in zip(bounds, mesh.shape, box)
    ]
    dims = [f"{n}_node" for n in names]
    points = mesh.mapping.physical(tuple(np.meshgrid(*nodes, indexing="ij")))
    coords = {d: (d, n) for d, n in zip(dims, nodes)}
    for x, values in zip("xyz", points):
        coords[f"{x}_node"] = (dims, values, {"units": "m"})
    x = points[0]
    middle = 0.5 * (x[1:] + x[:-1])
    data = {
        "phi": (dims, x, {"units": "V", "long_name": "Potential"}),
        "flux": ([names[0], *dims[1:]], middle),
        "e": ([*dims, "component"], np.stack([x, 2 * x], axis=-1)),
        "odd": (["other"], np.zeros(3)),
    }
    return xr.Dataset({f: data[f] for f in fields}, coords, {"level": level})


class Mesh:
    """The patches of a refined mesh: ``(level, ((lo, hi), ...))`` in cells of the level."""

    def __init__(self, mapping, shape, patches, root=True):
        self.mapping, self.shape, self.patches, self.root = (
            mapping,
            shape,
            patches,
            root,
        )
        self.asked = []

    def to_xarray(self, *, patch, fields, root):
        self.asked.append((patch, tuple(fields), root))
        return dataset(self, *patch, fields) if self.root else None


def refined_ring(**options):
    return Mesh(
        Ring(), (4, 16), [(0, ((0, 4), (0, 16))), (1, ((2, 6), (0, 8)))], **options
    )


def refined_torus():
    return Mesh(
        Torus(),
        (4, 8, 8),
        [(0, ((0, 4), (0, 8), (0, 8))), (1, ((0, 4), (0, 16), (0, 16)))],
    )


def lines_of(ax, color):
    """The segments of the line collections of one color."""
    wanted = matplotlib.colors.to_rgba(color)
    return [
        s
        for c in ax.collections
        if isinstance(c, LineCollection) and tuple(c.get_colors()[0]) == wanted
        for s in c.get_segments()
    ]


def meshes(result):
    return [t for t in result.fig.data if t.type == "mesh3d"]


def surface(result):
    """The area of all triangles of a 3-D figure."""
    area = 0.0
    for m in meshes(result):
        p = np.stack([m.x, m.y, m.z], axis=1).astype(float)
        a, b, c = p[m.i], p[m.j], p[m.k]
        area += 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    return area


# --- 2-D --------------------------------------------------------------------------------------


def test_the_boundary_of_a_ring_has_no_seam():
    ax = plot_mapped_domain(Ring()).ax
    outline = lines_of(ax, "black")
    radii = [np.hypot(*piece.T) for piece in outline]
    assert sorted(round(float(r.mean()), 9) for r in radii) == [1.0, 2.0]
    assert all(np.ptp(r) < 1e-12 for r in radii)  # nothing along the seam
    assert all(np.allclose(p[0], p[-1]) for p in outline)
    assert ax.get_aspect() == 1.0


def test_a_disc_has_no_line_at_its_polar_axis():
    outline = lines_of(plot_mapped_domain(Ring(inner=0.0)).ax, "black")
    assert len(outline) == 1
    np.testing.assert_allclose(np.hypot(*outline[0].T), 2.0)


def test_a_kink_is_a_grid_line():
    block = mapped_domains._map_block(Ring(kinks=((1.234,), ())), None)
    on_lines = block.nodes[0][block.lines[0]]
    assert 1.234 in on_lines
    assert len(on_lines) == 16 + 2
    assert len(mapped_domains._map_block(Ring(), (3, 5)).lines[1]) == 6


def test_coarse_cells_below_a_finer_patch_are_left_out():
    result = show(refined_ring())
    coarse, fine = (c for c in result.ax.collections if hasattr(c, "get_coordinates"))
    hidden = np.ma.getmaskarray(coarse.get_array()).reshape(4, 16)
    expected = np.zeros((4, 16), bool)
    expected[1:3, :4] = True
    np.testing.assert_array_equal(hidden, expected)
    assert not np.ma.getmaskarray(fine.get_array()).any()
    texts = [t.get_text() for t in result.ax.get_legend().get_texts()]
    assert texts == ["level 0", "level 1"]
    assert result.ax.get_xlabel() == "x [m]"
    # the patch touches the seam, not the walls: they are whole circles still
    radii = [np.hypot(*p.T).mean() for p in lines_of(result.ax, "black")]
    np.testing.assert_allclose(sorted(radii), [1.0, 2.0])


@pytest.mark.parametrize(
    "field, component, factor", [("phi", None, 1), ("flux", None, 1), ("e", 1, 2)]
)
def test_a_field_is_its_mean_over_each_cell(field, component, factor):
    mesh = refined_ring()
    result = plot_mapped_domain(mesh, field, component=component)
    x = dataset(mesh, *mesh.patches[1])["x_node"].values
    expected = factor * 0.25 * (x[1:, 1:] + x[1:, :-1] + x[:-1, 1:] + x[:-1, :-1])
    fine = [c for c in result.ax.collections if hasattr(c, "get_coordinates")][1]
    np.testing.assert_allclose(np.ravel(fine.get_array()), expected.ravel())
    assert mesh.asked == [(patch, (field,), 0) for patch in mesh.patches]
    if field == "phi":
        assert result.fig.axes[1].get_ylabel() == "Potential [V]"


def test_a_cut_and_fewer_lines_in_2d():
    result = plot_mapped_domain(refined_ring(), cut={"eta": (0.0, 0.5 * np.pi)})
    fine = [c for c in result.ax.collections if hasattr(c, "get_coordinates")][1]
    assert np.ma.getmaskarray(fine.get_array()).sum() == 4 * 8
    # two straight sides now
    assert len(lines_of(result.ax, "black")) == 4
    many = plot_mapped_domain(refined_ring()).ax.collections[1]
    few = plot_mapped_domain(refined_ring(), grid=4).ax.collections[1]
    assert len(few.get_segments()) < len(many.get_segments())
    none = plot_mapped_domain(refined_ring(), grid=False).ax
    assert not lines_of(none, "C0")


def test_a_straight_and_an_rz_mesh():
    x, y = np.linspace(0, 1, 4), np.linspace(0, 2, 5)
    values = (("r", "z"), np.arange(12.0).reshape(3, 4))
    ds = xr.Dataset({"n": values}, {"r_node": x, "z_node": y})
    result = plot_mapped_domain([ds], "n", clim=(0, 5), title="gun")
    assert (result.ax.get_xlabel(), result.ax.get_title()) == ("r", "gun")
    assert result.ax.collections[0].get_clim() == (0, 5)
    assert len(lines_of(result.ax, "black")) == 4


def test_into_an_axes_and_as_plotly():
    pytest.importorskip("plotly")
    fig, ax = plt.subplots()
    assert plot_mapped_domain(Ring(), ax=ax).ax is ax
    assert type(plot_mapped_domain(Ring(), backend="plotly").fig).__module__.startswith(
        "plotly"
    )


def test_every_level_has_an_image_of_its_own_in_plotly():
    """plotly.js draws one image per place, so levels at the same place hid each other."""
    pytest.importorskip("plotly")
    figure = plot_mapped_domain(refined_ring(), "phi", backend="plotly").fig
    coarse, fine = figure.layout.images
    assert (coarse.x, coarse.sizex) == pytest.approx((-2.0, 4.0))
    # the patch: the radii up to 1.75 in the first quarter
    assert (fine.x, fine.y) == pytest.approx((0.0, 1.75))
    assert (fine.sizex, fine.sizey) == pytest.approx((1.75, 1.75))
    levels = plot_mapped_domain(refined_ring(), backend="plotly").fig
    assert [t.name for t in levels.data if t.showlegend] == ["level 0", "level 1"]


# --- 3-D --------------------------------------------------------------------------------------


def test_a_torus_is_open_for_a_quarter():
    pytest.importorskip("plotly")
    result = show(Torus())
    whole = plot_mapped_domain(Torus(), cut=None)
    outer = 4 * np.pi**2 * 3.0
    assert surface(whole) == pytest.approx(outer, rel=5e-3)
    assert surface(result) == pytest.approx(0.75 * outer + 2 * np.pi, rel=5e-3)
    # the camera looks into the cut, which is at the last quarter of zeta: x > 0, y > 0
    eye = result.fig.layout.scene.camera.eye
    assert eye.x > 0 and eye.y > 0
    assert whole.fig.layout.scene.camera.eye.y < 0


def scaled(cut):
    return (
        cut if cut == "auto" else {a: (lo / 6, hi / 6) for a, (lo, hi) in cut.items()}
    )


@pytest.mark.parametrize(
    "cut", ["auto", {"zeta": (0.0, 1.9)}, {"eta": (0, 2), "zeta": (1, 4)}]
)
def test_the_levels_meet_at_a_cut(cut):
    """The sections are as large as those of the unrefined mesh: no notch, no inner walls."""
    pytest.importorskip("plotly")
    refined = refined_torus()
    # flat faces, so that both levels have the same surface
    refined.mapping = Box()
    plain = Mesh(Box(), refined.shape, refined.patches[:1])
    shown = [surface(plot_mapped_domain(m, cut=scaled(cut))) for m in (refined, plain)]
    assert shown[0] == pytest.approx(shown[1])


def test_an_open_box_and_its_lines():
    pytest.importorskip("plotly")
    result = plot_mapped_domain(Box(), cells=2)
    assert surface(result) == pytest.approx(6.0)
    lines = result.fig.data[-1]
    assert lines.type == "scatter3d"
    # above the surface, by little
    assert np.nanmax(lines.x) == pytest.approx(1.003, abs=1e-6)
    assert not [
        t
        for t in plot_mapped_domain(Box(), grid=False).fig.data
        if t.type == "scatter3d"
    ]


def test_a_field_and_the_levels_in_3d():
    pytest.importorskip("plotly")
    colored = plot_mapped_domain(refined_torus(), "phi", cmap="RdBu_r", title="mode")
    axis = colored.fig.layout.coloraxis
    assert axis.colorbar.title.text == "Potential [V]"
    assert all(axis.cmin <= m.intensity.min() for m in meshes(colored))
    assert all(len(m.intensity) == len(m.i) for m in meshes(colored))
    levels = plot_mapped_domain(refined_torus())
    named = [m.name for m in meshes(levels) if m.showlegend]
    assert sorted(named) == ["level 0", "level 1"]


def test_a_large_surface_warns(monkeypatch):
    pytest.importorskip("plotly")
    monkeypatch.setattr(mapped_domains, "_MANY_TRIANGLES", 10)
    with pytest.warns(UserWarning, match="write_vtk"):
        plot_mapped_domain(Box(), cells=2)


# --- ranks and errors -------------------------------------------------------------------------


def test_every_rank_takes_part_and_one_draws(monkeypatch):
    mesh = refined_ring(root=False)
    assert not plot_mapped_domain(mesh).show()
    assert len(mesh.asked) == 2
    monkeypatch.setenv("PMI_RANK", "1")
    monkeypatch.setattr(mapped_domains, "is_plotting_rank", lambda: False)
    assert not plot_mapped_domain(Ring())


class Line:
    ndim, bounds = 1, ((0.0, 1.0),)

    def physical(self, logical):
        return logical


@pytest.mark.parametrize(
    "domain, options, message",
    [
        (Line(), {}, "1-D"),
        (xr.Dataset(coords={"x_node": [0.0, 1.0]}), {}, "1-D"),
        (xr.Dataset({"n": ("x", [1.0])}), {}, "no node positions"),
        (Ring(), {"field": "phi"}, "no fields"),
        (Ring(), {"cells": 0}, "positive"),
        (Ring(), {"cut": "half"}, "'auto'"),
        (Ring(), {"cut": {"r": (0, 1)}}, "axes"),
        (Ring(), {"cut": {"xi": (0, 3)}}, "nothing"),
        (refined_ring(), {"cells": 3}, "own cells"),
        (refined_ring(), {"field": "e"}, "2 components"),
        (refined_ring(), {"field": "phi", "component": 1}, "scalar"),
        (refined_ring(), {"field": "odd"}, "no dimension"),
    ],
)
def test_what_cannot_be_drawn(domain, options, message):
    with pytest.raises(ValueError, match=message):
        plot_mapped_domain(domain, **options)


def test_other_errors():
    pytest.importorskip("plotly")
    ds = dataset(refined_ring(), *refined_ring().patches[0])
    with pytest.raises(ValueError, match="no field 'phi'"):
        plot_mapped_domain(ds, "phi")
    ds["w"] = (("xi", "eta", "a", "b"), np.zeros((4, 16, 2, 2)))
    with pytest.raises(ValueError, match="select one entry"):
        plot_mapped_domain(ds, "w")
    with pytest.raises(ValueError, match="no Matplotlib axes"):
        plot_mapped_domain(Box(), ax=plt.subplots()[1])
    with pytest.raises(TypeError, match="no map"):
        plot_mapped_domain("tokamak")
