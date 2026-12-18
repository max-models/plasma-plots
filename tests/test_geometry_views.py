"""Views of simgeometry and mpiarray objects in ``plasma_plots.geometry``, drawn from the real objects."""

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

sg = pytest.importorskip("simgeometry")
pytest.importorskip(
    "skimage"
)  # simgeometry's mesh extra: surfaces and section outlines
from mpiarray.domain_decomposition import DomainDecomposition  # noqa: E402
from mpiarray.grid import Grid  # noqa: E402
from simgeometry import (  # noqa: E402
    Circle,
    Cuboid,
    FunctionObject2D,
    GeometryCollection,
    Rectangle,
    SimulationDomain,
    Sphere,
)

from plasma_plots import geometry  # noqa: E402
from plasma_plots.geometry import (  # noqa: E402
    plot_crossings,
    plot_decomposition,
    plot_grid,
    plot_section_3d,
    plot_shape,
    plot_shape_3d,
    show,
)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def pv():
    pv = pytest.importorskip("pyvista")
    pv.OFF_SCREEN = True
    return pv


def signed_areas(patch):
    """The shoelace area of each loop of a patch: negative for a hole."""
    return [
        0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        for x, y in (loop[:-1].T for loop in patch.get_path().to_polygons())
    ]


def shell():
    return Sphere((0.0, 0.0, 0.0), 1.0) - Sphere((0.0, 0.0, 0.0), 0.4)


def domain_2d(objects=None):
    return SimulationDomain(
        ndim=2,
        lower_bound=(0.0, 0.0),
        upper_bound=(2.0, 1.0),
        num_gridpoints=(9, 5),
        objects=objects,
    )


# --- plot_shape -------------------------------------------------------------------------------


def test_a_2d_shape_is_filled_from_its_outline():
    ax = plot_shape(Circle((0.5, 0.5), 0.25))
    (patch,) = ax.patches
    vertices = patch.get_path().vertices
    radii = np.hypot(vertices[:, 0] - 0.5, vertices[:, 1] - 0.5)
    assert np.allclose(radii, 0.25, atol=1e-3)
    assert ax.get_legend() is None  # one shape: nothing to tell apart


def test_a_collection_has_one_color_and_legend_entry_per_object():
    collection = GeometryCollection(
        {"wall": Rectangle((0.5, 0.1), (1.0, 0.2)), "probe": Circle((0.5, 0.6), 0.1)},
        styles={"probe": {"color": "red"}},
    )
    ax = plot_shape(collection)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["wall", "probe"]
    assert ax.patches[1].get_edgecolor()[:3] == (1.0, 0.0, 0.0)


def test_an_inverted_shape_is_the_region_with_a_hole():
    ax = plot_shape(Circle((1.0, 0.5), 0.3, inverted=True), bounds=((0, 0), (2, 1)))
    areas = sorted(signed_areas(ax.patches[0]))  # filled by the non-zero rule
    assert np.isclose(areas[0], -np.pi * 0.3**2, rtol=1e-2)  # the hole, clockwise
    assert np.isclose(areas[1], 2.0)  # the frame, counter-clockwise


def test_an_inverted_circle_renders_as_a_hole():
    fig, ax = plt.subplots()
    plot_shape(
        Circle((1.0, 0.5), 0.3, inverted=True),
        ax=ax,
        bounds=((0, 0), (2, 1)),
        colors="red",
        opacity=1.0,
    )
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(0.0, 1.0)
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())

    def pixel(point):
        x, y = ax.transData.transform(point)
        return image[int(image.shape[0] - y), int(x), :3].tolist()

    assert pixel((1.0, 0.5)) == [255, 255, 255]
    assert pixel((0.1, 0.1)) == pixel((1.9, 0.9)) == [255, 0, 0]


def test_drawn_over_given_axes_their_labels_stay():
    fig, ax = plt.subplots()
    ax.set_xlabel("x (m)")
    plot_shape(domain_2d([Circle((1.0, 0.5), 0.2)]), ax=ax, grid=False, labels=False)
    assert ax.get_xlabel() == "x (m)" and ax.get_aspect() == "auto"
    assert ax.get_legend() is None


def test_an_inverted_function_object_is_sampled_over_the_domain():
    hole = FunctionObject2D(
        lambda c: (c[0] - 1.0) ** 2 + (c[1] - 0.5) ** 2 <= 0.09,
        lower_bound=(0.7, 0.2),
        upper_bound=(1.3, 0.8),
        inverted=True,
    )
    ax = plot_shape(domain_2d([hole]), resolution=41)
    (mesh,) = [c for c in ax.collections if hasattr(c, "get_array")]
    coordinates = mesh.get_coordinates()
    assert np.isclose(coordinates[..., 0].min(), 0.0, atol=0.05)
    assert np.isclose(coordinates[..., 0].max(), 2.0, atol=0.05)
    values = mesh.get_array()
    assert 0 < values.count() < values.size  # the hole is masked


def test_a_1d_domain_is_its_bounds():
    domain = SimulationDomain(
        ndim=1, lower_bound=(0.0,), upper_bound=(2.0,), num_gridpoints=(5,)
    )
    ax = plot_shape(domain)
    assert [line.get_xdata()[0] for line in ax.lines] == [0.0, 2.0]


def test_a_shape_without_outline_is_a_sampled_mask():
    disc = FunctionObject2D(
        lambda p: (p[0] - 0.5) ** 2 + (p[1] - 0.5) ** 2 < 0.04,
        lower_bound=(0.2, 0.2),
        upper_bound=(0.8, 0.8),
    )
    ax = plot_shape(disc, resolution=32)
    (mesh,) = ax.collections
    assert mesh.get_array().count() > 0  # the masked samples inside the disc


def test_a_3d_shape_is_sliced():
    ax = plot_shape(shell(), z=0.2, resolution=64)
    assert ax.get_title() == "z = 0.2"
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("x", "y")
    areas = sorted(signed_areas(ax.patches[0]))
    outer, inner = np.sqrt(1 - 0.2**2), np.sqrt(0.4**2 - 0.2**2)
    assert np.isclose(areas[0], -np.pi * inner**2, rtol=0.05)  # the hole
    assert np.isclose(areas[1], np.pi * outer**2, rtol=0.02)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({}, "plot_shape_3d"), ({"x": 0.0, "y": 0.0}, "one coordinate")],
)
def test_a_3d_shape_needs_one_slice(kwargs, message):
    with pytest.raises(ValueError, match=message):
        plot_shape(shell(), **kwargs)


def test_a_slice_of_a_2d_shape_is_refused():
    with pytest.raises(ValueError, match="3-D shape"):
        plot_shape(Circle((0.5, 0.5), 0.25), z=0.0)


def test_a_domain_is_drawn_with_its_outline_and_grid():
    domain = domain_2d([Circle((1.0, 0.5), 0.2)])
    ax = plot_shape(domain, grid=True, nodes=True)
    frame = ax.lines[-1].get_xydata()
    assert np.allclose(frame.min(axis=0), (0, 0)) and np.allclose(
        frame.max(axis=0), (2, 1)
    )
    grid_lines = [c for c in ax.collections if hasattr(c, "get_segments")]
    assert len(grid_lines[0].get_segments()) == 9 + 5
    nodes = ax.collections[-1]
    assert nodes.get_array().sum() == 1  # the node at the circle's centre


def test_a_domain_without_objects_is_its_outline_and_grid():
    ax = plot_shape(domain_2d(), grid=True)
    assert not ax.patches and len(ax.lines) == 1


def test_grid_true_needs_a_domain():
    with pytest.raises(ValueError, match="SimulationDomain"):
        plot_shape(Circle((0.5, 0.5), 0.25), grid=True)


def test_a_grid_of_another_dimension_is_refused():
    with pytest.raises(ValueError, match="must match"):
        plot_shape(Circle((0.5, 0.5), 0.25), grid=Grid(1, (0.0,), (1.0,), (5,)))


def test_normals_point_outwards():
    ax = plot_shape(Circle((0.5, 0.5), 0.25), normals=True, resolution=64)
    quiver = next(c for c in ax.collections if hasattr(c, "U"))
    offsets = quiver.get_offsets() - 0.5
    assert np.all(offsets[:, 0] * quiver.U + offsets[:, 1] * quiver.V > 0)


# --- plot_shape_3d ----------------------------------------------------------------------------


def test_a_3d_shape_is_a_surface_per_object(pv):
    collection = GeometryCollection(
        {
            "ball": Sphere((0.0, 0.0, 0.0), 0.5),
            "box": Cuboid((1.5, 0.0, 0.0), (1, 1, 1)),
        }
    )
    plotter = plot_shape_3d(collection, resolution=16)
    try:
        assert isinstance(plotter, pv.Plotter)
        assert len(plotter.meshes) == 2
        assert plotter.legend is not None
    finally:
        plotter.close()


def test_a_clip_plane_keeps_one_half(pv):
    plotter = plot_shape_3d(
        Sphere((0.0, 0.0, 0.0), 1.0),
        resolution=16,
        clip=((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        show_bounds=False,
    )
    try:
        (mesh,) = plotter.meshes
        assert mesh.points[:, 2].min() >= -1e-12
    finally:
        plotter.close()
    with pytest.raises(ValueError, match="nonzero normal"):
        plot_shape_3d(Sphere((0, 0, 0), 1.0), resolution=8, clip=((0, 0, 0), (0, 0, 0)))


def test_voltages_color_the_conductors(pv):
    collection = GeometryCollection(
        {
            "anode": Sphere((0.0, 0.0, 0.0), 0.5),
            "cathode": Sphere((2.0, 0.0, 0.0), 0.5),
        },
        voltages={"anode": 100.0, "cathode": 0.0},
    )
    plotter = plot_shape_3d(collection, resolution=12, color_by="voltage")
    try:
        values = sorted(float(m.point_data["voltage"][0]) for m in plotter.meshes)
        assert values == [0.0, 100.0]
    finally:
        plotter.close()
    with pytest.raises(ValueError, match="voltages"):
        plot_shape_3d(Sphere((0, 0, 0), 1.0), color_by="voltage")


def test_points_grid_and_normals_overlay_the_surfaces(pv):
    grid = Grid(3, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), (3, 3, 3))
    plotter = plot_shape_3d(
        Sphere((0.0, 0.0, 0.0), 0.5),
        resolution=12,
        grid=grid,
        nodes=True,
        normals=True,
        points={"samples": np.zeros((3, 4))},
    )
    try:
        assert len(plotter.meshes) >= 4  # surface, arrows, grid lines, nodes, samples
    finally:
        plotter.close()


def test_one_shape_has_no_legend_and_plain_normals(pv):
    plotter = plot_shape_3d(Sphere((0.0, 0.0, 0.0), 0.5), resolution=12, normals=True)
    try:
        assert plotter.legend is None  # one shape: nothing to tell apart
        assert not plotter.scalar_bars  # the arrows are one color, not by magnitude
    finally:
        plotter.close()


def test_nan_points_are_dropped_and_sized(pv):
    points = np.array([[0.0, 0.1, np.nan], [0.0, 0.2, 0.0], [0.0, 0.3, 0.0]])
    plotter = plot_shape_3d(
        Sphere((0.0, 0.0, 0.0), 0.5),
        resolution=12,
        points={"hits": points},
        point_size=5,
        show_bounds=False,
    )
    try:
        cloud = plotter.meshes[-1]
        assert cloud.n_points == 2 and np.isfinite(cloud.points).all()
        assert np.isfinite(plotter.bounds).all()
        actor = list(plotter.actors.values())[-1]
        assert actor.prop.point_size == 5
    finally:
        plotter.close()


def test_plot_shape_3d_needs_3d(pv):
    with pytest.raises(ValueError, match="3-D shapes"):
        plot_shape_3d(Circle((0.5, 0.5), 0.25))


# --- plot_section_3d --------------------------------------------------------------------------


def test_a_section_is_drawn_with_its_plane_and_outline(pv):
    plotter = plot_section_3d(
        shell().slice(z=0.2), resolution=16, outline_resolution=48
    )
    try:
        assert {"section plane", "section outline"} <= set(plotter.actors)
        outline = plotter.actors["section outline"].mapper.dataset
        assert np.allclose(outline.points[:, 2], 0.2)
    finally:
        plotter.close()


def test_a_section_that_misses_the_shape_is_the_plane_only(pv):
    plotter = plot_section_3d(
        Sphere((0.0, 0.0, 0.0), 0.5).slice(z=0.9),
        bounds=((-1, -1, -1), (1, 1, 1)),
        resolution=12,
        outline_resolution=32,
    )
    try:
        assert "section plane" in plotter.actors
        assert "section outline" not in plotter.actors
    finally:
        plotter.close()


def test_plot_section_3d_needs_a_section():
    with pytest.raises(ValueError, match="plane section"):
        plot_section_3d(Sphere((0.0, 0.0, 0.0), 0.5))


# --- plot_grid and plot_decomposition ---------------------------------------------------------


def test_a_2d_grid_is_its_lines_and_nodes():
    ax = plot_grid(Grid(2, (0.0, 0.0), (1.0, 1.0), (4, 3)), nodes=True)
    assert len(ax.lines) == 4 + 3
    assert len(ax.collections[0].get_offsets()) == 12


def test_a_3d_grid_is_one_line_set(pv):
    plotter = plot_grid(Grid(3, (0, 0, 0), (1, 1, 1), (3, 3, 3)))
    try:
        (lines,) = plotter.meshes
        assert lines.n_lines == 3 * 9
    finally:
        plotter.close()


def test_a_2d_decomposition_is_a_rectangle_per_rank():
    preview = DomainDecomposition.preview(4, ndim=2)
    ax = plot_decomposition(
        preview, (0.0, 0.0), (2.0, 1.0), (17, 9), shape=Circle((1.0, 0.5), 0.2)
    )
    assert len(ax.patches) == 4
    assert [t.get_text() for t in ax.texts] == [f"rank {r}" for r in range(4)]
    assert len(ax.lines) == 1  # the circle's outline


def test_a_3d_decomposition_is_a_box_per_rank(pv):
    preview = DomainDecomposition.preview(8, ndim=3)
    plotter = plot_decomposition(
        preview,
        (0.0, 0.0, 0.0),
        (2.0, 1.0, 1.0),
        (17, 9, 9),
        shape=Sphere((1.0, 0.5, 0.5), 0.3),
        resolution=12,
    )
    try:
        assert len(plotter.meshes) == 9 and plotter.legend is not None
    finally:
        plotter.close()
    plotter = plot_decomposition(
        DomainDecomposition.preview(64, ndim=3), (0, 0, 0), (1, 1, 1), (9, 9, 9)
    )
    try:  # many ranks: a rank color scale instead of a legend
        assert len(plotter.meshes) == 64 and "rank" in plotter.scalar_bars
    finally:
        plotter.close()


def test_a_decomposition_and_a_shape_must_match():
    with pytest.raises(ValueError, match="3-D"):
        plot_decomposition(
            DomainDecomposition.preview(2, ndim=2),
            (0, 0),
            (1, 1),
            (5, 5),
            shape=Sphere((0, 0, 0), 1.0),
        )


# --- plot_crossings ---------------------------------------------------------------------------


def test_crossings_of_a_2d_grid_with_normals():
    grid = Grid(2, (0.0, 0.0), (1.0, 1.0), (11, 11))
    edges = Circle((0.5, 0.5), 0.27).cut_edges(grid)
    ax = plot_crossings(edges, normals=True, nodes=True)
    crossings = next(
        c for c in ax.collections if len(c.get_offsets()) == edges.points.shape[1]
    )
    radii = np.hypot(*(crossings.get_offsets() - 0.5).T)
    assert np.allclose(radii, 0.27, atol=1e-6)
    assert any(hasattr(c, "U") for c in ax.collections)


def test_crossings_of_a_3d_grid(pv):
    grid = Grid(3, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), (7, 7, 7))
    edges = Sphere((0.0, 0.0, 0.0), 0.55).cut_edges(grid)
    plotter = plot_crossings(edges, normals=True, nodes=True, resolution=12)
    try:
        assert "normals" in plotter.actors
        arrows = plotter.actors["normals"].mapper.dataset
        # 5 % of the extent 1.1, not half the spacing
        assert np.ptp(arrows.points, axis=0).max() < 1.1 + 2 * 0.06
        assert len(plotter.meshes) >= 3
    finally:
        plotter.close()
    ax = plot_crossings(edges, z=0.0, surface=True)
    assert ax.get_title() == "z = 0"
    with pytest.raises(ValueError, match="one grid plane"):
        plot_crossings(edges, x=0.0, y=0.0)


def test_bracketed_crossings(pv):
    grid = Grid(3, (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), (7, 7, 7))
    from simgeometry.cut_edges import bracketed_edge_geometry

    edges = bracketed_edge_geometry(grid, [Sphere((0.0, 0.0, 0.0), 0.55)])
    plotter = plot_crossings(edges, nodes=True, resolution=12)
    try:
        assert len(plotter.meshes) >= 3  # surface, solid nodes, crossings
    finally:
        plotter.close()


# --- show -------------------------------------------------------------------------------------


def test_show_picks_the_view(pv):
    assert hasattr(show(Circle((0.5, 0.5), 0.25)), "patches")
    assert hasattr(show(shell(), z=0.0, resolution=32), "patches")
    plotter = show(shell(), resolution=12)
    try:
        assert isinstance(plotter, pv.Plotter)
    finally:
        plotter.close()
    assert hasattr(show(Grid(2, (0, 0), (1, 1), (3, 3))), "lines")
    ax = show(
        DomainDecomposition.preview(2, ndim=2),
        lower_bound=(0, 0),
        upper_bound=(1, 1),
        num_gridpoints=(5, 5),
    )
    assert len(ax.patches) == 2
    assert hasattr(show(domain_2d([Circle((1.0, 0.5), 0.2)]), grid=True), "patches")
    with pytest.raises(TypeError, match="no geometry"):
        show(object())


def test_the_views_import_no_simgeometry():
    source = open(geometry.__file__).read()
    assert "import simgeometry" not in source and "from simgeometry" not in source
