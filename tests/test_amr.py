"""Leaves of a refined mesh: amr_cells, amr_to_grid, plot_amr, animate_amr and the cells overlay."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import xarray as xr

import plasma_plots
from plasma_plots.amr import (
    AMRCells,
    amr_cells,
    amr_to_grid,
    animate_amr,
    draw_cells,
    plot_amr,
)
from plasma_plots.trees import build_quadtree

# one coarse leaf on the left, four leaves of the next level on the right, all in [0, 2] x [0, 1]
BOXES = np.array(
    [
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 0.0, 1.5, 0.5],
        [1.5, 0.0, 2.0, 0.5],
        [1.0, 0.5, 1.5, 1.0],
        [1.5, 0.5, 2.0, 1.0],
    ]
)
VALUES = np.array([1.0, 2.0, 3.0, 4.0, 5.0])


def test_amr_cells_from_boxes_corners_datasets_and_quadtrees():
    cells = amr_cells(BOXES, ranks=[0, 1, 1, 1, 1])
    assert isinstance(cells, AMRCells) and len(cells) == 5
    assert cells.levels.tolist() == [0, 1, 1, 1, 1]
    assert cells.extent == (0.0, 2.0, 0.0, 1.0)
    assert np.allclose(cells.centers[0], [0.5, 0.5])
    assert np.allclose(cells.widths[1], [0.5, 0.5])
    same = amr_cells(lower=BOXES[:, :2], upper=BOXES[:, 2:])
    assert np.array_equal(same.lower, cells.lower)
    assert amr_cells(boxes=BOXES, scale=1e3).extent == (0.0, 2000.0, 0.0, 1000.0)
    # an AMRCells passes through, with overrides
    again = amr_cells(cells, counts=[1, 2, 3, 4, 5])
    assert again.ranks.tolist() == [0, 1, 1, 1, 1] and again.counts.sum() == 15
    ds = xr.Dataset(
        {name: ("cell", BOXES[:, k]) for k, name in enumerate(("x0", "y0", "x1", "y1"))}
        | {"level": ("cell", [3, 4, 4, 4, 4]), "rank": ("cell", [0, 0, 1, 1, 2])}
        | {"count": ("cell", [9, 1, 1, 1, 1])}
    )
    from_ds = amr_cells(ds)
    assert from_ds.levels.tolist() == [3, 4, 4, 4, 4]
    assert from_ds.ranks.tolist() == [0, 0, 1, 1, 2]
    assert from_ds.counts.tolist() == [9, 1, 1, 1, 1]
    tree = build_quadtree(
        np.random.default_rng(0).uniform(-1, 1, (2, 200)), bounds=(0, 0, 1)
    )
    leaves = amr_cells(tree)
    assert len(leaves) == int(tree.leaves.sum())
    assert leaves.counts.sum() == 200


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({}, "give the leaves"),
        ({"cells": np.zeros((3, 3))}, "shape"),
        ({"lower": np.zeros((2, 2)), "upper": np.ones((3, 2))}, "upper corners"),
        ({"cells": [[0, 0, 0, 1]]}, "x1 > x0"),
        ({"cells": BOXES, "ranks": [0, 1]}, "2 ranks"),
        ({"cells": xr.Dataset({"x0": ("c", [0.0])})}, "lacks"),
    ],
)
def test_amr_cells_rejects_what_describes_no_leaves(kwargs, message):
    with pytest.raises(ValueError, match=message):
        amr_cells(**kwargs)


def test_amr_to_grid_fills_coarse_leaves_and_averages_fine_ones():
    fine = amr_to_grid(BOXES, VALUES, attrs={"label": "$n$"})
    assert fine.dims == ("y", "x") and fine.shape == (2, 4)
    assert np.allclose(fine.values, [[1, 1, 2, 3], [1, 1, 4, 5]])
    assert fine.attrs["label"] == "$n$"
    assert np.allclose(fine.x, [0.25, 0.75, 1.25, 1.75])
    coarse = amr_to_grid(BOXES, VALUES, level=0)
    assert np.allclose(coarse.values, [[1.0, 3.5]])  # the four fine leaves averaged
    # a Dataset's variable by name, keeping its attributes; NaN leaves are left out
    ds = xr.Dataset(
        {name: ("cell", BOXES[:, k]) for k, name in enumerate(("x0", "y0", "x1", "y1"))}
        | {"n": ("cell", [1.0, np.nan, 3.0, 4.0, 5.0], {"units": "m^-3"})}
    )
    named = amr_to_grid(ds, "n", level=0)
    assert named.name == "n" and named.attrs["units"] == "m^-3"
    assert np.isclose(named.values[0, 1], 4.0)
    with pytest.raises(ValueError, match="3 values"):
        amr_to_grid(BOXES, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="no variable"):
        amr_to_grid(BOXES, "n")


def test_plot_amr_colors_outlines_fills_leaves_and_draws_a_field():
    cells = amr_cells(BOXES, ranks=[0, 1, 1, 2, 2], counts=[5, 1, 2, 3, 4])
    levels = plot_amr(cells, points=np.array([[0.2, 0.3], [1.2, 0.7]]))
    assert levels.data["grid"] is None
    assert levels.ax.get_title() == "5 leaves, 2 levels"
    ranks = plot_amr(cells, color="rank", fill=True)
    grid = ranks.data["grid"]
    assert grid["values"].shape == (2, 3)  # the edges 0, 1, 1.5, 2 and 0, 0.5, 1
    assert np.allclose(grid["x_edges"], [0.0, 1.0, 1.5, 2.0])
    assert np.allclose(grid["values"], [[0, 1, 1], [0, 2, 2]])
    plot_amr(cells, color="count")
    plot_amr(cells, color=None, title="mesh")
    density = xr.DataArray(VALUES, dims="cell", attrs={"label": "$n$", "units": "m^-3"})
    field = plot_amr(cells, density, log=True, outline_color="none")
    assert np.allclose(field.data["grid"]["values"], [[1, 2, 3], [1, 4, 5]])
    assert "$n$" in field.fig.axes[-1].get_ylabel()
    signed = plot_amr(cells, VALUES - 3.0, symmetric=True, vmin=-1.0)
    assert signed.artists[0].norm.vmin == -2.0  # symmetric about zero
    with pytest.raises(ValueError, match="color must be"):
        plot_amr(cells, color="depth")
    with pytest.raises(ValueError, match="needs the leaves' ranks"):
        plot_amr(BOXES, color="rank")


def test_plot_amr_and_draw_cells_convert_to_plotly():
    pytest.importorskip("plotly")
    cells = amr_cells(BOXES, ranks=[0, 1, 1, 2, 2])
    field = plot_amr(cells, VALUES, backend="plotly")
    assert any(trace.type == "heatmap" for trace in field.fig.data)
    outlines = plot_amr(cells, color="rank", backend="plotly")
    assert len(outlines.fig.data) > 1
    result = plot_amr(cells)
    collection = draw_cells(result.ax, cells, color="level")
    assert collection.get_array().tolist() == [0, 1, 1, 1, 1]


def test_animate_amr_follows_a_changing_mesh():
    meshes = [BOXES, BOXES[[0]].copy() * [1, 1, 2, 1]]
    meshes[1] = np.array([[0.0, 0.0, 2.0, 1.0]])
    values = [VALUES, np.array([2.0])]
    movie = animate_amr(meshes, values, times=[0.0, 1.0], log=True)
    assert movie._plasma_sweep == ("t", [0.0, 1.0])
    movie._func(1)
    by_rank = animate_amr(
        [amr_cells(BOXES, ranks=[0, 1, 1, 2, 2])] * 3,
        color="rank",
        fill=True,
        points=[np.zeros((1, 2))] * 3,
        max_frames=2,
    )
    by_rank._func(2)
    plain = animate_amr([BOXES, BOXES], color=None, title="{leaves} at {time}")
    plain._func(1)
    animate_amr([BOXES, BOXES], color="level")._func(1)
    with pytest.raises(ValueError, match="at least one mesh"):
        animate_amr([])
    with pytest.raises(ValueError, match="one entry per frame"):
        animate_amr(amr_cells(BOXES))
    with pytest.raises(ValueError, match="frames of values"):
        animate_amr([BOXES, BOXES], [VALUES])
    with pytest.raises(ValueError, match="times"):
        animate_amr([BOXES, BOXES], times=[0.0])
    with pytest.raises(ValueError, match="color must be"):
        animate_amr([BOXES], color="depth")


def test_animate_amr_converts_to_plotly():
    pytest.importorskip("plotly")
    result = animate_amr([BOXES, BOXES], [VALUES, VALUES[::-1]], backend="plotly")
    assert len(result.fig.frames) == 2


def field_over_t():
    x = np.linspace(0.25, 1.75, 4)
    y = np.array([0.25, 0.75])
    return xr.DataArray(
        np.random.default_rng(0).normal(size=(3, 2, 4)),
        dims=("t", "y", "x"),
        coords={"t": [0.0, 1.0, 2.0], "y": y, "x": x},
        name="n",
    )


def test_the_cells_overlay_draws_the_mesh_of_each_frame():
    field = field_over_t()
    one = field.plasma.plot.slice(
        x="x", y="y", t=-1, overlays={"cells": BOXES, "cell_color": "k"}
    )
    assert any(type(a).__name__ == "LineCollection" for a in one.ax.collections)
    coarse = np.array([[0.0, 0.0, 2.0, 1.0]])
    meshes = [coarse, coarse, BOXES]
    last = field.plasma.plot.slice(x="x", y="y", t=-1, overlays={"cells": meshes})
    outlines = [a for a in last.ax.collections if type(a).__name__ == "LineCollection"]
    assert len(outlines[-1].get_segments()) == 5
    by_time = {0.0: coarse, 2.0: BOXES}
    first = field.plasma.plot.slice(x="x", y="y", t=0, overlays={"cells": by_time})
    outlines = [a for a in first.ax.collections if type(a).__name__ == "LineCollection"]
    assert len(outlines[-1].get_segments()) == 1
    field.plasma.plot.animation(
        x="x", y="y", overlays={"cells": meshes, "cell_color": "level"}
    )
    with pytest.raises(ValueError, match="2 meshes for 3 values"):
        field.plasma.plot.slice(x="x", y="y", t=0, overlays={"cells": meshes[:2]})
    still = field.isel(t=0, drop=True)
    with pytest.raises(ValueError, match="one value of"):
        still.plasma.plot.slice(x="x", y="y", overlays={"cells": by_time})
    with pytest.raises(ValueError, match="one mesh per value"):
        still.plasma.plot.slice(x="x", y="y", overlays={"cells": meshes})


def test_the_top_level_names():
    assert plasma_plots.plot_amr is plot_amr
    assert plasma_plots.amr_cells is amr_cells


def test_many_ranks_get_categorical_colors_and_thinned_ticks():
    import matplotlib.pyplot as plt

    boxes = np.column_stack(
        [np.arange(25.0), np.zeros(25), np.arange(25.0) + 1, np.ones(25)]
    )
    cells = amr_cells(boxes, ranks=np.arange(25))
    result = plot_amr(cells, color="rank", fill=True)
    assert len(result.fig.axes[-1].get_yticks()) <= 13
    _, ax = plt.subplots()
    plot_amr(cells, color="rank", cmap="viridis", ax=ax)
    plot_amr(cells, np.arange(25.0) + 1, log=True, vmin=1.0, vmax=30.0, ax=ax)
