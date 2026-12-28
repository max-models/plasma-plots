"""Adaptive mesh refinement: the leaves of a refined mesh, and fields stored on them.

An AMR code (a quadtree PIC code, a block-structured code) covers its domain with
rectangular leaves of several sizes. :class:`AMRCells` holds them as plain arrays: the lower and
upper corner of every leaf, its refinement level, and optionally the MPI rank that owns it and
the particles it holds. :func:`amr_cells` builds one from an ``(n, 4)`` array of boxes
``(x0, y0, x1, y1)``, a Dataset with the variables ``x0``, ``y0``, ``x1``, ``y1`` (and ``level``,
``rank``, ``count``) or the leaves of a :class:`~plasma_plots.trees.QuadtreeCells`, so the plots
need no reader of a code's files.

:func:`plot_amr` draws the leaves, colored by level, rank or particle count, or a field with one
value per leaf, filled exactly on the leaves (no resampling); :func:`animate_amr` follows a mesh
that refines and coarsens over time. :func:`amr_to_grid` puts a field on the leaves onto a
uniform grid as a labeled DataArray, for ``.plasma.plot.slice``, lineouts and spectra, and the
``cells`` overlay of the slice plots draws the leaves over any field
(``overlays={"cells": cells}``).

Examples
--------
>>> cells = amr_cells(boxes, ranks=owner)
>>> plot_amr(cells, color="rank", fill=True)
>>> plot_amr(cells, density, log=True)
>>> amr_to_grid(cells, density).plasma.plot.slice(
...     x="x", y="y", overlays={"cells": cells}
... )
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import xarray as xr

from .mpi import rank_zero
from .plotly_backend import with_backend


@dataclass(frozen=True)
class AMRCells:
    """The leaves of a refined mesh as arrays, one row per leaf.

    Attributes
    ----------
    lower : numpy.ndarray
        ``(n, 2)`` lower left corners ``(x0, y0)``.
    upper : numpy.ndarray
        ``(n, 2)`` upper right corners ``(x1, y1)``.
    levels : numpy.ndarray
        ``(n,)`` refinement levels, 0 for the coarsest leaves.
    ranks : numpy.ndarray or None
        ``(n,)`` the MPI rank owning each leaf, if known.
    counts : numpy.ndarray or None
        ``(n,)`` the particles in each leaf, if known.
    widths : numpy.ndarray
        ``(n, 2)`` side lengths of the leaves.
    centers : numpy.ndarray
        ``(n, 2)`` centres of the leaves.
    extent : tuple of float
        ``(x_min, x_max, y_min, y_max)`` of the mesh.
    """

    lower: np.ndarray
    upper: np.ndarray
    levels: np.ndarray
    ranks: np.ndarray | None = None
    counts: np.ndarray | None = None

    @property
    def widths(self) -> np.ndarray:
        """``(n, 2)`` side lengths of the leaves."""
        return self.upper - self.lower

    @property
    def centers(self) -> np.ndarray:
        """``(n, 2)`` centres of the leaves."""
        return 0.5 * (self.lower + self.upper)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """``(x_min, x_max, y_min, y_max)`` of the mesh."""
        return (
            float(self.lower[:, 0].min()),
            float(self.upper[:, 0].max()),
            float(self.lower[:, 1].min()),
            float(self.upper[:, 1].max()),
        )

    def __len__(self) -> int:
        return int(self.levels.size)


def _host(array) -> np.ndarray:
    """A NumPy array, also from CuPy (``.get()``) or an xarray object."""
    if isinstance(array, xr.DataArray):
        array = array.values
    if hasattr(array, "get") and not isinstance(array, Mapping):
        array = array.get()
    return np.asarray(array)


def _optional(values, n: int, name: str) -> np.ndarray | None:
    if values is None:
        return None
    array = _host(values).astype(int).ravel()
    if array.size != n:
        raise ValueError(f"{array.size} {name} for {n} leaves")
    return array


def amr_cells(
    cells=None,
    *,
    boxes=None,
    lower=None,
    upper=None,
    levels=None,
    ranks=None,
    counts=None,
    scale: float = 1.0,
) -> AMRCells:
    """The leaves of a refined mesh, from boxes, corners, a Dataset or a quadtree.

    Parameters
    ----------
    cells : object, optional
        An :class:`AMRCells` (returned, with ``levels``, ``ranks``, ``counts`` and ``scale``
        applied), an ``(n, 4)`` array of boxes ``(x0, y0, x1, y1)``, an ``xarray.Dataset`` with
        the variables ``x0``, ``y0``, ``x1``, ``y1`` along one dimension and optionally
        ``level``, ``rank`` and ``count``, or a :class:`~plasma_plots.trees.QuadtreeCells` (its
        leaves, with their depths as levels). Default: ``boxes`` or ``lower`` and ``upper``.
    boxes : array, optional
        ``(n, 4)`` boxes ``(x0, y0, x1, y1)``, the same as passing them as ``cells``.
    lower, upper : array, optional
        ``(n, 2)`` lower left and upper right corners, instead of boxes.
    levels : array, optional
        ``(n,)`` refinement levels. Default: from the leaf sizes, ``round(log2(A_max / A) / 2)``
        with ``A`` the area of a leaf, so that halving the sides adds a level.
    ranks : array, optional
        ``(n,)`` the MPI rank owning each leaf.
    counts : array, optional
        ``(n,)`` the particles in each leaf.
    scale : float, optional
        A factor for every coordinate, e.g. ``1e3`` for leaves in m drawn in mm. Default: 1.

    Returns
    -------
    AMRCells
        The leaves.

    Raises
    ------
    ValueError
        If nothing describes the leaves, the shapes differ, or a leaf has no area.

    Examples
    --------
    >>> cells = amr_cells([[0, 0, 1, 1], [1, 0, 1.5, 0.5]])
    >>> cells.levels.tolist()
    [0, 1]
    >>> cells = amr_cells(
    ...     lower=corners, upper=corners + sizes, ranks=owner, scale=1e3
    ... )
    """
    from .amr_hdf5 import AMRDump
    from .trees import QuadtreeCells

    if isinstance(cells, AMRDump):
        cells = cells.cells
    if isinstance(cells, AMRCells):
        lower, upper = cells.lower, cells.upper
        levels = cells.levels if levels is None else levels
        ranks = cells.ranks if ranks is None else ranks
        counts = cells.counts if counts is None else counts
    elif isinstance(cells, QuadtreeCells):
        leaves = np.flatnonzero(cells.leaves)
        half = cells.half_widths[leaves, None]
        lower = cells.centers[leaves] - half
        upper = cells.centers[leaves] + half
        levels = cells.depths[leaves] if levels is None else levels
        if counts is None and cells.counts is not None:
            counts = cells.counts[leaves]
    elif isinstance(cells, xr.Dataset):
        missing = {"x0", "y0", "x1", "y1"} - set(cells.data_vars)
        if missing:
            raise ValueError(f"the Dataset lacks the variables {sorted(missing)}")
        lower = np.column_stack([_host(cells.x0).ravel(), _host(cells.y0).ravel()])
        upper = np.column_stack([_host(cells.x1).ravel(), _host(cells.y1).ravel()])
        for name, given in (("level", levels), ("rank", ranks), ("count", counts)):
            if given is None and name in cells.data_vars:
                value = cells[name]
                if name == "level":
                    levels = value
                elif name == "rank":
                    ranks = value
                else:
                    counts = value
    elif cells is not None or boxes is not None:
        array = _host(cells if cells is not None else boxes).astype(float)
        if array.ndim != 2 or array.shape[1] != 4:
            raise ValueError(f"boxes must have shape (n, 4), not {array.shape}")
        lower, upper = array[:, :2], array[:, 2:]
    if lower is None or upper is None:
        raise ValueError("give the leaves: boxes, lower= and upper=, or a Dataset")
    lower = _host(lower).astype(float).reshape(-1, 2) * scale
    upper = _host(upper).astype(float).reshape(-1, 2) * scale
    n = lower.shape[0]
    if upper.shape[0] != n:
        raise ValueError(f"{n} lower corners but {upper.shape[0]} upper corners")
    if np.any(upper <= lower):
        raise ValueError("every leaf needs x1 > x0 and y1 > y0")
    if levels is None:
        area = np.prod(upper - lower, axis=1)
        levels = np.rint(0.5 * np.log2(area.max() / area)).astype(int)
    return AMRCells(
        lower,
        upper,
        _optional(levels, n, "levels"),
        _optional(ranks, n, "ranks"),
        _optional(counts, n, "counts"),
    )


def _values(cells: AMRCells, values, source=None) -> tuple[np.ndarray, str]:
    """One value per leaf and its label, from an array, a DataArray or a Dataset's variable."""
    from .arrays import value_label

    if isinstance(values, str):
        if not isinstance(source, xr.Dataset) or values not in source.data_vars:
            raise ValueError(f"no variable {values!r} among the leaves' Dataset")
        values = source[values]
    label = value_label(values) if isinstance(values, xr.DataArray) else ""
    array = _host(values).astype(float).ravel()
    if array.size != len(cells):
        raise ValueError(f"{array.size} values for {len(cells)} leaves")
    return array, label


def _edges(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """The sorted distinct edges of the leaves along one axis, merging round-off."""
    edges = np.unique(np.concatenate([low, high]))
    span = edges[-1] - edges[0]
    keep = np.concatenate([[True], np.diff(edges) > 1e-9 * span])
    return edges[keep]


def _on_edges(cells: AMRCells, values: np.ndarray):
    """The leaves' values on the rectilinear grid of all their edges: exact, NaN off the mesh."""
    xe = _edges(cells.lower[:, 0], cells.upper[:, 0])
    ye = _edges(cells.lower[:, 1], cells.upper[:, 1])
    tolerance = 1e-9 * max(xe[-1] - xe[0], ye[-1] - ye[0])
    i0 = np.searchsorted(xe, cells.lower[:, 0] - tolerance)
    i1 = np.searchsorted(xe, cells.upper[:, 0] - tolerance)
    j0 = np.searchsorted(ye, cells.lower[:, 1] - tolerance)
    j1 = np.searchsorted(ye, cells.upper[:, 1] - tolerance)
    grid = np.full((ye.size - 1, xe.size - 1), np.nan)
    for k in range(len(cells)):
        grid[j0[k] : j1[k], i0[k] : i1[k]] = values[k]
    return xe, ye, grid


def _dump_field(cells, values):
    """A dump and a field name as the cells of its points and their values; else unchanged."""
    from .amr_hdf5 import AMRDump

    if isinstance(cells, AMRDump) and isinstance(values, str):
        return (*cells.sub_cells(values), values)
    return cells, values, None


def amr_to_grid(
    cells,
    values,
    *,
    level: int | None = None,
    name: str | None = None,
    x: str = "x",
    y: str = "y",
    attrs: dict | None = None,
) -> xr.DataArray:
    """Put a field on the leaves onto a uniform grid, as a labeled ``(y, x)`` DataArray.

    The grid has the cell size of one refinement level. A grid cell inside a coarser leaf takes
    its value; a grid cell holding several finer leaves takes their area-weighted mean. Outside
    the leaves the grid is NaN.

    Parameters
    ----------
    cells : AMRCells, AMRDump or object
        The leaves (anything :func:`amr_cells` takes). An :class:`~plasma_plots.AMRDump` with a
        field name as ``values`` is cut into the cells of its leaf blocks first.
    values : array, xarray.DataArray or str
        One value per leaf, or the name of a variable of the leaves' Dataset, or of a field of an
        ``AMRDump``. The ``label`` and ``units`` of a DataArray are kept.
    level : int, optional
        The refinement level of the grid's cells. Default: the finest leaves'.
    name : str, optional
        The name of the DataArray. Default: that of ``values``.
    x, y : str, optional
        The names of the dimensions. Default: ``"x"`` and ``"y"``.
    attrs : dict, optional
        Attributes of the DataArray (``label``, ``units``), over those of ``values``.

    Returns
    -------
    xarray.DataArray
        The field over ``y`` and ``x``, with the cell centres as coordinates.

    Raises
    ------
    ValueError
        If the number of values differs from the number of leaves.

    Examples
    --------
    >>> n = amr_to_grid(
    ...     cells, density, attrs={"label": "$n_i$", "units": "m$^{-3}$"}
    ... )
    >>> n.plasma.plot.slice(x="x", y="y", overlays={"cells": cells})
    """
    cells, values, field = _dump_field(cells, values)
    if field is not None:
        name = name or field
        values = np.asarray(values, dtype=float)
    source = cells if isinstance(cells, xr.Dataset) else None
    cells = amr_cells(cells)
    array, _ = _values(cells, values, source)
    level = int(cells.levels.max()) if level is None else int(level)
    # the cell size of a level, from the leaves of the lowest level and their sides
    base = cells.levels.min()
    coarsest = cells.levels == base
    size = cells.widths[coarsest].max(axis=0) * 2.0 ** (base - level)
    x_min, x_max, y_min, y_max = cells.extent
    nx = max(1, int(round((x_max - x_min) / size[0])))
    ny = max(1, int(round((y_max - y_min) / size[1])))
    dx, dy = (x_max - x_min) / nx, (y_max - y_min) / ny
    total = np.zeros((ny, nx))
    weight = np.zeros((ny, nx))
    i0 = np.floor((cells.lower[:, 0] - x_min) / dx + 1e-9).astype(int)
    i1 = np.maximum(
        np.ceil((cells.upper[:, 0] - x_min) / dx - 1e-9).astype(int), i0 + 1
    )
    j0 = np.floor((cells.lower[:, 1] - y_min) / dy + 1e-9).astype(int)
    j1 = np.maximum(
        np.ceil((cells.upper[:, 1] - y_min) / dy - 1e-9).astype(int), j0 + 1
    )
    # each leaf covers whole grid cells (a coarser leaf) or part of one (a finer leaf)
    overlap = np.minimum(np.prod(cells.widths, axis=1), dx * dy)
    for k in range(len(cells)):
        if np.isnan(array[k]):
            continue
        total[j0[k] : j1[k], i0[k] : i1[k]] += array[k] * overlap[k]
        weight[j0[k] : j1[k], i0[k] : i1[k]] += overlap[k]
    with np.errstate(invalid="ignore", divide="ignore"):
        grid = np.where(weight > 0, total / weight, np.nan)
    keep = dict(values.attrs) if isinstance(values, xr.DataArray) else {}
    if isinstance(values, str) and source is not None:
        keep = dict(source[values].attrs)
    keep.update(attrs or {})
    if name is None:
        name = values if isinstance(values, str) else getattr(values, "name", None)
    return xr.DataArray(
        grid,
        dims=(y, x),
        coords={
            x: (x, x_min + (np.arange(nx) + 0.5) * dx, {"long_name": f"${x}$"}),
            y: (y, y_min + (np.arange(ny) + 0.5) * dy, {"long_name": f"${y}$"}),
        },
        name=name,
        attrs=keep,
    )


def _outlines(cells: AMRCells) -> np.ndarray:
    """The outlines of the leaves as closed ``(5, 2)`` segments."""
    x0, y0 = cells.lower[:, 0], cells.lower[:, 1]
    x1, y1 = cells.upper[:, 0], cells.upper[:, 1]
    return np.stack(
        [
            np.column_stack([x0, y0]),
            np.column_stack([x1, y0]),
            np.column_stack([x1, y1]),
            np.column_stack([x0, y1]),
            np.column_stack([x0, y0]),
        ],
        axis=1,
    )


_KEYS = ("level", "rank", "count")


def _key_values(cells: AMRCells, key: str) -> np.ndarray:
    values = {"level": cells.levels, "rank": cells.ranks, "count": cells.counts}[key]
    if values is None:
        raise ValueError(
            f"color={key!r} needs the leaves' {key}s ({key}s= of amr_cells)"
        )
    return values


def _key_map(key: str, values: np.ndarray, cmap=None):
    """Colormap, norm and ticks for coloring by level, rank or count."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, Normalize

    from .trees import _discrete

    if key == "count":
        return _discrete(cmap, 256), Normalize(0, max(float(values.max()), 1.0)), None
    top = int(values.max()) if values.size else 0
    low = 0 if key == "level" else int(values.min()) if values.size else 0
    count = top - low + 1
    if key == "level":
        colors = _discrete(cmap, count)
    elif cmap is not None:
        colors = plt.get_cmap(cmap, count)
    else:  # ranks: distinct categorical colors, cycled past twenty
        palette = plt.get_cmap("tab20" if count > 10 else "tab10")
        colors = ListedColormap([palette(i % palette.N) for i in range(count)])
    ticks = np.arange(low, top + 1)
    if ticks.size > 12:
        ticks = ticks[:: int(np.ceil(ticks.size / 12))]
    return colors, Normalize(low - 0.5, top + 0.5), ticks


def draw_cells(
    ax,
    cells,
    *,
    color="w",
    linewidth: float = 0.6,
    cmap=None,
    alpha=None,
    label: str | None = None,
):
    """Draw the outlines of the leaves into an axes, in one color or by level, rank or count.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes.
    cells : AMRCells or object
        The leaves (anything :func:`amr_cells` takes).
    color : str, optional
        ``"level"``, ``"rank"`` or ``"count"``, or a Matplotlib color for all outlines.
        Default: ``"w"``.
    linewidth : float, optional
        The width of the outlines in points. Default: 0.6.
    cmap : str or matplotlib.colors.Colormap, optional
        The colormap for ``"level"``, ``"rank"`` or ``"count"``. Default: viridis without its
        darkest fifth for levels and counts, categorical colors for ranks.
    alpha : float, optional
        The opacity of the outlines. Default: opaque.
    label : str, optional
        The name of the outlines in a legend. Default: none.

    Returns
    -------
    matplotlib.collections.LineCollection
        The outlines, colored through a colormap for ``"level"``, ``"rank"`` and ``"count"``.

    Raises
    ------
    ValueError
        If the leaves lack the ranks or counts to color by.

    Examples
    --------
    >>> draw_cells(result.ax, cells, color="level")
    """
    from matplotlib.collections import LineCollection

    cells = amr_cells(cells)
    outlines = LineCollection(
        _outlines(cells), linewidths=linewidth, alpha=alpha, zorder=3, label=label
    )
    # the values of the field below are what a reader wants under the cursor
    outlines._plasma_hover = False
    if color in _KEYS:
        values = _key_values(cells, color)
        colors, norm, _ = _key_map(color, values, cmap)
        outlines.set_array(values.astype(float))
        outlines.set_cmap(colors)
        outlines.set_norm(norm)
    else:
        outlines.set_color(color)
    ax.add_collection(outlines)
    return outlines


def _cells_and_values(cells, values):
    cells, values, field = _dump_field(cells, values)
    source = cells if isinstance(cells, xr.Dataset) else None
    cells = amr_cells(cells)
    if values is None:
        return cells, None, ""
    if field is not None:
        return cells, np.asarray(values, dtype=float), field
    array, label = _values(cells, values, source)
    return cells, array, label


def _value_norm(array, *, log, symmetric, vmin, vmax):
    from matplotlib.colors import LogNorm, Normalize

    finite = array[np.isfinite(array)]
    if log:
        positive = finite[finite > 0]
        lo = vmin if vmin is not None else (positive.min() if positive.size else 1.0)
        hi = vmax if vmax is not None else (positive.max() if positive.size else 10.0)
        return LogNorm(lo, hi)
    lo = vmin if vmin is not None else (finite.min() if finite.size else 0.0)
    hi = vmax if vmax is not None else (finite.max() if finite.size else 1.0)
    if symmetric:
        bound = max(abs(lo), abs(hi)) or 1.0
        lo, hi = -bound, bound
    return Normalize(lo, hi)


@with_backend
@rank_zero
def plot_amr(
    cells,
    values=None,
    *,
    color: str | None = "level",
    fill: bool = False,
    outline_color: str | None = None,
    points=None,
    log: bool = False,
    symmetric: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap=None,
    linewidth: float = 0.6,
    s: float = 4,
    xlabel: str = "$x$",
    ylabel: str = "$y$",
    colorbar_label: str | None = None,
    title: str | None = None,
    ax=None,
    backend=None,
):
    """Plot the leaves of a refined mesh, or a field with one value per leaf.

    Without ``values`` the outlines are colored by refinement level, owning rank or particle
    count (``fill=True`` fills the leaves by it instead, which shows a domain decomposition at a
    glance). With ``values`` every leaf is filled with its value, exactly on the leaf (drawn on
    the rectilinear grid of all leaf edges, so neither interpolated nor resampled), and the
    outlines are drawn over it in one color.

    Parameters
    ----------
    cells : AMRCells, AMRDump or object
        The leaves (anything :func:`amr_cells` takes, e.g. ``(n, 4)`` boxes or a Dataset). An
        :class:`~plasma_plots.AMRDump` with a field name as ``values`` draws that field at the
        resolution of its points: every leaf block is cut into cells (see
        :meth:`AMRDump.sub_cells`), each with the mean of its four corner points.
    values : array, xarray.DataArray or str, optional
        One value per leaf, or the name of a variable of the leaves' Dataset, or of a field of an
        ``AMRDump``; a DataArray's ``label`` and ``units`` name the color bar. Default: the mesh
        only.
    color : {"level", "rank", "count"} or None, optional
        Without ``values``: what colors the outlines (or the leaves, with ``fill``); ``None``
        draws gray outlines. Default: ``"level"``.
    fill : bool, optional
        Without ``values``: fill the leaves by ``color`` and draw gray outlines. Default:
        ``False``.
    outline_color : str or None, optional
        The color of the outlines over filled leaves; ``"none"`` leaves them out. Default:
        white over a field, gray over a filled level, rank or count.
    points : array, optional
        ``(2, N)`` or ``(N, 2)`` particle positions, drawn as dots. Default: none.
    log : bool, optional
        A logarithmic color scale for ``values``. Default: ``False``.
    symmetric : bool, optional
        Center the colors of ``values`` on zero (a diverging map). Default: ``False``.
    vmin, vmax : float, optional
        The color limits of ``values``. Default: their range.
    cmap : str or matplotlib.colors.Colormap, optional
        The colormap. Default: the style's for values (``"RdBu_r"`` with ``symmetric``),
        viridis without its darkest fifth for levels and counts, categorical colors for ranks.
    linewidth : float, optional
        The width of the outlines in points. Default: 0.6.
    s : float, optional
        The size of the particle dots. Default: 4.
    xlabel, ylabel : str, optional
        The axis labels. Default: ``"$x$"`` and ``"$y$"``.
    colorbar_label : str, optional
        The color bar's label. Default: the label of ``values``, or what colors the leaves.
    title : str, optional
        The title. Default: the number of leaves and levels.
    ax : matplotlib.axes.Axes, optional
        The axes to draw into. Default: a new figure.
    backend : {"matplotlib", "plotly", "tikz"}, optional
        Draw with this backend; default: the one of :func:`plasma_plots.set_backend`.

    Returns
    -------
    PlotResult
        The figure and axes, with the leaves in ``data["cells"]`` and, for filled leaves, the
        grid they were drawn on in ``data["grid"]`` (``x_edges``, ``y_edges``, ``values``).

    Raises
    ------
    ValueError
        If ``color`` is unknown, the leaves lack the ranks or counts to color by, or the number
        of values differs from the number of leaves.

    See Also
    --------
    amr_cells : The leaves from boxes, a Dataset or a quadtree.
    animate_amr : A mesh that changes over time.
    amr_to_grid : A field on the leaves as a uniform DataArray.

    Examples
    --------
    >>> plot_amr(boxes)  # outlines by level
    >>> plot_amr(cells, color="rank", fill=True)
    >>> plot_amr(cells, density, log=True, points=positions)
    >>> # an AMRDump: points, not one value per leaf
    >>> plot_amr(run, "phi", outline_color="none")
    """
    import matplotlib.pyplot as plt

    from .plotting import PLOT_STYLE, PlotResult, _finish, _plot_style
    from .trees import _points

    if color is not None and color not in _KEYS:
        raise ValueError(f"color must be one of {_KEYS} or None, not {color!r}")
    cells, array, label = _cells_and_values(cells, values)
    with _plot_style():
        own = ax is None
        if own:
            fig, ax = plt.subplots(figsize=(6.4, 5.6))
        else:
            fig = ax.figure
        artists, data = [], {"cells": cells, "grid": None}
        mappable, ticks, bar_label = None, None, colorbar_label
        if array is not None or (fill and color is not None):
            if array is not None:
                norm = _value_norm(
                    array, log=log, symmetric=symmetric, vmin=vmin, vmax=vmax
                )
                colors = cmap or ("RdBu_r" if symmetric else PLOT_STYLE["image.cmap"])
                shown = array
                default_label, edge = label, "w"
            else:
                shown = _key_values(cells, color).astype(float)
                colors, norm, ticks = _key_map(color, shown, cmap)
                default_label = {
                    "level": "level",
                    "rank": "rank",
                    "count": "particles per leaf",
                }[color]
                edge = "0.35"
            xe, ye, grid = _on_edges(cells, shown)
            if log:
                grid = np.where(grid > 0, grid, np.nan)
            mesh = ax.pcolormesh(xe, ye, grid, cmap=colors, norm=norm, shading="flat")
            artists.append(mesh)
            data["grid"] = {"x_edges": xe, "y_edges": ye, "values": grid}
            mappable = mesh
            bar_label = default_label if colorbar_label is None else colorbar_label
            edge = edge if outline_color is None else outline_color
            if edge != "none":
                artists.append(
                    draw_cells(
                        ax, cells, color=edge, linewidth=0.6 * linewidth, alpha=0.7
                    )
                )
        else:
            outlines = draw_cells(
                ax,
                cells,
                color="0.6" if color is None else color,
                linewidth=linewidth,
                cmap=cmap,
            )
            artists.append(outlines)
            if color is not None:
                mappable = outlines
                if color != "count":
                    _, _, ticks = _key_map(color, _key_values(cells, color))
                bar_label = (
                    {"level": "level", "rank": "rank", "count": "particles per leaf"}[
                        color
                    ]
                    if colorbar_label is None
                    else colorbar_label
                )
        if mappable is not None:
            bar = fig.colorbar(
                mappable, ax=ax, label=bar_label, fraction=0.046, pad=0.04
            )
            if ticks is not None:
                bar.set_ticks(ticks)
        if points is not None:
            xy = _points(points)
            artists.append(
                ax.scatter(xy[:, 0], xy[:, 1], s=s, c="0.15", lw=0, zorder=4)
            )
        x_min, x_max, y_min, y_max = cells.extent
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect("equal")
        depth = int(cells.levels.max() - cells.levels.min()) + 1
        heading = f"{len(cells)} leaves, {depth} level{'s' * (depth != 1)}"
        ax.set(xlabel=xlabel, ylabel=ylabel, title=heading if title is None else title)
        ax.grid(False)
        _finish(fig, tight=own)
    return PlotResult(fig, ax, artists, data=data)


def _frames(values, name: str, count: int | None = None) -> list:
    if values is None:
        return []
    if isinstance(values, (xr.Dataset, AMRCells)):
        raise ValueError(f"{name} needs one entry per frame")
    if isinstance(values, np.ndarray) and values.dtype != object:
        frames = list(values)
    elif isinstance(values, Sequence) and not isinstance(values, str):
        frames = list(values)
    else:
        raise ValueError(f"{name} needs one entry per frame")
    if count is not None and len(frames) != count:
        raise ValueError(f"{len(frames)} frames of {name} for {count} meshes")
    return frames


@with_backend
@rank_zero
def animate_amr(
    meshes,
    values=None,
    *,
    times=None,
    sweep: str = "t",
    color: str | None = "level",
    fill: bool = False,
    outline_color: str | None = None,
    points=None,
    log: bool = False,
    symmetric: bool = False,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap=None,
    linewidth: float = 0.6,
    s: float = 4,
    xlabel: str = "$x$",
    ylabel: str = "$y$",
    colorbar_label: str | None = None,
    title: str | None = None,
    interval: int = 200,
    max_frames: int | None = None,
    backend=None,
):
    """Animate a refined mesh over time: its leaves, or a field on them, frame by frame.

    Every frame is drawn as :func:`plot_amr` draws one mesh, on color scales fixed over the
    animation, so the refinement can be watched following a drifting blob, a sheath or a
    spoke, and a field moving with it.

    Parameters
    ----------
    meshes : sequence
        One set of leaves per frame (anything :func:`amr_cells` takes); the number of leaves
        may change between frames.
    values : sequence, optional
        One array of values per frame, one value per leaf of that frame's mesh (or the name of
        a variable of every frame's Dataset). Default: the meshes only.
    times : sequence of float, optional
        The time (or other sweep value) of each frame, for the titles and the slider of the
        Plotly version. Default: the frame numbers.
    sweep : str, optional
        The name of the sweep, e.g. ``"t"`` or ``"step"``. Default: ``"t"``.
    color : {"level", "rank", "count"} or None, optional
        Without ``values``: what colors the outlines (or the leaves, with ``fill``). Default:
        ``"level"``.
    fill : bool, optional
        Without ``values``: fill the leaves by ``color``. Default: ``False``.
    outline_color : str or None, optional
        The color of the outlines over filled leaves; ``"none"`` leaves them out. Default:
        white over a field, gray over a filled level, rank or count.
    points : sequence of array, optional
        One ``(2, N)`` or ``(N, 2)`` array of particle positions per frame. Default: none.
    log : bool, optional
        A logarithmic color scale for ``values``. Default: ``False``.
    symmetric : bool, optional
        Center the colors of ``values`` on zero. Default: ``False``.
    vmin, vmax : float, optional
        The color limits of ``values``. Default: their range over every frame.
    cmap : str or matplotlib.colors.Colormap, optional
        The colormap (see :func:`plot_amr`).
    linewidth : float, optional
        The width of the outlines in points. Default: 0.6.
    s : float, optional
        The size of the particle dots. Default: 4.
    xlabel, ylabel : str, optional
        The axis labels. Default: ``"$x$"`` and ``"$y$"``.
    colorbar_label : str, optional
        The color bar's label. Default: the label of the first frame's values, or what colors
        the leaves.
    title : str, optional
        A format string for each frame's title, with the fields ``sweep``, ``time``, ``leaves``
        and ``levels``. Default: ``"{sweep} = {time}: {leaves} leaves"``.
    interval : int, optional
        The delay between frames, in milliseconds. Default: 200.
    max_frames : int, optional
        Keep at most this many frames, evenly spaced (the first and last included). Default:
        all.
    backend : {"matplotlib", "plotly", "tikz"}, optional
        Draw with this backend; default: the one of :func:`plasma_plots.set_backend`. With Plotly
        the result is a figure with one frame per time and a slider.

    Returns
    -------
    matplotlib.animation.FuncAnimation or PlotResult
        The animation (retain it, e.g. in a variable, or it stops), or with Plotly the converted
        figure.

    Raises
    ------
    ValueError
        If ``color`` is unknown, there are no meshes, or the frame counts differ.

    See Also
    --------
    plot_amr : One mesh.

    Examples
    --------
    >>> animate_amr(meshes, times=t)  # outlines by level
    >>> animate_amr(meshes, densities, times=t, log=True, backend="plotly")
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.cm import ScalarMappable

    from .plotting import (
        PLOT_STYLE,
        _detach_figure,
        _finish,
        _label_frames,
        _plot_style,
        _thin,
    )
    from .trees import _points

    if color is not None and color not in _KEYS:
        raise ValueError(f"color must be one of {_KEYS} or None, not {color!r}")
    mesh_list = _frames(meshes, "meshes")
    if not mesh_list:
        raise ValueError("give at least one mesh")
    count = len(mesh_list)
    value_list = (
        [values] * count
        if isinstance(values, str)
        else _frames(values, "values", count)
    )
    point_list = _frames(points, "points", count)
    labels = (
        np.arange(count, dtype=float)
        if times is None
        else np.asarray(_host(times), dtype=float).ravel()
    )
    if labels.size != count:
        raise ValueError(f"{labels.size} times for {count} frames")
    frames = list(_thin(list(range(count)), max_frames))
    parts = {
        i: _cells_and_values(mesh_list[i], value_list[i] if value_list else None)
        for i in frames
    }
    filled = bool(value_list) or (fill and color is not None)
    if value_list:
        pooled = np.concatenate([parts[i][1] for i in frames])
        norm = _value_norm(pooled, log=log, symmetric=symmetric, vmin=vmin, vmax=vmax)
        colors = cmap or ("RdBu_r" if symmetric else PLOT_STYLE["image.cmap"])
        ticks, bar_label, edge = None, parts[frames[0]][2], "w"
    elif color is not None:
        pooled = np.concatenate([_key_values(parts[i][0], color) for i in frames])
        colors, norm, ticks = _key_map(color, pooled, cmap)
        bar_label = {"level": "level", "rank": "rank", "count": "particles per leaf"}[
            color
        ]
        edge = "0.35"
    else:
        colors = norm = ticks = None
        bar_label, edge = "", "0.6"
    bar_label = bar_label if colorbar_label is None else colorbar_label
    edge = edge if outline_color is None or not filled else outline_color
    extents = np.array([parts[i][0].extent for i in frames])
    heading = "{sweep} = {time}: {leaves} leaves" if title is None else title
    with _plot_style():
        fig, ax = plt.subplots(figsize=(6.4, 5.6))
        if norm is not None:
            bar = fig.colorbar(
                ScalarMappable(norm, colors),
                ax=ax,
                label=bar_label,
                fraction=0.046,
                pad=0.04,
            )
            if ticks is not None:
                bar.set_ticks(ticks)
        ax.set_xlim(extents[:, 0].min(), extents[:, 1].max())
        ax.set_ylim(extents[:, 2].min(), extents[:, 3].max())
        ax.set_aspect("equal")
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(False)
        _finish(fig)
    drawn: list = []

    def update(i):
        while drawn:
            drawn.pop().remove()
        cells, array, _ = parts[i]
        with _plot_style():
            if filled:
                shown = array if value_list else _key_values(cells, color).astype(float)
                xe, ye, grid = _on_edges(cells, shown)
                if log and value_list:
                    grid = np.where(grid > 0, grid, np.nan)
                drawn.append(
                    ax.pcolormesh(xe, ye, grid, cmap=colors, norm=norm, shading="flat")
                )
                if edge != "none":
                    drawn.append(
                        draw_cells(
                            ax, cells, color=edge, linewidth=0.6 * linewidth, alpha=0.7
                        )
                    )
            else:
                outlines = draw_cells(
                    ax,
                    cells,
                    color=edge if color is None else "0.6",
                    linewidth=linewidth,
                )
                if color is not None:
                    outlines.set_array(_key_values(cells, color).astype(float))
                    outlines.set_cmap(colors)
                    outlines.set_norm(norm)
                drawn.append(outlines)
            if point_list:
                xy = _points(point_list[i])
                drawn.append(
                    ax.scatter(xy[:, 0], xy[:, 1], s=s, c="0.15", lw=0, zorder=4)
                )
            depth = int(cells.levels.max() - cells.levels.min()) + 1
            ax.set_title(
                heading.format(
                    sweep=sweep,
                    time=f"{labels[i]:.4g}",
                    leaves=len(cells),
                    levels=depth,
                )
            )
        return tuple(drawn)

    update(frames[0])
    animation = FuncAnimation(fig, update, frames=frames, interval=interval, blit=False)
    _label_frames(animation, sweep, labels[frames])
    _detach_figure(fig)
    return animation
