"""Mapped domains and refined meshes in physical space: ``plasma_plots.mapped_domains``.

:func:`plot_mapped_domain` draws the domain of a coordinate map before there is any mesh, or the
real cells of a mesh on it, with its refined patches and optionally one of its fields. A 2-D
domain is a Matplotlib figure (Plotly or TikZ with ``backend=``), a 3-D one a Plotly surface to
rotate, a torus with a sector cut away.

The objects come from `patchwork <https://github.com/max-models/patchwork>`_, which is not
imported: a map is anything with ``ndim``, ``bounds`` and ``physical(logical)``, a mesh anything
with ``patches`` and ``to_xarray(patch=...)``, and the datasets of the patches, with the positions
of the nodes, can be given themselves.

Examples
--------
>>> from patchwork import AMRHierarchy, TokamakMap
>>> plot_mapped_domain(TokamakMap(3)).show()
>>> plot_mapped_domain(mesh, "phi", cmap="RdBu_r").save("phi.html")
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import xarray as xr

from .mpi import SkippedPlot, is_plotting_rank, mpi_rank
from .plotly_backend import with_backend

#: The names of the logical axes of a dataset, the first set with node positions counts.
_AXES = (("xi", "eta", "zeta"), ("r", "z"), ("x", "y", "z"))

#: More triangles than this are slow to rotate in a browser.
_MANY_TRIANGLES = 500_000


@dataclass
class _Block:
    """The cells of one patch, or of a whole map."""

    level: int
    nodes: list[np.ndarray]  # the logical positions of the nodes, per axis
    points: np.ndarray  # their physical positions, (n0 + 1, n1 + 1, ..., ndim)
    visible: np.ndarray  # per cell
    lines: list[np.ndarray]  # the indices of the nodes with a grid line, per axis
    values: np.ndarray | None = None  # per cell

    @property
    def centres(self):
        return [0.5 * (n[1:] + n[:-1]) for n in self.nodes]


def _is_map(obj) -> bool:
    return hasattr(obj, "physical") and hasattr(obj, "bounds")


def _is_mesh(obj) -> bool:
    return hasattr(obj, "patches") and hasattr(obj, "to_xarray")


def is_mapped_domain(obj) -> bool:
    """Whether :func:`plot_mapped_domain` draws ``obj``.

    Parameters
    ----------
    obj : object
        Anything.

    Returns
    -------
    bool
        ``True`` for a coordinate map, a mesh, and datasets of patches.

    Examples
    --------
    >>> is_mapped_domain("tokamak")
    False
    """
    if isinstance(obj, xr.Dataset):
        return True
    if isinstance(obj, (list, tuple)):
        return bool(obj) and all(isinstance(item, xr.Dataset) for item in obj)
    return _is_map(obj) or _is_mesh(obj)


def _coincide(first, last, span) -> bool:
    """Whether the points of two end planes are the same set (the axis closes there)."""
    first, last = first.reshape(-1, first.shape[-1]), last.reshape(-1, last.shape[-1])
    some = first[:: max(1, len(first) // 64)]
    distance = np.linalg.norm(some[:, None] - last[None], axis=-1).min(axis=1)
    return bool(np.all(distance < 1e-6 * span))


def _physical(mapping, nodes) -> np.ndarray:
    mesh = np.meshgrid(*nodes, indexing="ij")
    values = mapping.physical(tuple(mesh))
    return np.stack(
        [np.broadcast_to(np.asarray(v, float), mesh[0].shape) for v in values], axis=-1
    )


def _span(points) -> float:
    flat = points.reshape(-1, points.shape[-1])
    return float(np.max(np.nanmax(flat, axis=0) - np.nanmin(flat, axis=0)))


def _map_block(mapping, cells) -> _Block:
    """A map sampled finely enough for smooth curves, with fewer grid lines."""
    ndim = mapping.ndim
    bounds = mapping.bounds or ((0.0, 1.0),) * ndim
    kinks = getattr(mapping, "kinks", ()) or ((),) * ndim
    coarse = _physical(mapping, [np.linspace(lo, hi, 9) for lo, hi in bounds])
    if cells is None:
        cells = [
            48
            if _coincide(coarse.take(0, a), coarse.take(-1, a), _span(coarse))
            else 16
            for a in range(ndim)
        ]
    elif np.ndim(cells) == 0:
        cells = [int(cells)] * ndim
    if len(cells) != ndim or min(cells) < 1:
        raise ValueError(f"cells is a positive number, or {ndim} of them; got {cells}")
    refine = 4 if ndim == 2 else 2
    nodes, lines = [], []
    for (lo, hi), n, kink in zip(bounds, cells, kinks):
        faces = np.linspace(lo, hi, n + 1)
        # the map bends at a kink, which is a cell face of every mesh on it
        new = [k for k in kink if np.min(np.abs(faces - k)) > 1e-9 * (hi - lo)]
        faces = np.sort(np.concatenate([faces, new]))
        steps = np.arange(refine) / refine
        inner = (faces[:-1, None] + np.diff(faces)[:, None] * steps).ravel()
        nodes.append(np.append(inner, hi))
        lines.append(np.arange(0, len(inner) + 1, refine))
    shape = tuple(len(n) - 1 for n in nodes)
    return _Block(0, nodes, _physical(mapping, nodes), np.ones(shape, bool), lines)


def _axes_of(ds) -> list[str]:
    for names in _AXES:
        axes = [name for name in names if f"{name}_node" in ds.dims]
        if axes and axes[0] == names[0]:
            return axes
    raise ValueError(
        "the dataset has no node positions (x_node, y_node, ...): the cells have no corners"
    )


def _cell_values(da, axes, component) -> np.ndarray:
    """A field per cell: the mean of its values at the nodes, faces or edges around it."""
    along = [f"{a}_node" if f"{a}_node" in da.dims else a for a in axes]
    missing = [dim for dim in along if dim not in da.dims]
    if missing:
        raise ValueError(f"{da.name!r} has no dimension {missing[0]!r}")
    extra = [dim for dim in da.dims if dim not in along]
    if len(extra) > 1:
        raise ValueError(f"select one entry of the dimensions {extra} of {da.name!r}")
    if extra:
        if component is None and da.sizes[extra[0]] > 1:
            raise ValueError(
                f"{da.name!r} has {da.sizes[extra[0]]} components: choose one with component="
            )
        da = da.isel({extra[0]: component or 0})
    elif component is not None:
        raise ValueError(f"{da.name!r} is a scalar: it has no component {component}")
    values = np.asarray(da.transpose(*along).values, dtype=float)
    for axis, dim in enumerate(along):
        if dim.endswith("_node"):
            n = values.shape[axis]
            values = 0.5 * (
                values.take(range(1, n), axis) + values.take(range(n - 1), axis)
            )
    return values


def _dataset_block(ds, field, component) -> _Block:
    axes = _axes_of(ds)
    nodes = [np.asarray(ds[f"{a}_node"].values, float) for a in axes]
    if axes[0] == "xi":
        dims = [f"{a}_node" for a in axes]
        points = np.stack(
            [ds[f"{x}_node"].transpose(*dims).values for x in "xyz"[: len(axes)]],
            axis=-1,
        )
    else:
        points = np.stack(np.meshgrid(*nodes, indexing="ij"), axis=-1)
    values = None
    if field is not None:
        if field not in ds:
            raise ValueError(f"there is no field {field!r}, only {list(ds.data_vars)}")
        values = _cell_values(ds[field], axes, component)
    shape = tuple(len(n) - 1 for n in nodes)
    return _Block(
        int(ds.attrs.get("level", 0)),
        nodes,
        np.asarray(points, float),
        np.ones(shape, bool),
        [np.arange(n + 1) for n in shape],
        values,
    )


def _patch_datasets(domain, field):
    """The datasets of the patches, ``None`` on the ranks of a mesh that do not draw."""
    if isinstance(domain, xr.Dataset):
        return [domain]
    if isinstance(domain, (list, tuple)):
        return list(domain)
    fields = [] if field is None else [field]
    # collective: every rank of the mesh takes part, its rank 0 gets the values
    found = [domain.to_xarray(patch=p, fields=fields, root=0) for p in domain.patches]
    return None if any(ds is None for ds in found) else found


class _Cells:
    """The cells of all blocks: which are seen, and which of their faces are outside."""

    def _closes(self, axis) -> bool:
        width = self.upper[axis] - self.lower[axis]
        ends = [
            np.concatenate(
                [
                    b.points.take(index, axis).reshape(-1, self.ndim)
                    for b in self.coarsest
                    if abs(b.nodes[axis][index] - end[axis]) < 1e-9 * width
                ]
                or [np.full((1, self.ndim), np.inf)]
            )
            for index, end in ((0, self.lower), (-1, self.upper))
        ]
        return _coincide(*ends, self.span)

    @staticmethod
    def _inside(coarse, fine):
        """The cells of ``coarse`` whose centre is in ``fine``, as slices."""
        return tuple(
            slice(*np.searchsorted(centres, (nodes[0], nodes[-1])))
            for centres, nodes in zip(coarse.centres, fine.nodes)
        )

    def __init__(self, blocks):
        self.blocks = sorted(blocks, key=lambda b: b.level)
        self.ndim = len(blocks[0].nodes)
        self.span = max(_span(b.points) for b in blocks)
        self.lower = [min(b.nodes[a][0] for b in blocks) for a in range(self.ndim)]
        self.upper = [max(b.nodes[a][-1] for b in blocks) for a in range(self.ndim)]
        self.coarsest = [b for b in blocks if b.level == self.blocks[0].level]
        self.closed = [self._closes(a) for a in range(self.ndim)]
        for coarse in self.blocks:
            for fine in self.blocks:
                if fine.level > coarse.level:
                    coarse.visible[self._inside(coarse, fine)] = False

    def cut(self, box):
        """Hide the cells in a logical box, its sides moved to faces of the coarsest cells."""
        sides = {}
        for axis, (lo, hi) in box.items():
            faces = np.unique(np.concatenate([b.nodes[axis] for b in self.coarsest]))
            sides[axis] = [faces[np.argmin(np.abs(faces - end))] for end in (lo, hi)]
        gone = []
        for block in self.blocks:
            away = [
                (c > sides[a][0]) & (c < sides[a][1]) if a in sides else c == c
                for a, c in enumerate(block.centres)
            ]
            hidden = np.logical_and.reduce(np.meshgrid(*away, indexing="ij"))
            corner = block.points[(slice(-1),) * self.ndim]
            gone.append(corner[hidden & block.visible])
            block.visible &= ~hidden
            for a, (lo, hi) in sides.items():
                # a line along the edge of the cut
                at = np.flatnonzero(np.isin(block.nodes[a], (lo, hi)))
                block.lines[a] = np.union1d(block.lines[a], at)
        if not any(b.visible.any() for b in self.blocks):
            raise ValueError("the cut leaves nothing of the domain")
        return np.concatenate(gone)

    def thin(self, most):
        """Keep at most about ``most`` grid lines along every axis of a level."""
        for block in self.blocks:
            for a, nodes in enumerate(block.nodes):
                cells = (self.upper[a] - self.lower[a]) / np.mean(np.diff(nodes))
                step = int(np.ceil(cells / most - 1e-6))
                if step > 1:
                    kept = np.arange(0, len(nodes), step)
                    block.lines[a] = np.union1d(kept, [len(nodes) - 1])

    def _seen_at(self, points):
        """Whether a cell that is drawn holds each logical point, ``(n, ndim)``."""
        seen = np.zeros(len(points), bool)
        for block in self.blocks:
            low = [n[0] for n in block.nodes]
            high = [n[-1] for n in block.nodes]
            here = np.flatnonzero(np.all((points > low) & (points < high), axis=1))
            if len(here):
                index = tuple(
                    np.searchsorted(n, points[here, a], side="right") - 1
                    for a, n in enumerate(block.nodes)
                )
                seen[here] |= block.visible[index]
        return seen

    def outside(self, axis, side):
        """The cells of each block whose face on this side of ``axis`` is seen, as indices."""
        candidates, probes = [], []
        for block in self.blocks:
            padded = np.pad(
                block.visible, [(int(a == axis),) * 2 for a in range(self.ndim)]
            )
            n = block.visible.shape[axis]
            shifted = padded.take(range(2, n + 2) if side else range(n), axis)
            cells = np.argwhere(block.visible & ~shifted)
            centres = block.centres
            probe = np.stack(
                [centres[a][cells[:, a]] for a in range(self.ndim)], axis=1
            )
            face = block.nodes[axis][cells[:, axis] + side]
            width = np.diff(block.nodes[axis])[cells[:, axis]]
            probe[:, axis] = face + (1e-3 if side else -1e-3) * width
            candidates.append(cells)
            probes.append(probe)
        points = np.concatenate(probes)
        if self.closed[axis]:
            lo, hi = self.lower[axis], self.upper[axis]
            points[:, axis] = lo + np.mod(points[:, axis] - lo, hi - lo)
        seen = np.split(
            self._seen_at(points), np.cumsum([len(c) for c in candidates])[:-1]
        )
        return [cells[~s] for cells, s in zip(candidates, seen)]


def _runs(points, drawn):
    """The pieces of a polyline whose segments are drawn, without those of no length."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], drawn.astype(int), [0]])))
    return [points[a : b + 1] for a, b in zip(edges[::2], edges[1::2])]


def _grid_lines_2d(block, span):
    """The grid lines of the visible cells of a 2-D block."""
    pieces = []
    for axis in (0, 1):
        points = np.moveaxis(block.points, axis, 0)
        visible = np.pad(np.moveaxis(block.visible, axis, 0), ((1, 1), (0, 0)))
        for j in block.lines[axis]:
            pieces += _runs(points[j], visible[j] | visible[j + 1])
    return [p for p in pieces if np.ptp(p, axis=0).max() > 1e-9 * span]


def _outline_2d(block, cells, axis, side):
    """The outer faces ``cells`` of a 2-D block, joined to curves."""
    points = np.moveaxis(block.points, axis, 0)
    pieces = []
    for j in np.unique(cells[:, axis]):
        drawn = np.zeros(block.visible.shape[1 - axis], bool)
        drawn[cells[cells[:, axis] == j, 1 - axis]] = True
        pieces += _runs(points[j + side], drawn)
    return pieces


def _tint(color, amount=0.7):
    from matplotlib.colors import to_rgb

    return tuple(amount + (1.0 - amount) * np.array(to_rgb(color)))


def _level_colors(levels):
    from matplotlib import rcParams

    cycle = [c["color"] for c in rcParams["axes.prop_cycle"]]
    return {level: cycle[level % len(cycle)] for level in levels}


def _draw_2d(cells, *, ax, cmap, clim, label, grid, names, title):
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import ListedColormap
    from matplotlib.lines import Line2D

    from .plotting import PlotResult, _plot_style

    with _plot_style():
        own = ax is None
        fig, ax = plt.subplots() if own else (ax.figure, ax)
        levels = sorted({b.level for b in cells.blocks})
        colors = _level_colors(levels)
        artists, filled = [], None
        for block in cells.blocks:
            x, y = np.moveaxis(block.points, -1, 0)
            if block.values is None:
                shown = np.ma.masked_array(
                    np.zeros(block.visible.shape), ~block.visible
                )
                tint = ListedColormap([_tint(colors[block.level])])
                artists.append(ax.pcolormesh(x, y, shown, cmap=tint, vmin=0, vmax=1))
            else:
                shown = np.ma.masked_array(block.values, ~block.visible)
                filled = ax.pcolormesh(
                    x, y, shown, cmap=cmap, vmin=clim[0], vmax=clim[1]
                )
                artists.append(filled)
            if grid:
                color = "0.35" if block.values is not None else colors[block.level]
                lines = _grid_lines_2d(block, cells.span)
                artists.append(LineCollection(lines, colors=color, linewidths=0.4))
                ax.add_collection(artists[-1])
        outline = []
        for axis in (0, 1):
            for side in (0, 1):
                for block, faces in zip(cells.blocks, cells.outside(axis, side)):
                    outline += _outline_2d(block, faces, axis, side)
        outline = [p for p in outline if np.ptp(p, axis=0).max() > 1e-9 * cells.span]
        artists.append(LineCollection(outline, colors="black", linewidths=1.4))
        ax.add_collection(artists[-1])
        for block in cells.blocks if len(levels) > 1 else ():
            if block.level == levels[0]:
                continue
            p = block.points
            border = [p[0], p[-1], p[:, 0], p[:, -1]]
            artists.append(
                LineCollection(border, colors=colors[block.level], linewidths=1.2)
            )
            ax.add_collection(artists[-1])
        if filled is not None:
            fig.colorbar(filled, ax=ax, label=label)
        elif len(levels) > 1:
            handles = [
                Line2D([], [], color=colors[n], lw=2, label=f"level {n}")
                for n in levels
            ]
            ax.legend(
                handles=handles, loc="upper left", bbox_to_anchor=(1, 1), frameon=False
            )
        ax.set_aspect("equal")
        ax.use_sticky_edges = False
        ax.margins(0.03)
        ax.autoscale_view()
        ax.set(xlabel=names[0], ylabel=names[1])
        if title:
            ax.set_title(title)
    return PlotResult(fig, ax, artists)


def _quads(block, faces, axis, side):
    """The node indices of the corners of faces, ``(n, 4)``, in order around each."""
    shape = block.points.shape[:-1]
    b, c = (a for a in range(3) if a != axis)
    corners = []
    for db, dc in ((0, 0), (1, 0), (1, 1), (0, 1)):
        index = faces.copy()
        index[:, axis] += side
        index[:, b] += db
        index[:, c] += dc
        corners.append(np.ravel_multi_index(tuple(index.T), shape))
    return np.stack(corners, axis=1)


def _outward(block, faces, corners):
    """The unit normals of faces with these corners, away from their cells."""
    a, b, c, d = corners
    normals = np.cross(c - a, d - b)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    middle = sum(
        block.points[tuple((faces + np.array(step)).T)] for step in np.ndindex(2, 2, 2)
    )
    out = np.einsum("ij,ij->i", normals, (a + b + c + d) / 4 - middle / 8)
    return normals * np.where(out < 0, -1.0, 1.0)[:, None]


def _edges_on_lines(block, quads, axis, normals, height):
    """The ends of the edges that lie on a grid line, once each, ``(n, 2, 3)``.

    They are lifted by ``height`` off the surface, which would hide parts of them.
    """
    flat = block.points.reshape(-1, 3)
    shape = block.points.shape[:-1]
    b, c = (a for a in range(3) if a != axis)
    kept = []
    # the sides 0-1 and 3-2 have one index of c, the sides 1-2 and 0-3 one of b
    for pair, constant in (((0, 1), c), ((3, 2), c), ((1, 2), b), ((0, 3), b)):
        edges = np.sort(quads[:, pair], axis=1)
        index = np.unravel_index(edges[:, 0], shape)[constant]
        on = np.isin(index, block.lines[constant])
        edges, first = np.unique(edges[on], axis=0, return_index=True)
        kept.append(flat[edges] + height * normals[on][first][:, None])
    return np.concatenate(kept)


def _draw_3d(cells, *, cmap, clim, label, grid, names, title, gone):
    from matplotlib import colormaps, rcParams

    from .plotly_backend import _colorscale, _plotly, _rgba, plotly_text
    from .plotting import PlotResult

    go = _plotly()
    levels = sorted({b.level for b in cells.blocks})
    colors = _level_colors(levels)
    traces, triangles, named = [], 0, set()
    segments = {level: [] for level in levels}
    for axis in range(3):
        for side in (0, 1):
            for block, faces in zip(cells.blocks, cells.outside(axis, side)):
                flat = block.points.reshape(-1, 3)
                quads = _quads(block, faces, axis, side)
                # a face at a polar axis has no area
                a, b, c, d = (flat[quads[:, k]] for k in range(4))
                area = np.linalg.norm(np.cross(c - a, d - b), axis=1)
                keep = area > 1e-12 * cells.span**2
                faces, quads = faces[keep], quads[keep]
                if not len(quads):
                    continue
                used, place = np.unique(quads, return_inverse=True)
                i, j, k, m = place.reshape(-1, 4).T
                x, y, z = flat[used].T.astype(np.float32)
                triangles += 2 * len(quads)
                mesh = {
                    "x": x,
                    "y": y,
                    "z": z,
                    "i": np.concatenate([i, i]),
                    "j": np.concatenate([j, k]),
                    "k": np.concatenate([k, m]),
                    "lighting": {"ambient": 0.8, "diffuse": 0.35, "specular": 0.03},
                }
                if block.values is None:
                    mesh.update(
                        color=_rgba(_tint(colors[block.level], 0.55)),
                        hoverinfo="skip",
                        name=f"level {block.level}",
                        legendgroup=str(block.level),
                        showlegend=len(levels) > 1 and block.level not in named,
                    )
                    named.add(block.level)
                else:
                    value = block.values[tuple(faces.T)].astype(np.float32)
                    mesh.update(
                        intensity=np.concatenate([value, value]),
                        intensitymode="cell",
                        coloraxis="coloraxis",
                        hovertemplate="%{intensity:.4g}<extra></extra>",
                    )
                traces.append(go.Mesh3d(**mesh))
                if grid:
                    corners = [flat[quads[:, n]] for n in range(4)]
                    normals = _outward(block, faces, corners)
                    ends = _edges_on_lines(
                        block, quads, axis, normals, 3e-3 * cells.span
                    )
                    gap = np.full((len(ends), 1, 3), np.nan)
                    lines = np.concatenate([ends, gap], axis=1)
                    segments[block.level].append(lines.reshape(-1, 3))
    for level, pieces in segments.items():
        if pieces:
            x, y, z = np.concatenate(pieces).T.astype(np.float32)
            line = {"color": "rgba(40,40,40,0.75)", "width": 1.5}
            traces.append(
                go.Scatter3d(
                    x=x,
                    y=y,
                    z=z,
                    mode="lines",
                    line=line,
                    hoverinfo="skip",
                    showlegend=False,
                    legendgroup=str(level),
                )
            )
    if triangles > _MANY_TRIANGLES:
        warnings.warn(
            f"the surface has {triangles} triangles, which a browser rotates slowly: write a "
            "large mesh with plasma_data.write_vtk and open it in ParaView",
            stacklevel=4,
        )
    # look into the cut
    eye = np.array([1.1, -1.5, 0.95])
    if gone is not None and len(gone):
        points = np.concatenate([b.points.reshape(-1, 3) for b in cells.blocks])
        middle = 0.5 * (points.min(axis=0) + points.max(axis=0))
        towards = (gone.mean(axis=0) - middle)[:2]
        length = np.linalg.norm(towards)
        if length > 1e-3 * cells.span:
            eye[:2] = 1.75 * towards / length
    axes = {
        f"{a}axis": {
            "title": {"text": plotly_text(name)},
            "showbackground": False,
            "gridcolor": "rgba(128,128,128,0.25)",
        }
        for a, name in zip("xyz", names)
    }
    layout = {
        "scene": {
            "aspectmode": "data",
            "camera": {"eye": dict(zip("xyz", map(float, eye)))},
            **axes,
        },
        "margin": {"l": 0, "r": 0, "t": 40 if title else 0, "b": 0},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "height": 600,
    }
    if clim is not None:
        layout["coloraxis"] = {
            "colorscale": _colorscale(colormaps[cmap or rcParams["image.cmap"]]),
            "cmin": clim[0],
            "cmax": clim[1],
            "colorbar": {
                "title": {"text": plotly_text(label), "side": "right"},
                "thickness": 14,
            },
        }
    if title:
        layout["title"] = {"text": plotly_text(title)}
    figure = go.Figure(traces, layout)
    return PlotResult(figure, None, list(figure.data))


def _with_units(name, attrs) -> str:
    return f"{name} [{attrs['units']}]" if attrs.get("units") else name


def _cut_box(cut, cells, axes):
    """The logical box to leave out, by axis number."""
    if cut is None:
        return {}
    if isinstance(cut, str):
        if cut != "auto":
            raise ValueError(f"cut is 'auto', None or a dict of axes; got {cut!r}")
        if cells.ndim < 3 or not cells.closed[2]:
            return {}
        lo, hi = cells.lower[2], cells.upper[2]
        return {2: (lo + 0.75 * (hi - lo), hi)}
    unknown = [name for name in cut if name not in axes]
    if unknown:
        raise ValueError(f"the domain has the axes {axes}, not {unknown[0]!r}")
    return {axes.index(name): ends for name, ends in cut.items()}


@with_backend
def plot_mapped_domain(
    domain,
    field: str | None = None,
    *,
    component: int | None = None,
    cells=None,
    grid: bool | int = 128,
    cut="auto",
    cmap=None,
    clim=None,
    title: str | None = None,
    ax=None,
    backend=None,
):
    """Draw a mapped domain or a refined mesh where it is in space.

    A coordinate map is drawn as its domain with some lines of constant logical coordinates, a
    mesh as its cells: every level in a color of its own, or colored by a field, without the
    coarse cells below a finer patch. Thick black lines are the boundary of the domain; the seam
    of a periodic axis is none.

    Parameters
    ----------
    domain : map, mesh, xarray.Dataset or list of xarray.Dataset
        A coordinate map (``ndim``, ``bounds``, ``physical(logical)``), a mesh (``patches`` and
        ``to_xarray(patch=...)``), or the datasets of patches with the positions of their nodes.
    field : str, optional
        The field of the mesh that colors the cells; a field on nodes, faces or edges as its mean
        over each cell. Default: the levels.
    component : int, optional
        The component of a vector field.
    cells : int or sequence of int, optional
        For a map: the cells between the lines drawn, for all axes or for each. Default: 48 along
        an axis that closes, 16 along the others.
    grid : bool or int, optional
        Draw the grid lines, at most about this many along an axis; ``True`` for all of them.
        Default: 128.
    cut : "auto", dict or None, optional
        What is left out to see the inside: ranges of logical coordinates by axis, such as
        ``{"zeta": (0.0, 1.5)}``, moved to the nearest cell faces of the coarsest level; with
        several axes the box they span. ``"auto"`` takes the last quarter of a third axis that
        closes, a torus, and nothing else. Default: ``"auto"``.
    cmap : str or Colormap, optional
        The color map of the field. Default: Matplotlib's.
    clim : (float, float), optional
        The color limits. Default: the range of the cells drawn.
    title : str, optional
        The title. Default: none.
    ax : matplotlib.axes.Axes, optional
        Draw a 2-D domain into this axes. Default: a new figure.
    backend : {"matplotlib", "plotly", "tikz"}, optional
        For a 2-D domain (see :func:`~plasma_plots.plotly_backend.set_backend`). A 3-D domain is
        always a Plotly figure. Default: Matplotlib.

    Returns
    -------
    PlotResult
        The figure: ``.show()``, ``.save("domain.html")``.

    Raises
    ------
    ValueError
        If the domain is not 2-D or 3-D, a dataset has no node positions, or the field, its
        component or the cut does not exist.

    See Also
    --------
    plasma_plots.geometry.show : Draws any geometry with the view that fits it.

    Examples
    --------
    >>> plot_mapped_domain(TokamakMap(3)).show()
    >>> plot_mapped_domain(
    ...     mesh, "phi", cmap="RdBu_r", cut={"zeta": (0.0, 1.6)}
    ... ).show()
    """
    names = list("xyz")
    if _is_map(domain):
        if field is not None:
            raise ValueError("a map has no fields: give the mesh, or its datasets")
        if domain.ndim not in (2, 3):
            raise ValueError(f"the domain is {domain.ndim}-D; it can be 2-D or 3-D")
        if not is_plotting_rank():
            return SkippedPlot("plot_mapped_domain", mpi_rank())
        blocks, axes, label = [_map_block(domain, cells)], list(_AXES[0]), ""
    else:
        if not is_mapped_domain(domain):
            raise TypeError(f"a {type(domain).__name__} is no map, mesh or dataset")
        if cells is not None:
            raise ValueError("a mesh has its own cells; thin its lines with grid=")
        found = _patch_datasets(domain, field)
        if found is None or not is_plotting_rank():
            return SkippedPlot("plot_mapped_domain", mpi_rank())
        axes = _axes_of(found[0])
        if len(axes) not in (2, 3):
            raise ValueError(f"the mesh is {len(axes)}-D; it can be 2-D or 3-D")
        blocks = [_dataset_block(ds, field, component) for ds in found]
        shown = list("xyz") if axes[0] == "xi" else axes
        names = [
            _with_units(n, found[0][f"{n}_node"].attrs) for n in shown[: len(axes)]
        ]
        label = ""
        if field is not None:
            attrs = found[0][field].attrs
            label = _with_units(attrs.get("long_name", field), attrs)
            if component is not None:
                label = f"{label}, component {component}"
    whole = _Cells(blocks)
    if grid and grid is not True:
        whole.thin(int(grid))
    box = _cut_box(cut, whole, axes)
    gone = whole.cut(box) if box else None
    if field is not None and clim is None:
        values = np.concatenate([b.values[b.visible] for b in whole.blocks])
        values = values[np.isfinite(values)]
        clim = (values.min(), values.max()) if len(values) else (0.0, 1.0)
    options = {"cmap": cmap, "clim": clim, "label": label, "grid": bool(grid)}
    options.update(names=names, title=title)
    if whole.ndim == 2:
        return _draw_2d(whole, ax=ax, **options)
    if ax is not None:
        raise ValueError("a 3-D domain is a Plotly figure; it has no Matplotlib axes")
    return _draw_3d(whole, gone=gone, **options)
