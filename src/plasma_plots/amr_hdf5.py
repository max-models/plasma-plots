"""HDF5 dumps of a quadtree mesh: the leaves, the fields on them, and a VTK AMR file.

A quadtree code writes its fields to HDF5 as a table of leaves and, per field, one block of
point values per leaf:

``/domain``
    ``size_x``, ``size_y``, ``n_interior_x/y`` (the points of one leaf), ``nb_x/y`` and
    ``nt_x/y`` (its ghost layers).
``/leaves/level``, ``/leaves/coord_x``, ``/leaves/coord_y``
    one row per leaf; the coordinates encode the refinement path (see :func:`_level_indices`).
``/fields/<i>/data``
    ``(n_leaves, n_interior_x * n_interior_y)``, the interior points of every leaf, ``i``
    fastest, ghost layers stripped.

Every leaf holds the same block of points at every level, so the tree is a block-structured AMR
mesh. :func:`from_amr_hdf5` reads it into an :class:`AMRDump` (the leaves as
:class:`~plasma_plots.amr.AMRCells`, the fields as ``(n, ny, nx)`` arrays), and
:func:`save_amr_vtk` writes a ``vtkOverlappingAMR`` (``.vth``) for ParaView: every leaf is one
block and every level one AMR level, so nothing is resampled and a slice takes the finest level
at each point.

In ParaView, open the ``.vth``: *AMR Blocks* draws the grid, and the reader loads level 0 only
by default, so set *Default Number Of Levels* to 0 for all levels. A flattened uniform grid at
one level (for line plots and volume rendering) is written next to it with ``flat_level=``.

Examples
--------
>>> run = plasma_plots.from_amr_hdf5({"phi": "phi.h5", "rho": "rho.h5"})
>>> plasma_plots.plot_amr(run.cells, run.fields["rho"].mean(axis=(1, 2)))
>>> plasma_plots.save_amr_vtk(run, "run.vth", flat_level=4)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .amr import AMRCells
from .mpi import rank_zero


@dataclass(frozen=True)
class AMRDump:
    """A dump: the leaves, the fields on them and the domain.

    Attributes
    ----------
    cells : ~plasma_plots.amr.AMRCells
        The leaves' corners, levels and physical extent.
    fields : dict of str to numpy.ndarray
        ``(n_leaves, ny, nx)`` interior point values per field name.
    size : tuple of float
        ``(size_x, size_y)`` of the domain.
    n_interior : tuple of int
        ``(nx, ny)`` points per leaf; the block has one cell fewer in each direction.
    indices : numpy.ndarray
        ``(n_leaves, 2)`` leaf indices at each leaf's level, for the AMR blocks.
    iteration : int or None
        The dump's step, when the file says.
    time : float or None
        The dump's time, when the file says.
    cells_per_leaf : tuple of int
        ``(nx, ny)`` cells of one leaf block (read-only).
    """

    cells: AMRCells
    fields: Mapping[str, np.ndarray] = field(default_factory=dict)
    size: tuple[float, float] = (1.0, 1.0)
    n_interior: tuple[int, int] = (9, 9)
    indices: np.ndarray = field(
        default_factory=lambda: np.zeros((0, 2), dtype=np.int64)
    )
    iteration: int | None = None
    time: float | None = None

    @property
    def cells_per_leaf(self) -> tuple[int, int]:
        """``(nx, ny)`` cells of one leaf block."""
        return self.n_interior[0] - 1, self.n_interior[1] - 1

    def sub_cells(self, name: str | None = None, *, scale: float = 1.0):
        """The cells of every leaf block as leaves, with a field's value on each.

        A leaf holds ``nx * ny`` points, so ``(nx - 1) * (ny - 1)`` cells; each cell takes the
        mean of its four corner points. The cells are again plain boxes for
        :func:`~plasma_plots.amr.plot_amr` and :func:`~plasma_plots.amr.amr_to_grid`, which
        then show the field at the resolution of the points, not one value per leaf.

        Parameters
        ----------
        name : str, optional
            The field. Default: none, and only the cells are returned.
        scale : float, optional
            A factor for every coordinate, e.g. ``1e3`` for a dump in m drawn in mm. Default: 1.

        Returns
        -------
        cells : ~plasma_plots.amr.AMRCells
            The ``n_leaves * (nx - 1) * (ny - 1)`` cells, leaf by leaf, ``y`` rows first.
        values : numpy.ndarray or None
            ``(n_cells,)`` the field's cell means, or ``None`` without ``name``.

        Raises
        ------
        KeyError
            If the dump has no field ``name``.

        Examples
        --------
        >>> cells, phi = run.sub_cells("phi", scale=1e3)
        >>> plasma_plots.plot_amr(cells, phi, outline_color="none")
        """
        if name is not None and name not in self.fields:
            raise KeyError(f"no field {name!r}; the dump has {sorted(self.fields)}")
        nx, ny = self.n_interior
        n_leaves = len(self.cells.levels)
        step = self.cells.widths / np.array([nx - 1, ny - 1])
        i, j = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1))
        offset = np.stack([i, j], axis=-1).reshape(1, -1, 2)  # (1, cells, 2)
        lower = self.cells.lower[:, None, :] + step[:, None, :] * offset
        lower = lower.reshape(-1, 2)
        upper = lower + np.repeat(step, (nx - 1) * (ny - 1), axis=0)
        cells = AMRCells(
            lower=lower * scale,
            upper=upper * scale,
            levels=np.repeat(self.cells.levels, (nx - 1) * (ny - 1)),
        )
        if name is None:
            return cells, None
        points = np.asarray(self.fields[name], dtype=float).reshape(n_leaves, ny, nx)
        means = 0.25 * (
            points[:, :-1, :-1]
            + points[:, 1:, :-1]
            + points[:, :-1, 1:]
            + points[:, 1:, 1:]
        )
        return cells, means.reshape(-1)


def amr_dump(
    lower,
    upper,
    levels,
    fields: Mapping[str, np.ndarray],
    *,
    size: tuple[float, float] | None = None,
    iteration: int | None = None,
    time: float | None = None,
) -> AMRDump:
    """A dump from arrays, for a code that hands over its fields without writing a file.

    Parameters
    ----------
    lower, upper : array
        ``(n, 2)`` lower left and upper right corners of the leaves.
    levels : array
        ``(n,)`` refinement levels, 0 for the whole domain.
    fields : mapping of str to array
        ``(n, ny, nx)`` point values per leaf, ``y`` rows first (as :func:`from_amr_hdf5`
        returns them).
    size : tuple of float, optional
        ``(size_x, size_y)`` of the domain. Default: the upper corner of the mesh, for a domain
        starting at the origin.
    iteration : int, optional
        The step of the dump. Default: none.
    time : float, optional
        The time of the dump. Default: none.

    Returns
    -------
    AMRDump
        The leaves, the fields and the leaf indices at each leaf's level.

    Raises
    ------
    ValueError
        If the arrays disagree on the number of leaves, the fields on the points per leaf, or a
        leaf does not sit on the grid of its level.

    Examples
    --------
    >>> run = plasma_plots.amr_dump(lower, upper, levels, {"phi": phi_points})
    >>> plasma_plots.plot_amr(run, "phi")
    """
    lower = np.asarray(lower, dtype=float).reshape(-1, 2)
    upper = np.asarray(upper, dtype=float).reshape(-1, 2)
    levels = np.asarray(levels, dtype=np.int64).ravel()
    if not (len(lower) == len(upper) == len(levels)):
        raise ValueError(
            f"{len(lower)} lower corners, {len(upper)} upper corners and {len(levels)} levels"
        )
    blocks = {name: np.asarray(values, dtype=float) for name, values in fields.items()}
    shapes = {values.shape for values in blocks.values()}
    if len(shapes) > 1 or any(
        values.ndim != 3 or values.shape[0] != len(levels) for values in blocks.values()
    ):
        raise ValueError(
            f"every field needs the shape ({len(levels)}, ny, nx), got {sorted(shapes)}"
        )
    ny, nx = shapes.pop()[1:] if shapes else (2, 2)
    if size is None:
        size = (float(upper[:, 0].max()), float(upper[:, 1].max()))
    width = np.stack([size[0] / 2.0**levels, size[1] / 2.0**levels], axis=1)
    position = lower / width
    indices = np.rint(position).astype(np.int64)
    if not np.allclose(position, indices, atol=1e-6) or not np.allclose(
        upper - lower, width, rtol=1e-6
    ):
        raise ValueError(
            "a leaf does not match its level: its corner and size must be a multiple of "
            "size / 2**level"
        )
    return AMRDump(
        cells=AMRCells(lower=lower, upper=upper, levels=levels),
        fields=blocks,
        size=(float(size[0]), float(size[1])),
        n_interior=(int(nx), int(ny)),
        indices=indices,
        iteration=iteration,
        time=time,
    )


def _level_indices(coord: np.ndarray, level: int) -> np.ndarray:
    """Decode the leaf coordinates to the leaf index at its level.

    The coordinate stores the refinement path in bits ``1..level`` of a dynamic bitset, the
    first (coarsest) split at bit 1, and the position weighs bit ``i`` with ``2**-i``: the
    integer is the bit reversal of the level index, ``coord >> 1`` its bits.
    """
    coord = np.asarray(coord, dtype=np.int64)
    if level == 0:
        return np.zeros_like(coord)
    bits = (coord >> 1) & ((1 << level) - 1)
    out = np.zeros_like(bits)
    for i in range(level):
        out |= ((bits >> i) & 1) << (level - 1 - i)
    return out


def _read_one(path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    import h5py

    with h5py.File(path, "r") as handle:
        domain = handle["/domain"].attrs
        leaves = {
            "level": handle["/leaves/level"][:].astype(np.int64),
            "coord_x": handle["/leaves/coord_x"][:].astype(np.int64),
            "coord_y": handle["/leaves/coord_y"][:].astype(np.int64),
        }
        fields = {}
        for i in range(len(handle["/fields"])):
            group = handle[f"/fields/{i}"]
            name = group.attrs.get("name", f"field{i}")
            if isinstance(name, bytes):
                name = name.decode()
            fields[name] = group["data"][:]
        meta = {
            "size": (float(domain["size_x"]), float(domain["size_y"])),
            "n_interior": (int(domain["n_interior_x"]), int(domain["n_interior_y"])),
            "iteration": int(domain["iteration"]) if "iteration" in domain else None,
            "time": float(domain["time"]) if "time" in domain else None,
        }
    return {**leaves, **meta}, fields


def from_amr_hdf5(paths: Mapping[str, str | Path] | str | Path) -> AMRDump:
    """Read an HDF5 dump of a quadtree mesh.

    Parameters
    ----------
    paths : mapping, str or pathlib.Path
        ``{name: file}`` with one file per field, or a single file whose ``/fields/<i>`` groups
        are all read, named by their ``name`` attribute or ``field0``, ``field1``, ...

    Returns
    -------
    AMRDump
        The leaves, the fields and the domain metadata.

    Raises
    ------
    ValueError
        If the files describe different trees.

    Examples
    --------
    >>> run = plasma_plots.from_amr_hdf5({"phi": "phi.h5", "rho": "rho.h5"})
    >>> run.fields["rho"].shape
    (31, 9, 9)
    """
    if not isinstance(paths, Mapping):
        paths = {Path(paths).stem: Path(paths)}

    dumps = [(name, *_read_one(Path(path))) for name, path in paths.items()]
    first_meta = dumps[0][1]
    for name, meta, _ in dumps[1:]:
        same = (
            meta["size"] == first_meta["size"]
            and meta["n_interior"] == first_meta["n_interior"]
            and np.array_equal(meta["level"], first_meta["level"])
            and np.array_equal(meta["coord_x"], first_meta["coord_x"])
            and np.array_equal(meta["coord_y"], first_meta["coord_y"])
        )
        if not same:
            raise ValueError(
                f"{name}: the dumps describe different trees (different /domain)"
            )

    fields: dict[str, np.ndarray] = {}
    for name, _, found in dumps:
        if len(paths) > 1 and len(found) == 1:
            fields[name] = next(iter(found.values()))
        else:
            fields.update(found)

    level = first_meta["level"]
    size = first_meta["size"]
    nx, ny = first_meta["n_interior"]
    fields = {
        name: np.asarray(values).reshape(len(level), ny, nx)
        for name, values in fields.items()
    }
    if len(level):
        indices = np.array(
            [
                [_level_indices([cx], int(lv))[0], _level_indices([cy], int(lv))[0]]
                for cx, cy, lv in zip(
                    first_meta["coord_x"], first_meta["coord_y"], level
                )
            ],
            dtype=np.int64,
        )
    else:
        indices = np.zeros((0, 2), dtype=np.int64)
    width = np.stack([size[0] / 2.0**level, size[1] / 2.0**level], axis=1)
    lower = np.stack(
        [indices[:, 0] * size[0] / 2.0**level, indices[:, 1] * size[1] / 2.0**level],
        axis=1,
    )
    leaves = AMRCells(lower=lower, upper=lower + width, levels=level)
    return AMRDump(
        cells=leaves,
        fields=fields,
        size=size,
        n_interior=first_meta["n_interior"],
        indices=indices.astype(np.int64),
        iteration=first_meta["iteration"],
        time=first_meta["time"],
    )


def to_vtk_amr(dump: AMRDump):
    """Build a ``vtkOverlappingAMR`` from a dump, one block per leaf.

    Parameters
    ----------
    dump : AMRDump
        The dump.

    Returns
    -------
    vtk.vtkOverlappingAMR
        The AMR with every field as point data, plus a ``level`` array.
    """
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk

    levels = sorted(set(int(lv) for lv in dump.cells.levels))
    level_pos = {lv: i for i, lv in enumerate(levels)}
    cells_x, cells_y = dump.cells_per_leaf
    nx, ny = dump.n_interior

    amr = vtk.vtkOverlappingAMR()
    amr.Initialize([int(np.sum(dump.cells.levels == lv)) for lv in levels])
    amr.SetOrigin([0.0, 0.0, 0.0])
    for i, lv in enumerate(levels):
        # z has one cell: as thick as a cell is wide, so the blocks stay flat in a domain of any size
        dx = dump.size[0] / cells_x / 2**lv
        amr.SetSpacing(i, [dx, dump.size[1] / cells_y / 2**lv, dx])
        if i:
            amr.SetRefinementRatio(i, 2 ** (lv - levels[i - 1]))

    counters = {lv: 0 for lv in levels}
    for k, lv in enumerate(int(x) for x in dump.cells.levels):
        quest = level_pos[lv]
        block = counters[lv]
        counters[lv] += 1
        ix, iy = int(dump.indices[k][0]), int(dump.indices[k][1])

        image = vtk.vtkImageData()
        image.SetOrigin(*[float(x) for x in dump.cells.lower[k]], 0.0)
        dx = dump.size[0] / cells_x / 2**lv
        image.SetSpacing(dx, dump.size[1] / cells_y / 2**lv, dx)
        image.SetDimensions(nx, ny, 1)
        for name, values in dump.fields.items():
            array = numpy_to_vtk(
                np.ascontiguousarray(values[k], dtype=np.float64).ravel(), deep=True
            )
            array.SetName(name)
            image.GetPointData().AddArray(array)
        level_array = numpy_to_vtk(np.full(nx * ny, lv, dtype=np.int32), deep=True)
        level_array.SetName("level")
        image.GetPointData().AddArray(level_array)

        amr.SetAMRBox(
            quest,
            block,
            vtk.vtkAMRBox(
                [ix * cells_x, iy * cells_y, 0],
                [ix * cells_x + cells_x - 1, iy * cells_y + cells_y - 1, 0],
            ),
        )
        amr.SetDataSet(quest, block, image)
    return amr


def _flat_image(dump: AMRDump, level: int):
    """Rasterise the blocks onto one uniform grid at the given level (cell data)."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk

    cells_x, cells_y = dump.cells_per_leaf
    nx, ny = dump.n_interior
    ncx, ncy = cells_x * 2**level, cells_y * 2**level
    flat = {name: np.full((ncy, ncx), np.nan) for name in dump.fields}
    for k in sorted(
        range(len(dump.cells.levels)), key=lambda i: int(dump.cells.levels[i])
    ):
        lv = int(dump.cells.levels[k])
        ix, iy = int(dump.indices[k][0]), int(dump.indices[k][1])
        for name, values in dump.fields.items():
            block = np.asarray(values[k]).reshape(ny, nx)
            for j in range(cells_y):
                for i in range(cells_x):
                    if lv <= level:
                        step = 2 ** (level - lv)
                        gx, gy = (ix * cells_x + i) * step, (iy * cells_y + j) * step
                        flat[name][gy : gy + step, gx : gx + step] = block[j, i]
                    else:
                        gx = (ix * cells_x + i) // 2 ** (lv - level)
                        gy = (iy * cells_y + j) // 2 ** (lv - level)
                        if gx < ncx and gy < ncy:
                            flat[name][gy, gx] = block[j, i]

    image = vtk.vtkImageData()
    image.SetOrigin(0.0, 0.0, 0.0)
    image.SetSpacing(dump.size[0] / ncx, dump.size[1] / ncy, dump.size[0] / ncx)
    image.SetDimensions(ncx + 1, ncy + 1, 1)
    for name, values in flat.items():
        array = numpy_to_vtk(np.ascontiguousarray(values).ravel(), deep=True)
        array.SetName(name)
        image.GetCellData().AddArray(array)
    return image


def to_vtk_leaves(dump: AMRDump):
    """Build a flat ``vtkUnstructuredGrid`` of the leaves: one quad per leaf.

    Parameters
    ----------
    dump : AMRDump
        The dump.

    Returns
    -------
    vtk.vtkUnstructuredGrid
        The leaves at ``z = 0``, with their ``level`` and, per field, the mean over the leaf's
        points as cell data.

    Examples
    --------
    >>> grid = to_vtk_leaves(run)
    """
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk

    lower, upper = dump.cells.lower, dump.cells.upper
    count = len(lower)
    corners = np.stack(
        [
            np.stack([lower[:, 0], lower[:, 1]], axis=1),
            np.stack([upper[:, 0], lower[:, 1]], axis=1),
            np.stack([upper[:, 0], upper[:, 1]], axis=1),
            np.stack([lower[:, 0], upper[:, 1]], axis=1),
        ],
        axis=1,
    )  # (n, 4, 2)
    xyz = np.zeros((count * 4, 3))
    xyz[:, :2] = corners.reshape(-1, 2)

    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(xyz, deep=True))
    quads = vtk.vtkCellArray()
    for k in range(count):
        quads.InsertNextCell(4, [4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 3])
    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(points)
    grid.SetCells(vtk.VTK_QUAD, quads)

    def add(name, values):
        array = numpy_to_vtk(np.ascontiguousarray(values), deep=True)
        array.SetName(name)
        grid.GetCellData().AddArray(array)

    add("level", np.asarray(dump.cells.levels, dtype=np.int32))
    for name, values in dump.fields.items():
        add(name, np.asarray(values, dtype=float).reshape(count, -1).mean(axis=1))
    return grid


@rank_zero
def save_amr_vtk(
    dump: AMRDump,
    path: str | Path,
    *,
    flat_level: int | None = None,
    leaves: bool = False,
) -> list[str]:
    """Write a dump as a VTK AMR file (``.vth``) for ParaView.

    Every leaf becomes one block of a ``vtkOverlappingAMR``: the *AMR Blocks* representation
    shows the grid, a slice is AMR-aware, and nothing is resampled. VTK also writes a
    directory of ``.vti`` files next to the ``.vth``, one per block.

    Parameters
    ----------
    dump : AMRDump
        The dump.
    path : str or pathlib.Path
        The ``.vth`` file (the suffix is set to ``.vth``).
    flat_level : int, optional
        Also write ``<stem>_flat.vti``, a uniform grid at this level (nearest neighbour from
        the leaves, cell data), for line plots and volume rendering.
    leaves : bool, optional
        Also write ``<stem>_leaves.vtu``, one flat quad per leaf (with its level and each field's
        mean), to draw the mesh over a field in ParaView as *Wireframe*. Unlike *AMR Blocks* it
        is flat and frames well in a small domain. Default: ``False``.

    Returns
    -------
    list of str
        The written files: the ``.vth``, with ``flat_level`` the ``.vti`` and with ``leaves`` the
        ``.vtu``.

    Examples
    --------
    >>> save_amr_vtk(run, "run.vth", flat_level=4, leaves=True)
    ['run.vth', 'run_flat.vti', 'run_leaves.vtu']
    """
    import vtk

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path if path.suffix == ".vth" else path.with_suffix(".vth")
    writer = vtk.vtkXMLUniformGridAMRWriter()
    writer.SetFileName(str(target))
    writer.SetInputData(to_vtk_amr(dump))
    if not writer.Write():
        raise RuntimeError(f"could not write {target}")

    written = [str(target)]
    if flat_level is not None:
        flat_path = target.with_name(f"{target.stem}_flat.vti")
        flat_writer = vtk.vtkXMLImageDataWriter()
        flat_writer.SetFileName(str(flat_path))
        flat_writer.SetInputData(_flat_image(dump, int(flat_level)))
        if not flat_writer.Write():
            raise RuntimeError(f"could not write {flat_path}")
        written.append(str(flat_path))
    if leaves:
        leaves_path = target.with_name(f"{target.stem}_leaves.vtu")
        leaves_writer = vtk.vtkXMLUnstructuredGridWriter()
        leaves_writer.SetFileName(str(leaves_path))
        leaves_writer.SetInputData(to_vtk_leaves(dump))
        if not leaves_writer.Write():
            raise RuntimeError(f"could not write {leaves_path}")
        written.append(str(leaves_path))
    return written
