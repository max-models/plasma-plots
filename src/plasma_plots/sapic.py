"""SAPIC's HDF5 field dumps: the leaves, the fields on them, and a VTK AMR file for ParaView.

SAPIC (the explicit electrostatic quadtree PIC code) writes one HDF5 file per dump with the
parallel writer, or one per field with the serial one:

``/domain``
    ``size_x``, ``size_y``, ``n_interior_x/y`` (the points of one leaf), ``nb_x/y`` and
    ``nt_x/y`` (its ghost layers).
``/leaves/level``, ``/leaves/coord_x``, ``/leaves/coord_y``
    one row per leaf; the coordinates encode the refinement path (see :func:`_level_indices`).
``/fields/<i>/data``
    ``(n_leaves, n_interior_x * n_interior_y)``, the interior points of every leaf, ``i``
    fastest, ghost layers stripped.

Every leaf holds the same block of points at every level (8 x 8 cells, 9 x 9 points; SAPIC's
``Field2DHandler`` fixes the block size at compile time), so the tree is a block-structured AMR
mesh. :func:`from_sapic_hdf5` reads it into a :class:`SapicAMR` (the leaves as
:class:`~plasma_plots.amr.AMRCells`, the fields as ``(n, ny, nx)`` arrays), and
:func:`save_amr_vtk` writes a ``vtkOverlappingAMR`` (``.vth``) for ParaView: every leaf is one
block and every level one AMR level, so nothing is resampled and a slice takes the finest level
at each point.

In ParaView, open the ``.vth``: *AMR Blocks* draws the grid, and the reader loads level 0 only
by default, so set *Default Number Of Levels* to 0 for all levels. A flattened uniform grid at
one level (for line plots and volume rendering) is written next to it with ``flat_level=``.

Examples
--------
>>> run = plasma_plots.from_sapic_hdf5({"phi": "phi.h5", "rho": "rho.h5"})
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
class SapicAMR:
    """A SAPIC dump: the leaves, the fields on them and the domain.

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


def _level_indices(coord: np.ndarray, level: int) -> np.ndarray:
    """Decode SAPIC's leaf coordinates to the leaf index at its level.

    ``Node::computeChildCoord`` stores the refinement path in bits ``1..level`` of a dynamic
    bitset, the first (coarsest) split at bit 1, and ``Node::domainMin`` weighs bit ``i`` with
    ``2**-i``: the integer is the bit reversal of the level index, ``coord >> 1`` its bits.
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


def from_sapic_hdf5(paths: Mapping[str, str | Path] | str | Path) -> SapicAMR:
    """Read SAPIC's HDF5 field dumps.

    Parameters
    ----------
    paths : mapping, str or pathlib.Path
        ``{name: file}`` for the serial writer, one file per field, or a single file whose
        ``/fields/<i>`` groups are all read (the parallel writer), named by their ``name``
        attribute or ``field0``, ``field1``, ...

    Returns
    -------
    SapicAMR
        The leaves, the fields and the domain metadata.

    Raises
    ------
    ValueError
        If the files describe different trees.

    Examples
    --------
    >>> run = plasma_plots.from_sapic_hdf5({"phi": "phi.h5", "rho": "rho.h5"})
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
    cells = (first_meta["n_interior"][0] - 1, first_meta["n_interior"][1] - 1)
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
    return SapicAMR(
        cells=leaves,
        fields=fields,
        size=size,
        n_interior=first_meta["n_interior"],
        indices=indices.astype(np.int64),
        iteration=first_meta["iteration"],
        time=first_meta["time"],
    )


def to_vtk_amr(dump: SapicAMR):
    """Build a ``vtkOverlappingAMR`` from a dump, one block per leaf.

    Parameters
    ----------
    dump : SapicAMR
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
        amr.SetSpacing(
            i, [dump.size[0] / cells_x / 2**lv, dump.size[1] / cells_y / 2**lv, 1.0]
        )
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
        image.SetSpacing(
            dump.size[0] / cells_x / 2**lv, dump.size[1] / cells_y / 2**lv, 1.0
        )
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


def _flat_image(dump: SapicAMR, level: int):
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
    image.SetSpacing(dump.size[0] / ncx, dump.size[1] / ncy, 1.0)
    image.SetDimensions(ncx + 1, ncy + 1, 1)
    for name, values in flat.items():
        array = numpy_to_vtk(np.ascontiguousarray(values).ravel(), deep=True)
        array.SetName(name)
        image.GetCellData().AddArray(array)
    return image


@rank_zero
def save_amr_vtk(
    dump: SapicAMR, path: str | Path, *, flat_level: int | None = None
) -> list[str]:
    """Write a dump as a VTK AMR file (``.vth``) for ParaView.

    Every leaf becomes one block of a ``vtkOverlappingAMR``: the *AMR Blocks* representation
    shows the grid, a slice is AMR-aware, and nothing is resampled. VTK also writes a
    directory of ``.vti`` files next to the ``.vth``, one per block.

    Parameters
    ----------
    dump : SapicAMR
        The dump.
    path : str or pathlib.Path
        The ``.vth`` file (the suffix is set to ``.vth``).
    flat_level : int, optional
        Also write ``<stem>_flat.vti``, a uniform grid at this level (nearest neighbour from
        the leaves, cell data), for line plots and volume rendering.

    Returns
    -------
    list of str
        The written files: the ``.vth`` and, with ``flat_level``, the ``.vti``.

    Examples
    --------
    >>> save_amr_vtk(run, "run.vth", flat_level=4)
    ['run.vth', 'run_flat.vti']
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
    return written
