"""HDF5 dumps of a quadtree: the reader, the AMR blocks and the VTK AMR file."""

import numpy as np
import pytest

from plasma_plots.amr_hdf5 import AMRDump, _level_indices, from_amr_hdf5, save_amr_vtk

N = 9  # points per leaf
CELLS = N - 1
SIZE = 1.0


def _coord(index: int, level: int) -> int:
    """The leaf coordinate: the level index, bit-reversed, shifted into bits 1..level."""
    bits = 0
    for i in range(level):
        bits |= ((index >> i) & 1) << (level - 1 - i)
    return bits << 1


def _leaves():
    """Three level-1 leaves and four level-2 leaves under the refined one."""
    level = np.array([1, 1, 1, 2, 2, 2, 2])
    index = np.array([[1, 0], [0, 1], [1, 1], [0, 0], [1, 0], [0, 1], [1, 1]])
    coord = np.array(
        [[_coord(i, lv), _coord(j, lv)] for (i, j), lv in zip(index, level)]
    )
    return level, index, coord


def _fields(level, index):
    phi = np.zeros((len(level), N * N))
    rho = np.zeros((len(level), N * N))
    for k, (lv, (ix, iy)) in enumerate(zip(level, index)):
        width = SIZE / 2**lv
        xs = ix * width + width / CELLS * np.arange(N)
        ys = iy * width + width / CELLS * np.arange(N)
        gx, gy = np.meshgrid(xs, ys)
        phi[k] = (gx + 2 * gy).ravel()
        rho[k] = (gx * gy).ravel()
    return phi, rho


def _write(path, fields, level, coord, names=None):
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as handle:
        domain = handle.create_group("/domain")
        domain.attrs["size_x"] = SIZE
        domain.attrs["size_y"] = SIZE
        domain.attrs["n_interior_x"] = N
        domain.attrs["n_interior_y"] = N
        domain.attrs["nb_x"] = 1
        domain.attrs["nb_y"] = 1
        domain.attrs["nt_x"] = 1
        domain.attrs["nt_y"] = 1
        handle.create_dataset("/leaves/level", data=level.astype(np.uint32))
        handle.create_dataset("/leaves/coord_x", data=coord[:, 0].astype(np.uint32))
        handle.create_dataset("/leaves/coord_y", data=coord[:, 1].astype(np.uint32))
        for i, values in enumerate(fields.values()):
            group = handle.create_group(f"/fields/{i}")
            group.create_dataset("data", data=values.astype(np.float64))
            if names:
                group.attrs["name"] = names[i]
    return path


def test_level_indices_inverse_of_the_bit_reversal():
    for level in range(1, 6):
        for index in range(2**level):
            assert _level_indices(np.array([_coord(index, level)]), level)[0] == index


def test_reads_one_file_per_field(tmp_path):
    level, index, coord = _leaves()
    phi, rho = _fields(level, index)
    phi_path = _write(tmp_path / "phi.h5", {"phi": phi}, level, coord)
    rho_path = _write(tmp_path / "rho.h5", {"rho": rho}, level, coord)

    run = from_amr_hdf5({"phi": phi_path, "rho": rho_path})

    assert isinstance(run, AMRDump)
    assert len(run.cells) == 7
    assert run.cells.levels.tolist() == level.tolist()
    assert run.cells.extent == (0.0, 1.0, 0.0, 1.0)
    assert run.n_interior == (N, N) and run.cells_per_leaf == (CELLS, CELLS)
    assert run.indices.tolist() == index.tolist()
    assert set(run.fields) == {"phi", "rho"}
    assert run.fields["phi"].shape == (7, N, N)
    assert np.array_equal(run.fields["phi"], phi.reshape(7, N, N))
    assert np.array_equal(run.fields["rho"], rho.reshape(7, N, N))
    # the refined level-1 leaf (0, 0) is gone, its four level-2 children cover it
    assert np.allclose(run.cells.lower[0], [0.5, 0.0])
    assert np.allclose(run.cells.upper[0], [1.0, 0.5])


def index_of(level, coord):
    return np.array(
        [
            [_level_indices([cx], int(lv))[0], _level_indices([cy], int(lv))[0]]
            for cx, cy, lv in zip(coord[:, 0], coord[:, 1], level)
        ]
    )


def test_reads_all_fields_of_one_file(tmp_path):
    level, _, coord = _leaves()
    phi, rho = _fields(level, index_of(level, coord))
    path = _write(
        tmp_path / "dump.h5",
        {"phi": phi, "rho": rho},
        level,
        coord,
        names=["phi", "rho"],
    )

    run = from_amr_hdf5(path)

    assert set(run.fields) == {"phi", "rho"}


def test_rejects_files_from_different_trees(tmp_path):
    level, _, coord = _leaves()
    phi, _ = _fields(level, index_of(level, coord))
    phi_path = _write(tmp_path / "phi.h5", {"phi": phi}, level, coord)
    rho_path = _write(tmp_path / "rho.h5", {"rho": phi[:-1]}, level[:-1], coord[:-1])

    with pytest.raises(ValueError, match="different trees"):
        from_amr_hdf5({"phi": phi_path, "rho": rho_path})


def test_save_amr_vtk_round_trips_through_vtk(tmp_path):
    vtk = pytest.importorskip("vtk")
    level, index, coord = _leaves()
    phi, rho = _fields(level, index)
    path = _write(
        tmp_path / "dump.h5",
        {"phi": phi, "rho": rho},
        level,
        coord,
        names=["phi", "rho"],
    )
    run = from_amr_hdf5(path)

    amr_path, flat_path = save_amr_vtk(run, tmp_path / "run.vth", flat_level=2)
    assert amr_path.endswith("run.vth") and flat_path.endswith("run_flat.vti")

    reader = vtk.vtkXMLUniformGridAMRReader()
    reader.SetFileName(amr_path)
    reader.Update()
    amr = reader.GetOutput()
    assert amr.GetNumberOfLevels() == 2
    assert [amr.GetNumberOfBlocks(i) for i in range(2)] == [3, 4]
    for lvl in range(2):
        for bid in range(amr.GetNumberOfBlocks(lvl)):
            block = amr.GetDataSetAsImageData(lvl, bid)
            origin, spacing, dims = (
                block.GetOrigin(),
                block.GetSpacing(),
                block.GetDimensions(),
            )
            xs = origin[0] + spacing[0] * np.arange(dims[0])
            ys = origin[1] + spacing[1] * np.arange(dims[1])
            gx, gy = np.meshgrid(xs, ys)
            assert np.allclose(
                np.array(block.GetPointData().GetArray("phi")), (gx + 2 * gy).ravel()
            )
            # VTK renumbers the levels 0..n-1; "level" keeps the dump's
            assert np.allclose(
                np.array(block.GetPointData().GetArray("level")), lvl + 1
            )

    flat = vtk.vtkXMLImageDataReader()
    flat.SetFileName(flat_path)
    flat.Update()
    image = flat.GetOutput()
    assert image.GetDimensions() == (CELLS * 2**2 + 1, CELLS * 2**2 + 1, 1)
    phi_flat = np.array(image.GetCellData().GetArray("phi"))
    assert not np.isnan(phi_flat).any()


def _dump_from_arrays():
    """The test tree handed over as arrays, with no file."""
    from plasma_plots import amr_dump

    level, index, _ = _leaves()
    phi, rho = _fields(level, index)
    width = SIZE / 2.0**level
    lower = index * width[:, None]
    upper = lower + width[:, None]
    fields = {"phi": phi.reshape(-1, N, N), "rho": rho.reshape(-1, N, N)}
    return amr_dump(lower, upper, level, fields), level, index, fields


def test_amr_dump_from_arrays_matches_the_reader(tmp_path):
    run, level, index, fields = _dump_from_arrays()
    _, _, coord = _leaves()
    path = _write(
        tmp_path / "phi.h5", {"phi": fields["phi"]}, level, coord, names=["phi"]
    )
    read = from_amr_hdf5(path)

    assert run.size == (SIZE, SIZE) and run.n_interior == (N, N)
    assert run.indices.tolist() == read.indices.tolist() == index.tolist()
    assert np.allclose(run.cells.lower, read.cells.lower)
    assert np.allclose(run.cells.upper, read.cells.upper)
    assert np.array_equal(run.fields["phi"], read.fields["phi"])


def test_amr_dump_rejects_what_does_not_fit():
    from plasma_plots import amr_dump

    run, level, _, fields = _dump_from_arrays()
    lower, upper = run.cells.lower, run.cells.upper
    with pytest.raises(ValueError, match="levels"):
        amr_dump(lower, upper, level[:-1], fields)
    with pytest.raises(ValueError, match="shape"):
        amr_dump(lower, upper, level, {"phi": fields["phi"][:-1]})
    with pytest.raises(ValueError, match="does not match its level"):
        amr_dump(lower + 0.01, upper + 0.01, level, fields)


def test_sub_cells_cut_every_leaf_into_its_cells():
    run, *_ = _dump_from_arrays()
    cells, phi = run.sub_cells("phi", scale=10.0)

    assert len(cells) == 7 * CELLS * CELLS and phi.shape == (len(cells),)
    assert np.isclose(cells.widths[0, 0], 10.0 * 0.5 / CELLS)  # a level-1 leaf's cell
    assert np.isclose(cells.widths[-1, 0], 10.0 * 0.25 / CELLS)  # a level-2 leaf's cell
    # phi = x + 2y is linear: the mean of the four corners is its value at the cell centre
    centres = cells.centers / 10.0
    assert np.allclose(phi, centres[:, 0] + 2 * centres[:, 1])
    assert run.sub_cells()[1] is None
    with pytest.raises(KeyError, match="no field"):
        run.sub_cells("missing")


def test_plot_amr_and_amr_to_grid_take_a_dump_and_a_field():
    import matplotlib

    matplotlib.use("Agg")
    import plasma_plots

    run, *_ = _dump_from_arrays()
    result = plasma_plots.plot_amr(run, "phi", outline_color="none")
    assert result.ax.collections or result.ax.images  # the field was drawn
    mesh_only = plasma_plots.plot_amr(run)  # no field: the leaves by level
    assert mesh_only.ax is not None

    grid = plasma_plots.amr_to_grid(run, "phi")
    assert grid.name == "phi" and grid.dims == ("y", "x")
    x, y = np.meshgrid(grid.x.values, grid.y.values)
    assert not np.isnan(grid.values).any()  # the leaves cover the domain
    # piecewise constant: within half a coarse cell's diagonal of the linear field x + 2y
    assert np.allclose(grid.values, x + 2 * y, atol=0.1)


def test_vtk_blocks_are_as_thick_as_a_cell_is_wide():
    vtk = pytest.importorskip("vtk")
    from plasma_plots.amr_hdf5 import to_vtk_amr

    run, *_ = _dump_from_arrays()
    run = AMRDump(**{**run.__dict__, "size": (1e-3, 1e-3)})  # a 1 mm domain
    amr = to_vtk_amr(run)
    for i in range(amr.GetNumberOfLevels()):
        spacing = [0.0, 0.0, 0.0]
        amr.GetSpacing(i, spacing)
        assert np.isclose(
            spacing[2], spacing[0]
        )  # not 1 m: the camera frames the domain
    assert isinstance(amr, vtk.vtkOverlappingAMR)


def test_save_amr_vtk_writes_the_leaves(tmp_path):
    vtk = pytest.importorskip("vtk")
    from vtk.util.numpy_support import vtk_to_numpy

    run, *_ = _dump_from_arrays()
    files = save_amr_vtk(run, tmp_path / "run.vth", flat_level=2, leaves=True)
    assert [f.rsplit("/", 1)[1] for f in files] == [
        "run.vth",
        "run_flat.vti",
        "run_leaves.vtu",
    ]
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(files[2])
    reader.Update()
    grid = reader.GetOutput()
    assert grid.GetNumberOfCells() == 7
    assert grid.GetBounds() == (0.0, 1.0, 0.0, 1.0, 0.0, 0.0)  # flat
    levels = vtk_to_numpy(grid.GetCellData().GetArray("level"))
    assert levels.tolist() == [1, 1, 1, 2, 2, 2, 2]
    phi = vtk_to_numpy(grid.GetCellData().GetArray("phi"))
    assert np.allclose(phi, run.fields["phi"].reshape(7, -1).mean(axis=1))

    without = save_amr_vtk(run, tmp_path / "other.vth", flat_level=2)
    assert len(without) == 2
