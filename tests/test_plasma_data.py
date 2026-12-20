"""plasma-data's layouts: the output format, field maps and beam markers as plasma-plots products."""

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import xarray as xr  # noqa: E402

import plasma_plots  # noqa: E402
from plasma_plots.plasma_data import (  # noqa: E402
    CONVENTIONS,
    from_plasma_data,
    is_plasma_data,
    markers,
    plasma_data_kind,
)

OUTPUT = "max-models-output-1.0"
FIELD_MAP = "max-models-field-map-1.0"
BEAM = "max-models-beam-markers-2.0"


def _run(ndim=2, species=("electrons", "ions"), frame="cartesian", **attrs):
    """A valid output layout: density, potential, energy and provenance."""
    t = np.linspace(0.0, 2e-9, 5)
    x = np.linspace(0.0, 1e-3, 8)
    y = np.linspace(0.0, 2e-3, 6)
    z = np.linspace(0.0, 3e-3, 4)
    spatial = ("x", "y", "z")[:ndim]
    rng = np.random.default_rng(1)
    shape = (5, len(species)) + (8, 6, 4)[:ndim]
    field_shape = (5,) + (8, 6, 4)[:ndim]
    return xr.Dataset(
        {
            "density": (
                ("t", "species") + spatial,
                rng.random(shape) * 1e17,
                {"units": "1/m^3"},
            ),
            "potential": (("t",) + spatial, rng.random(field_shape), {"units": "V"}),
            "energy": (("t",), rng.random(5), {"units": "J"}),
        },
        coords={
            "t": ("t", t, {"units": "s"}),
            "species": list(species),
            "x": ("x", x, {"units": "m"}),
            "y": ("y", y, {"units": "m"}),
            "z": ("z", z, {"units": "m"}),
        },
        attrs={
            "Conventions": OUTPUT,
            "frame": frame,
            "mass": [9.1e-31, 1.67e-27][: len(species)],
            "charge": [-1.6e-19, 1.6e-19][: len(species)],
            "code": "test",
            "code_version": "0",
            "git_hash": "0",
            "parameters": "",
            "created": "2026-01-01T00:00:00+00:00",
            **attrs,
        },
    )


def _samples(count=4, times=3, species=("electrons", "ions")):
    shape = (times, len(species), count)
    ids = np.broadcast_to(np.arange(count, dtype=np.int64), shape).copy()
    ids[:, :, -1] = -1  # one padded marker per species and record
    positions = np.random.default_rng(2).random(shape)
    padding = np.zeros(shape)
    padding[:, :, -1] = np.nan
    return xr.Dataset(
        {
            "sample_id": (("t", "species", "sample"), ids, {"units": "1"}),
            "sample_x": (("t", "species", "sample"), positions, {"units": "m"}),
            "sample_y": (("t", "species", "sample"), positions, {"units": "m"}),
            "sample_z": (("t", "species", "sample"), padding, {"units": "m"}),
            "sample_vx": (("t", "species", "sample"), positions, {"units": "m/s"}),
            "sample_vy": (("t", "species", "sample"), positions, {"units": "m/s"}),
            "sample_vz": (("t", "species", "sample"), padding, {"units": "m/s"}),
            "sample_weight": (
                ("t", "species", "sample"),
                np.ones(shape),
                {"units": "1"},
            ),
        },
        coords={
            "t": ("t", np.arange(times) * 1e-9, {"units": "s"}),
            "species": list(species),
            "sample": np.arange(count),
        },
        attrs={
            "Conventions": OUTPUT,
            "frame": "cartesian",
            "mass": [9.1e-31, 1.67e-27][: len(species)],
            "charge": [-1.6e-19, 1.6e-19][: len(species)],
            "code": "test",
            "code_version": "0",
            "git_hash": "0",
            "parameters": "",
            "created": "2026-01-01T00:00:00+00:00",
        },
    )


def _beam(velocity=True):
    marker = np.arange(5)
    data = {
        "position": (
            ("component", "marker"),
            np.vstack([marker * 1e-3, marker * 2e-3, np.zeros(5)]),
            {"units": "m"},
        ),
        "weight": (("marker",), np.ones(5), {"units": "1/s"}),
        "state": (("marker",), np.array(["+"] * 5), {}),
    }
    if velocity:
        data["velocity"] = (
            ("component", "marker"),
            np.vstack([marker * 1e3, marker * 2e3, np.zeros(5)]),
            {"units": "m/s"},
        )
    return xr.Dataset(
        data,
        coords={"component": ["x", "y", "z"]},
        attrs={
            "Conventions": BEAM,
            "frame": "beamline",
            "mass": [1.67e-27],
            "states": ["+"],
            "kinetics": "classical",
        },
    )


def _field_map(ndim=2):
    x = np.linspace(0.0, 1.0, 5)
    y = np.linspace(0.0, 2.0, 4)
    variables = {
        "b_field_z": (("x", "y")[:ndim], np.ones((5, 4)[:ndim]), {"units": "T"})
    }
    return xr.Dataset(
        variables,
        coords={
            dim: (dim, coordinates, {"units": "m"})
            for dim, coordinates in (("x", x), ("y", y))[:ndim]
        },
        attrs={"Conventions": FIELD_MAP, "frame": "cartesian", "source": "test"},
    )


def test_is_plasma_data_and_kind():
    assert is_plasma_data(_run())
    assert not is_plasma_data(xr.Dataset())
    assert not is_plasma_data(_run().potential)
    assert plasma_data_kind(_run()) == "output"
    assert plasma_data_kind(_field_map()) == "field-map"
    assert plasma_data_kind(_beam()) == "beam-markers"
    assert set(CONVENTIONS) == {
        "max-models-output",
        "max-models-field-map",
        "max-models-beam-markers",
        "max-models-mapped-grid",
    }


def test_not_plasma_data_raises():
    with pytest.raises(ValueError, match="not a plasma-data dataset"):
        from_plasma_data(xr.Dataset({"a": ("x", [1.0])}))
    with pytest.raises(TypeError):
        from_plasma_data(1)


def test_newer_major_version():
    data = _run()
    data.attrs["Conventions"] = "max-models-output-2.0"
    with pytest.raises(ValueError, match="major 1"):
        from_plasma_data(data)


def test_cartesian_labels_and_physical_slice():
    run = from_plasma_data(_run())
    assert plasma_plots.arrays.logical_dims(run) == ("x", "y", "z")
    assert {"X", "Y", "Z"} <= set(run.coords)
    assert run["X"].dims == ("x", "y")
    assert run.density.attrs["label"] == "$n$"
    assert run.density.attrs["long_name"] == "number density"
    assert run.potential.attrs["label"] == r"$\phi$"
    assert run["x"].attrs["units"] == "m"
    result = run.potential.isel(t=-1).plasma.plot.slice(x="x", y="y", coords="physical")
    assert result.ax.get_xlabel().startswith("X")
    assert result.ax.get_ylabel().startswith("Y")


def test_idempotent():
    run = from_plasma_data(_run())
    assert from_plasma_data(run).identical(run)


def test_cylindrical_plane():
    run = from_plasma_data(_run(frame="cylindrical"))
    assert np.allclose(
        run["X"].values, np.broadcast_to(run["y"].values, run["X"].shape)
    )
    assert np.allclose(run["Y"], 0.0)
    assert np.allclose(
        run["Z"].values, np.broadcast_to(run["x"].values[:, None], run["Z"].shape)
    )
    result = run.potential.isel(t=-1).plasma.plot.slice(
        x="y", y="x", coords="physical", plane="RZ"
    )
    assert result.ax.get_xlabel().startswith("R")
    assert result.ax.get_ylabel().startswith("Z")


def test_frame_axes_labels():
    run = from_plasma_data(_run(frame_axes="x=z y=-s z=r"))
    assert run["x"].attrs["label"] == "$z$"
    assert run["y"].attrs["label"] == "$-s$"
    assert run["z"].attrs["label"] == "$r$"


def test_run_plots():
    run = from_plasma_data(_run())
    for figure in (
        run.plasma.plot.density(),
        run.plasma.plot.fields(),
        run.plasma.plot.scalars(),
        run.plasma.plot.overview(),
    ):
        assert len(figure.axes) > 0


def test_density_without_species():
    run = from_plasma_data(_run(species=("electrons",)).squeeze("species", drop=True))
    figure = run.plasma.plot.density()
    assert len(figure.axes) == 1


def test_marker_samples():
    converted = markers(_samples(), snapshot=-1)
    assert set(converted.variables) >= {"x", "vx", "weighting", "id", "species"}
    assert converted.sizes["marker"] == 6  # the padded rows are dropped
    assert set(np.unique(converted.species.values)) == {"electrons", "ions"}
    assert "t" not in converted.dims
    result = converted.plasma.plot.phase_space(x="x", v="vx", species="species")
    assert result.ax is not None
    ions = markers(_samples(), snapshot=-1, species="ions")
    assert ions.sizes["marker"] == 3
    assert str(ions.species.item()) == "ions"


def test_marker_samples_next_to_the_grid():
    run = _run()
    samples = _samples()
    data = run.assign({name: samples[name] for name in samples.data_vars})
    converted = markers(data, snapshot=-1)
    assert converted.sizes["marker"] == 6
    assert converted["x"].dims == ("marker",)


def test_empty_marker_snapshot():
    data = _samples()
    data["sample_id"][:] = -1
    assert markers(data).sizes["marker"] == 0


def test_no_sample_id_drops_nan_rows():
    data = _samples().drop_vars("sample_id")
    data["sample_x"][:, :, -1] = np.nan
    data["sample_y"][:, :, -1] = np.nan
    converted = markers(data)
    assert converted.sizes["marker"] == 6


def test_auto_markers_phase_space():
    data = _samples()
    result = data.plasma.plot.phase_space(x="x", v="vx", species="species", t=-1)
    assert result.ax is not None
    assert data.plasma.data.markers(snapshot=-1).sizes["marker"] == 6


def test_beam_markers():
    converted = markers(_beam(), snapshot=-1)
    assert set(converted.data_vars) >= {"x", "y", "z", "vx", "vy", "vz", "weight"}
    assert converted["x"].dims == ("t", "marker")
    assert converted.plasma.plot.phase_space(x="x", v="vx", t=-1).ax is not None
    assert converted.plasma.plot.trajectories().ax is not None


def test_beam_markers_without_velocity():
    converted = markers(_beam(velocity=False))
    assert {"x", "y", "z"} <= set(converted.data_vars)
    assert "vx" not in converted
    assert converted.plasma.plot.scatter(x="x", y="z", t=-1).ax is not None


def test_field_map():
    run = from_plasma_data(_field_map())
    assert run.b_field_z.attrs["units"] == "T"
    assert run.b_field_z.plasma.plot.slice(x="x", y="y").ax is not None
    line = from_plasma_data(_field_map(ndim=1))
    assert line.b_field_z.plasma.plot.lineout(x="x").ax is not None
    wrapper = type("Map", (), {"dataset": _field_map()})()
    assert from_plasma_data(wrapper).identical(run)


def test_plasma_data_write_and_read(tmp_path):
    plasma_data = pytest.importorskip("plasma_data")
    path = tmp_path / "run.nc"
    plasma_data.write(_run(), path)
    run = from_plasma_data(path)
    assert plasma_data.validate(run) == []
    assert run.plasma.plot.density()
