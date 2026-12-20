"""The mapped-grid plasma-data layout: reading, markers and flux-coordinate plots."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import xarray as xr  # noqa: E402

import plasma_plots  # noqa: E402
from plasma_plots.plasma_data import (  # noqa: E402
    from_plasma_data,
    is_plasma_data,
    markers,
    plasma_data_kind,
)

MAPPED = "max-models-mapped-grid-1.0"


def mapped_dataset(*, nfp: int = 3, samples: bool = True) -> xr.Dataset:
    """A torus in polar flux coordinates with a field, scalar and marker samples."""
    rho = np.linspace(0.05, 1.0, 5)
    theta = np.linspace(0.0, 2 * np.pi, 16, endpoint=False)
    zeta = np.linspace(0.0, 2 * np.pi / nfp, 4, endpoint=False)
    R = 5.0 + rho[:, None, None] * np.cos(theta[None, :, None])
    Z = np.broadcast_to(
        -rho[:, None, None] * np.sin(theta[None, :, None]),
        (rho.size, theta.size, zeta.size),
    )
    phi = zeta[None, None, :]
    X = R * np.cos(phi)
    Y = R * np.sin(phi)
    field = np.broadcast_to(
        1.0 + 0.2 * rho[:, None, None] * np.cos(theta[None, :, None]),
        (rho.size, theta.size, zeta.size),
    )
    mod_B = np.stack([field, 0.9 * field])
    t = np.array([0.0, 1e-3])
    coords = {
        "t": ("t", t, {"units": "s"}),
        "rho": ("rho", rho, {"units": "1"}),
        "theta": ("theta", theta, {"units": "rad", "period": 2 * np.pi}),
        "zeta": (
            "zeta",
            zeta,
            {"units": "rad", "period": 2 * np.pi / nfp},
        ),
        "X": (("rho", "theta", "zeta"), X, {"units": "m"}),
        "Y": (("rho", "theta", "zeta"), Y, {"units": "m"}),
        "Z": (("rho", "theta", "zeta"), Z, {"units": "m"}),
        "component": ("component", ["x", "y", "z"]),
        "species": ("species", ["ions"]),
    }
    data_vars = {
        "mod_B": (
            ("t", "rho", "theta", "zeta"),
            mod_B,
            {"units": "T", "long_name": "magnetic field strength"},
        ),
        "B": (
            ("t", "component", "rho", "theta", "zeta"),
            np.stack([mod_B, np.zeros_like(mod_B), 0.1 * mod_B], axis=1),
            {"units": "T"},
        ),
        "iota": (("rho",), np.ones_like(rho), {"units": "1"}),
        "p": (("rho",), np.full_like(rho, 100.0), {"units": "Pa"}),
        "energy": (("t",), np.array([1.0, 1.0]), {"units": "J"}),
        "density": (
            ("t", "species", "rho", "theta", "zeta"),
            np.ones((2, 1, 5, 16, 4)),
            {"units": "1/m^3"},
        ),
    }
    if samples:
        shape = (2, 1, 3)
        ids = np.broadcast_to(np.array([0, 1, -1])[None, None, :], shape).copy()
        rho_m = np.full(shape, 0.5)
        theta_m = np.full(shape, np.pi)
        zeta_m = np.full(shape, 0.0)
        rho_m[..., -1] = np.nan
        theta_m[..., -1] = np.nan
        zeta_m[..., -1] = np.nan
        ones = np.ones(shape)
        data_vars.update(
            {
                "sample_id": (("t", "species", "sample"), ids, {"units": "1"}),
                "sample_rho": (("t", "species", "sample"), rho_m, {"units": "1"}),
                "sample_theta": (
                    ("t", "species", "sample"),
                    theta_m,
                    {"units": "rad"},
                ),
                "sample_zeta": (
                    ("t", "species", "sample"),
                    zeta_m,
                    {"units": "rad"},
                ),
                "sample_vx": (("t", "species", "sample"), ones, {"units": "m/s"}),
                "sample_vy": (("t", "species", "sample"), ones, {"units": "m/s"}),
                "sample_vz": (("t", "species", "sample"), ones, {"units": "m/s"}),
                "sample_weight": (("t", "species", "sample"), ones, {"units": "1"}),
            }
        )
    ds = xr.Dataset(data_vars, coords=coords)
    if samples:
        ds = ds.assign_coords(sample=("sample", np.arange(3), {"long_name": "marker"}))
    ds.attrs = {"Conventions": MAPPED, "nfp": nfp}
    return ds


def test_mapped_grid_is_recognised_and_decorated():
    raw = mapped_dataset()
    assert is_plasma_data(raw)
    assert plasma_data_kind(raw) == "mapped-grid"
    ds = from_plasma_data(raw)
    assert {"X", "Y", "Z", "rho", "theta", "zeta"} <= set(ds.coords)
    assert ds.attrs["nfp"] == 3
    assert ds.theta.attrs["period"] == pytest.approx(2 * np.pi)
    assert ds.zeta.attrs["period"] == pytest.approx(2 * np.pi / 3)
    assert ds.mod_B.attrs["label"] == "$|B|$"
    assert ds["B"].attrs["label"] == r"$\mathbf{B}$"
    assert ds.iota.attrs["label"] == r"$\iota$"
    assert ds.p.attrs["label"] == "$p$"
    assert ds.mod_B.attrs["units"] == "T"
    assert from_plasma_data(ds).identical(ds)
    with pytest.raises(ValueError, match="X, Y and Z"):
        from_plasma_data(raw.drop_vars("X"))
    newer = raw.assign_attrs(Conventions="max-models-mapped-grid-2.0")
    with pytest.raises(ValueError, match="major 1"):
        from_plasma_data(newer)


def test_markers_keep_logical_positions():
    ds = from_plasma_data(mapped_dataset())
    converted = markers(ds, snapshot=-1)
    assert converted.sizes["marker"] == 2  # the padded sample is dropped
    assert {"rho", "theta", "zeta", "vx", "vy", "vz", "weighting", "id"} <= set(
        converted.data_vars
    )
    assert converted["rho"].dims == ("marker",)
    np.testing.assert_allclose(converted.rho.values, 0.5)
    np.testing.assert_allclose(converted.theta.values, np.pi)
    result = converted.plasma.plot.scatter(x="rho", y="theta")
    assert result.ax is not None
    plt.close("all")


def test_run_views_and_flux_coordinate_plots():
    ds = from_plasma_data(mapped_dataset())
    result = ds.mod_B.isel(t=-1).plasma.plot.slice(
        x="rho",
        y="theta",
        zeta=0.0,
        coords="physical",
        plane="RZ",
        overlays={"coordinate_lines": {"rho": 2, "theta": 4}},
    )
    assert result.ax is not None
    plt.close("all")
    result = ds.mod_B.plasma.plot.panels(
        sweep="zeta",
        x="rho",
        y="theta",
        t=-1,
        coords="physical",
        plane="RZ",
        nrows=1,
        ncols=2,
    )
    assert len(result.ax.flat) == 2
    plt.close("all")
    result = ds.mod_B.isel(t=-1).plasma.plot.surface_map(rho=0.5, iota=1.0, count=4)
    assert result.ax is not None
    plt.close("all")
    for figure in (
        ds.plasma.plot.density(x="rho"),
        ds.plasma.plot.fields(x="rho", y="theta", t=-1),
        ds.plasma.plot.scalars(),
        ds.plasma.plot.overview(x="rho", y="theta", t=-1),
    ):
        assert len(figure.axes) > 0
        plt.close("all")


def test_analysis_gradient_curl_and_modes():
    ds = from_plasma_data(mapped_dataset())
    grad = ds.mod_B.isel(t=-1).plasma.analysis.gradient()
    assert grad.dims[0] == "component"
    assert np.all(np.isfinite(grad))
    curl = ds["B"].isel(t=-1).plasma.analysis.curl()
    assert curl.dims[0] == "component"
    assert np.all(np.isfinite(curl))
    modes = ds.mod_B.isel(t=-1).plasma.analysis.mode_spectrum()
    assert {"m", "n"} <= set(modes.dims)
    # The field is a cosine of theta; the m=1, n=0 mode carries amplitude 1/2.
    amplitude = abs(modes).sel(m=1, n=0)
    assert float(amplitude.max()) > 0.05
