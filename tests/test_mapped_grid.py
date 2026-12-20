"""The mapped-grid layout: flux-coordinate fields, RZ planes and logical markers."""

from __future__ import annotations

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

MAPPED = "max-models-mapped-grid-1.0"


def _mapped(times: bool = True, markers_in: bool = True, **attrs) -> xr.Dataset:
    """A mapped-grid Dataset in the shared layout, built without plasma-data."""
    nfp = 2
    rho = np.linspace(0.0, 1.0, 4)
    theta = np.linspace(0.0, 2 * np.pi, 8, endpoint=False)
    zeta = np.linspace(0.0, 2 * np.pi / nfp, 3, endpoint=False)
    t = np.linspace(0.0, 1.0, 3) if times else None
    r, th, ph = np.meshgrid(rho, theta, zeta, indexing="ij")
    radius = 5.0 + 0.5 * r * np.cos(th)
    X = radius * np.cos(ph)
    Y = radius * np.sin(ph)
    Z = 0.5 * r * np.sin(th)
    shape = r.shape
    rng = np.random.default_rng(0)
    variables = {
        "mod_B": (("rho", "theta", "zeta"), 1.0 + r, {"units": "T"}),
        "B": (
            ("component", "rho", "theta", "zeta"),
            rng.normal(size=(3, *shape)),
            {"units": "T"},
        ),
        "potential": (
            ("t", "rho", "theta", "zeta"),
            rng.normal(size=(t.size, *shape)),
            {"units": "V"},
        )
        if times
        else ("rho", "theta", "zeta", rng.normal(size=shape), {"units": "V"}),
        "iota": (("rho",), 0.5 + rho, {"units": "1"}),
        "energy": (("t",), rng.uniform(size=t.size), {"units": "J"})
        if times
        else ((), 1.0, {"units": "J"}),
    }
    coords = {
        "rho": ("rho", rho, {"units": "1", "label": r"$\rho$"}),
        "theta": (
            "theta",
            theta,
            {"units": "rad", "period": 2 * np.pi, "label": r"$\theta$"},
        ),
        "zeta": (
            "zeta",
            zeta,
            {"units": "rad", "period": 2 * np.pi / nfp, "label": r"$\zeta$"},
        ),
        "X": (("rho", "theta", "zeta"), X, {"units": "m"}),
        "Y": (("rho", "theta", "zeta"), Y, {"units": "m"}),
        "Z": (("rho", "theta", "zeta"), Z, {"units": "m"}),
        "component": ("component", ["x", "y", "z"]),
    }
    global_attrs = {
        "Conventions": MAPPED,
        "nfp": nfp,
        "code": "test",
        "code_version": "0",
        "git_hash": "0",
        "parameters": "",
        "created": "2026-01-01T00:00:00+00:00",
        **attrs,
    }
    if times:
        coords["t"] = ("t", t, {"units": "s"})
    if markers_in:
        species = ["electrons", "ions"]
        count = 4
        sample_ids = np.broadcast_to(
            np.arange(count, dtype=np.int64), (len(species), count)
        ).copy()
        sample_ids[:, -1] = -1
        sample_shape = (len(species), count)
        vx = rng.normal(size=sample_shape)
        vx[:, -1] = np.nan
        samples = {
            "sample_id": (("species", "sample"), sample_ids, {"units": "1"}),
            "sample_rho": (
                ("species", "sample"),
                rng.uniform(size=sample_shape),
                {"units": "1"},
            ),
            "sample_theta": (
                ("species", "sample"),
                rng.uniform(0, 2 * np.pi, sample_shape),
                {"units": "rad"},
            ),
            "sample_zeta": (
                ("species", "sample"),
                rng.uniform(0, np.pi, sample_shape),
                {"units": "rad"},
            ),
            "sample_vx": (
                ("species", "sample"),
                vx,
                {"units": "m/s"},
            ),
            "sample_vy": (
                ("species", "sample"),
                rng.normal(size=sample_shape),
                {"units": "m/s"},
            ),
            "sample_vz": (
                ("species", "sample"),
                rng.normal(size=sample_shape),
                {"units": "m/s"},
            ),
            "sample_weight": (
                ("species", "sample"),
                np.ones(sample_shape),
                {"units": "1"},
            ),
        }
        variables.update(samples)
        coords["species"] = ("species", species)
        coords["sample"] = np.arange(count)
    return xr.Dataset(variables, coords=coords, attrs=global_attrs)


def test_mapped_grid_is_recognised_and_decorated():
    raw = _mapped()
    assert is_plasma_data(raw)
    assert plasma_data_kind(raw) == "mapped-grid"
    assert "max-models-mapped-grid" in CONVENTIONS
    ds = from_plasma_data(raw)
    assert ds["X"].attrs["units"] == "m"
    assert ds["X"].attrs["label"] == "$X$"
    assert ds["rho"].attrs["label"] == r"$\rho$"
    assert ds["mod_B"].attrs["label"] == "$|B|$"
    assert ds["mod_B"].attrs["long_name"] == "magnetic field strength"
    assert ds["theta"].attrs["period"] == 2 * np.pi
    assert ds.attrs["nfp"] == 2
    assert from_plasma_data(ds).identical(ds) or from_plasma_data(ds).equals(ds)


def test_raw_mapped_grid_plots_without_a_conversion():
    raw = _mapped()
    result = raw.mod_B.plasma.plot.slice(
        coords="physical", plane="RZ", zeta=0.0
    )
    assert result.ax is not None
    assert result.ax.get_xlabel().startswith("X") or result.ax.get_xlabel().startswith(
        "R"
    )
    logical = raw.mod_B.plasma.plot.slice(x="theta", y="rho", zeta=0.0)
    assert logical.ax is not None


def test_flux_coordinate_plots_and_analysis():
    ds = from_plasma_data(_mapped())
    plane = ds.mod_B.plasma.plot.slice(
        coords="physical",
        plane="RZ",
        zeta=0.0,
        overlays={"coordinate_lines": {"rho": 3, "theta": 4}},
    )
    assert plane.ax is not None
    surface = ds.mod_B.plasma.plot.slice(x="theta", y="zeta", rho=1.0, levels=4)
    assert surface.ax is not None
    gradient = ds.mod_B.plasma.analysis.gradient()
    assert "rho" in gradient.dims
    assert ds.mod_B.isel(rho=3).plasma.analysis.mode_spectrum().dims


def test_profiles_and_scalar_run_views():
    ds = from_plasma_data(_mapped())
    assert ds.iota.plasma.plot.lineout(rationals=4).ax is not None
    assert len(ds.plasma.plot.fields().axes) > 0
    assert len(ds.plasma.plot.scalars().axes) > 0
    assert len(ds.plasma.plot.overview().axes) > 0


def test_logical_markers_convert():
    raw = _mapped()
    converted = markers(raw, snapshot=-1)
    assert set(converted.variables) >= {
        "rho",
        "theta",
        "zeta",
        "vx",
        "vy",
        "vz",
        "weighting",
        "id",
        "species",
    }
    assert converted.sizes["marker"] == 6
    assert converted["rho"].dims == ("marker",)
    assert converted["rho"].attrs["label"] == r"$\rho$"
    result = converted.plasma.plot.phase_space(x="rho", v="vx", species="species")
    assert result.ax is not None
    auto = raw.plasma.plot.phase_space(x="rho", v="vx", species="species", t=-1)
    assert auto.ax is not None


def test_errors_and_versions():
    raw = _mapped()
    with pytest.raises(ValueError, match="X, Y and Z"):
        from_plasma_data(raw.drop_vars("Y"))
    newer = raw.copy()
    newer.attrs = {**raw.attrs, "Conventions": "max-models-mapped-grid-2.0"}
    with pytest.raises(ValueError, match="major 1"):
        from_plasma_data(newer)
    with pytest.raises(ValueError, match="not a plasma-data dataset"):
        from_plasma_data(xr.Dataset({"a": ("rho", [1.0])}))


def test_2d_mapped_grid_and_scalar_only():
    rho = np.linspace(0.0, 1.0, 4)
    theta = np.linspace(0.0, 2 * np.pi, 6, endpoint=False)
    r, t = np.meshgrid(rho, theta, indexing="ij")
    ds = from_plasma_data(
        xr.Dataset(
            {"phi": (("rho", "theta"), r * np.cos(t), {"units": "V"})},
            coords={
                "rho": ("rho", rho, {"units": "1"}),
                "theta": ("theta", theta, {"units": "rad", "period": 2 * np.pi}),
                "X": (("rho", "theta"), r * np.cos(t), {"units": "m"}),
                "Y": (("rho", "theta"), r * np.sin(t), {"units": "m"}),
                "Z": (("rho", "theta"), 0 * r, {"units": "m"}),
            },
            attrs={"Conventions": MAPPED},
        )
    )
    assert ds.phi.plasma.plot.slice(x="rho", y="theta").ax is not None
    scalar = from_plasma_data(
        xr.Dataset(
            {"energy": (("t",), [1.0, 2.0], {"units": "J"})},
            coords={"t": ("t", [0.0, 1.0], {"units": "s"})},
            attrs={"Conventions": MAPPED},
        )
    )
    assert scalar.plasma.plot.scalars().axes
    assert plasma_plots.from_plasma_data(scalar).equals(scalar)
