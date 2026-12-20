"""Generate the figures of the "Polar plasma data" guide from a synthetic mapped-grid run."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import plasma_plots
from plasma_plots.plotting import save_figure

OUT = (
    Path(__file__).resolve().parents[1] / "docs" / "src" / "assets" / "figures"
)
OUT.mkdir(parents=True, exist_ok=True)


def synthetic_polar_run() -> xr.Dataset:
    """A small circular-torus mapped grid in plasma-data's mapped-grid layout."""
    nfp = 1
    rho = np.linspace(0.05, 1.0, 17)
    theta = np.linspace(0.0, 2 * np.pi, 48, endpoint=False)
    zeta = np.linspace(0.0, 2 * np.pi / nfp, 8, endpoint=False)
    t = np.linspace(0.0, 1.0, 5)
    R = 5.0 + 0.8 * rho[:, None, None] * np.cos(theta[None, :, None])
    Z = np.broadcast_to(
        -0.8 * rho[:, None, None] * np.sin(theta[None, :, None]),
        (rho.size, theta.size, zeta.size),
    )
    phi = zeta[None, None, :]
    X = R * np.cos(phi)
    Y = R * np.sin(phi)
    field = np.broadcast_to(
        1.0 + 0.25 * rho[:, None, None] * np.cos(theta[None, :, None]),
        (rho.size, theta.size, zeta.size),
    )
    mod_B = np.stack([field * (1.0 + 0.02 * np.cos(2 * ti)) for ti in t])
    rng = np.random.default_rng(0)
    count = 24
    marker_rho = rng.uniform(0.1, 0.95, count)
    marker_theta = rng.uniform(0.0, 2 * np.pi, count)
    marker_zeta = rng.uniform(0.0, 2 * np.pi, count)
    coords = {
        "t": ("t", t, {"units": "s"}),
        "rho": ("rho", rho, {"units": "1"}),
        "theta": ("theta", theta, {"units": "rad", "period": 2 * np.pi}),
        "zeta": ("zeta", zeta, {"units": "rad", "period": 2 * np.pi / nfp}),
        "X": (("rho", "theta", "zeta"), X, {"units": "m"}),
        "Y": (("rho", "theta", "zeta"), Y, {"units": "m"}),
        "Z": (("rho", "theta", "zeta"), Z, {"units": "m"}),
        "component": ("component", ["x", "y", "z"]),
        "species": ("species", ["ions"]),
    }
    variables = {
        "mod_B": (("t", "rho", "theta", "zeta"), mod_B, {"units": "T"}),
        "B": (
            ("t", "component", "rho", "theta", "zeta"),
            np.stack([mod_B, np.zeros_like(mod_B), 0.1 * mod_B], axis=1),
            {"units": "T"},
        ),
        "iota": (("rho",), 1.0 + 0.5 * rho**2, {"units": "1"}),
        "p": (("rho",), np.full_like(rho, 100.0), {"units": "Pa"}),
        "energy": (("t",), 1.0 + 0.01 * t, {"units": "J"}),
        "density": (
            ("t", "species", "rho", "theta", "zeta"),
            np.broadcast_to(
                (1.0 - 0.5 * rho[:, None, None])[None, None],
                (t.size, 1, rho.size, theta.size, zeta.size),
            ),
            {"units": "1/m^3"},
        ),
        "sample_id": (
            ("t", "species", "sample"),
            np.broadcast_to(np.arange(count), (t.size, 1, count)).copy(),
            {"units": "1"},
        ),
        "sample_rho": (
            ("t", "species", "sample"),
            np.broadcast_to(marker_rho, (t.size, 1, count)),
            {"units": "1"},
        ),
        "sample_theta": (
            ("t", "species", "sample"),
            np.broadcast_to(marker_theta, (t.size, 1, count)),
            {"units": "rad"},
        ),
        "sample_zeta": (
            ("t", "species", "sample"),
            np.broadcast_to(
                marker_zeta + 0.1 * t[:, None, None], (t.size, 1, count)
            ),
            {"units": "rad"},
        ),
        "sample_vx": (
            ("t", "species", "sample"),
            np.ones((t.size, 1, count)),
            {"units": "m/s"},
        ),
        "sample_vy": (
            ("t", "species", "sample"),
            np.ones((t.size, 1, count)),
            {"units": "m/s"},
        ),
        "sample_vz": (
            ("t", "species", "sample"),
            np.ones((t.size, 1, count)),
            {"units": "m/s"},
        ),
        "sample_weight": (
            ("t", "species", "sample"),
            np.ones((t.size, 1, count)),
            {"units": "1"},
        ),
    }
    ds = xr.Dataset(variables, coords=coords)
    ds = ds.assign_coords(sample=("sample", np.arange(count)))
    ds.attrs = {"Conventions": "max-models-mapped-grid-1.0", "nfp": nfp}
    return ds


def save(result, name: str) -> None:
    for path in save_figure(result, OUT / name, formats=("png",), dark=True):
        print(f"wrote {path}")
    plt.close(result.fig)


run = plasma_plots.from_plasma_data(synthetic_polar_run())
save(
    run.mod_B.isel(t=-1).plasma.plot.slice(
        x="rho",
        y="theta",
        zeta=0.0,
        coords="physical",
        plane="RZ",
        overlays={"coordinate_lines": {"rho": 4, "theta": 8}},
    ),
    "polar_poloidal",
)
save(
    run.mod_B.isel(t=-1).plasma.plot.surface_map(rho=0.6, iota=1.3, count=5),
    "polar_surface",
)
modes = run.mod_B.isel(t=-1).plasma.analysis.mode_spectrum()
save(abs(modes).isel(rho=-1).plasma.plot.slice(x="m", y="n"), "polar_modes")
markers = run.plasma.data.markers(snapshot=-1)
save(markers.plasma.plot.scatter(x="theta", y="rho"), "polar_markers")
