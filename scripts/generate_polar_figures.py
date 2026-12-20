"""Generate the figures of the "Polar plasma plots" guide from a synthetic mapped-grid fixture.

The fixture is a Dataset in plasma-data's ``max-models-mapped-grid-1.0`` layout, so the script
needs neither Julia nor plasma-data. Run from the repository root::

    python scripts/generate_polar_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import plasma_plots  # noqa: E402
from plasma_plots.plotting import save_figure  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "src" / "assets" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

MAPPED = "max-models-mapped-grid-1.0"


def fixture() -> xr.Dataset:
    """A small stellarator-like mapped grid with |B|, iota and marker samples."""
    nfp = 2
    rho = np.linspace(0.0, 1.0, 17)
    theta = np.linspace(0.0, 2 * np.pi, 64, endpoint=False)
    zeta = np.linspace(0.0, 2 * np.pi / nfp, 24, endpoint=False)
    t = np.linspace(0.0, 1.0, 2)
    r, th, ph = np.meshgrid(rho, theta, zeta, indexing="ij")
    radius = 5.0 + 0.5 * r * np.cos(th) + 0.15 * r * np.cos(th - nfp * ph)
    X = radius * np.cos(ph)
    Y = radius * np.sin(ph)
    Z = 0.7 * r * np.sin(th)
    mod_b = 1.0 + 0.3 * r * np.cos(th) + 0.15 * r * np.cos(2 * th - nfp * ph)
    rng = np.random.default_rng(0)
    species = ["electrons", "ions"]
    count = 120
    sample_ids = np.broadcast_to(
        np.arange(count, dtype=np.int64), (len(species), count)
    ).copy()
    shape = (len(species), count)
    vx = rng.normal(scale=0.6, size=shape)
    vx[0] += 1.0
    ds = xr.Dataset(
        {
            "mod_B": (
                ("rho", "theta", "zeta"),
                mod_b,
                {
                    "units": "T",
                    "label": r"$|B|$",
                    "long_name": "magnetic field strength",
                },
            ),
            "iota": (
                ("rho",),
                0.7 + 0.4 * rho,
                {
                    "units": "1",
                    "label": r"$\iota$",
                    "long_name": "rotational transform",
                },
            ),
            "sample_id": (("species", "sample"), sample_ids, {"units": "1"}),
            "sample_rho": (
                ("species", "sample"),
                rng.uniform(0.05, 1.0, shape),
                {"units": "1"},
            ),
            "sample_theta": (
                ("species", "sample"),
                rng.uniform(0.0, 2 * np.pi, shape),
                {"units": "rad"},
            ),
            "sample_zeta": (
                ("species", "sample"),
                rng.uniform(0.0, np.pi, shape),
                {"units": "rad"},
            ),
            "sample_vx": (("species", "sample"), vx, {"units": "m/s"}),
            "sample_vy": (
                ("species", "sample"),
                rng.normal(scale=0.6, size=shape),
                {"units": "m/s"},
            ),
            "sample_vz": (
                ("species", "sample"),
                rng.normal(scale=0.6, size=shape),
                {"units": "m/s"},
            ),
            "sample_weight": (
                ("species", "sample"),
                np.ones(shape),
                {"units": "1"},
            ),
        },
        coords={
            "rho": ("rho", rho, {"units": "1", "label": r"$\rho$"}),
            "theta": (
                "theta",
                theta,
                {"units": "rad", "period": 2 * np.pi, "label": r"$\theta$"},
            ),
            "zeta": (
                "zeta",
                zeta,
                {
                    "units": "rad",
                    "period": 2 * np.pi / nfp,
                    "label": r"$\zeta$",
                },
            ),
            "t": ("t", t, {"units": "s"}),
            "species": ("species", species),
            "sample": np.arange(count),
            "X": (("rho", "theta", "zeta"), X, {"units": "m"}),
            "Y": (("rho", "theta", "zeta"), Y, {"units": "m"}),
            "Z": (("rho", "theta", "zeta"), Z, {"units": "m"}),
        },
        attrs={"Conventions": MAPPED, "nfp": nfp},
    )
    return ds


def save(result, filename):
    """Save a figure with a dark variant ``<stem>.dark.<ext>``."""
    stem, ext = filename.rsplit(".", 1)
    for path in save_figure(result, OUT / stem, formats=(ext,), dark=True):
        print(f"wrote {path}")
    plt.close(result.fig)


ds = plasma_plots.from_plasma_data(fixture())

save(
    ds.mod_B.plasma.plot.slice(
        coords="physical",
        plane="RZ",
        zeta=0.0,
        overlays={"coordinate_lines": {"rho": 4, "theta": 12}},
    ),
    "polar_plane.png",
)
save(
    ds.mod_B.plasma.plot.slice(x="theta", y="zeta", rho=0.8, levels=8),
    "polar_surface.png",
)
markers = ds.plasma.data.markers(snapshot=0)
save(
    markers.plasma.plot.phase_space(x="rho", v="vx", species="species"),
    "polar_markers.png",
)
save(ds.iota.plasma.plot.lineout(rationals=4), "polar_iota.png")
