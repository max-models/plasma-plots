"""DESC: around W7-X

The cross-section of the stellarator W7-X changes from a bean to a triangle and back within one of its five field periods.

[DESC](https://desc-docs.readthedocs.io) computes stellarator equilibria and ships W7-X as an
example. `plasma_plots.from_desc` evaluates its magnetic field on flux coordinates, as a labeled
Dataset with the positions attached. The film walks along the toroidal angle $\\zeta$, with the field
interpolated onto one grid in $R$ and $Z$: `b.plasma.plot.animation(x="R", y="Z", sweep="zeta")`.
The colour is the strength of the field: strong on the inside of the torus, weak on the outside.

More of DESC's equilibria are in the guide [DESC equilibria](/plasma-plots/guides/desc/).
"""

import warnings

import numpy as np
import xarray as xr
from matplotlib.path import Path
from scipy.interpolate import griddata

import plasma_plots

warnings.filterwarnings("ignore", module="desc")
import desc.examples  # noqa: E402

w7x = desc.examples.get("W7-X")
zeta = np.linspace(0, 2 * np.pi / w7x.NFP, 41)[:-1]
flux = plasma_plots.from_desc(w7x, ["|B|"], rho=16, theta=96, zeta=zeta)["|B|"]

R = np.linspace(4.4, 6.35, 132)
Z = np.linspace(-1.1, 1.1, 150)
grid = np.stack(np.meshgrid(R, Z, indexing="ij"), axis=-1)
frames = []
for k in range(len(zeta)):
    plane = flux.isel(zeta=k).transpose("rho", "theta")
    points = np.stack([np.hypot(plane.X, plane.Y), plane.Z], axis=-1)
    field = griddata(points.reshape(-1, 2), plane.values.ravel(), grid)
    inside = Path(points[-1]).contains_points(grid.reshape(-1, 2))
    frames.append(np.where(inside.reshape(field.shape), field, np.nan))
b = xr.DataArray(
    np.array(frames),
    coords={
        "zeta": ("zeta", np.degrees(zeta), {"label": r"$\zeta$", "units": "deg"}),
        "R": ("R", R, {"units": "m"}),
        "Z": ("Z", Z, {"units": "m"}),
    },
    dims=("zeta", "R", "Z"),
    attrs={"label": "$|B|$", "units": "T"},
)
film = b.plasma.plot.animation(
    x="R", y="Z", sweep="zeta", cmap="plasma", equal_aspect=True, backend="plotly"
)
film.fig.update_xaxes(range=[3.9, 6.94])
film.fig.update_yaxes(range=[-0.95, 0.95])
film.fig.show()
