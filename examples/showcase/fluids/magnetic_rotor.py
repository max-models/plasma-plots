"""fluidplasma: magnetic rotor

A dense disc spins in a magnetized plasma: the field lines wind up, and waves along them carry its rotation away.

[fluidplasma](https://max-models.github.io/fluidplasma/) solves ideal MHD in the plane with the
vector potential $A_z$ on the nodes, so the divergence of the field stays zero. This is the rotor of
Balsara and Spicer (1999): density 10 in the disc and 1 around it, 2 for the speed of its edge, and
a uniform field along $x$. The film shows the magnetic pressure: the field, wound up on both sides,
squeezes the disc into an oval.

`model.dataset()` is a labeled Dataset, so the frames are put together with `xarray.concat` and
drawn with `pressure.plasma.plot.animation(x="x", y="y")`.
"""

import numpy as np
import xarray as xr
from fluidplasma import MHD2D

import plasma_plots  # noqa: F401  (registers .plasma)

times = np.linspace(0, 0.15, 41)
model = MHD2D.rotor(160)
frames = [model.dataset()]
for start, end in zip(times[:-1], times[1:]):
    model.run(end - start)
    frames.append(model.dataset())
print(f"max |div B| dx = {model.divergence():.1e}")

run = xr.concat(frames, dim=xr.DataArray(times, dims="t", name="t"))
film = run.magnetic_pressure.plasma.plot.animation(
    x="x", y="y", cmap="inferno", equal_aspect=True, backend="plotly"
)
film.fig.update_xaxes(range=[0.12, 0.88])
film.fig.update_yaxes(range=[0.12, 0.88])
film.fig.show()
