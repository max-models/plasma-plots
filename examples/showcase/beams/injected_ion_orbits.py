"""freeofcharge: orbits of injected ions

A neutral beam ionises in a tokamak: the fast ions it leaves follow the field, some round the torus, some trapped on bananas.

[freeofcharge](https://max-models.github.io/freeofcharge/) attenuates a 55 keV hydrogen beam along
straight lines through the plasma, samples where the atoms are ionised, and follows the guiding
centres of the ions in the field of a Solov'ev equilibrium ($R_0 = 3$ m, $a = 0.6$ m, 3 T). The film
shows them in the poloidal plane, each with the last stretch of its path. An ion with little
velocity along the field is reflected where the field grows, towards the inside of the torus, and
its orbit is a banana.

`orbits.plasma.plot.animation(x="R", y="z", color="classification", trail=...)` finds the class of
each orbit from the parallel velocity.
"""

import freeofcharge as foc
import numpy as np
import xarray as xr
from freeofcharge import orbits
from plasmacoll.constants import ATOMIC_MASS

import plasma_plots  # noqa: F401  (registers .plasma)

tokamak = foc.Equilibrium.solovev(3.0, 0.6, 1.5, 3.0, 1.2, wall_psi_n=1.3)
plasma = foc.Plasma.parabolic(5e19, 2e3, ions={"H": (1, 1, 1.0)})
origin, direction = foc.tangential_injection(1.6, 6.0)
beam = foc.NeutralBeam.gaussian(
    origin,
    direction,
    55e3,
    1e6,
    mass_number=1,
    width=0.12,
    divergence=0.01,
    markers=70,
    seed=1,
)
deposition = foc.deposit(beam, tokamak, plasma, step=0.01, births_per_marker=1, seed=2)
births = deposition.births
print(f"{100 * deposition.shine_through_fraction:.1f} % shines through")

field = orbits.orbit_field(tokamak, (128, 8, 128), box=((2.0, 3.9), (-1.25, 1.25)))
markers = orbits.guiding_centres(
    np.asarray(births.positions),
    np.asarray(births.velocities),
    np.asarray(births.weights),
    field,
    ATOMIC_MASS,
)
traces = orbits.trace_orbits(markers, field, 6e-5, samples=601, step=0.05)
traces = traces.rename(v_parallel="v_par").assign_coords(
    t=("t", 1e6 * traces.t.values, {"units": "µs"})
)

R, z = np.linspace(2.05, 3.65, 320), np.linspace(-1.0, 1.0, 400)
flux = xr.DataArray(
    tokamak.psi_normalized(*np.meshgrid(R, z, indexing="ij")),
    coords={"R": R, "z": z},
    dims=("R", "z"),
    attrs={"label": r"$\psi_n$", "units": "1"},
)
film = traces.plasma.plot.animation(
    x="R",
    y="z",
    color="classification",
    trail=60,
    background=flux.where(flux < 1.02),
    background_options={"cmap": "Greys", "vmax": 4, "levels": [0.2, 0.4, 0.6, 0.8, 1]},
    step=6,
    max_frames=60,
    s=14,
    backend="plotly",
)
for frame in film.fig.frames:
    frame.data[-1].marker.color = "#23364d"
film.fig.update_xaxes(range=[1.35, 4.65])
film.fig.update_yaxes(range=[-1.03, 1.03])
film.fig.show()
