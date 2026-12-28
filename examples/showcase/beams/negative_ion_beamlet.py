"""beamtracer: negative-ion beamlet

H⁻ ions drawn from a plasma through three grids and accelerated to 20 keV, in the potential that beamtracer solves with their space charge.

[beamtracer](https://max-models.github.io/beamtracer/) traces the ions, deposits their charge and
solves for the potential in turn until the two agree. The beamlet is round, so the solution holds in
the plane of the axis $x$ and the radius $r$; the film shows it mirrored about the axis. The plasma
is on the left. The first grid holds it back, the second one, at 8 kV, extracts the ions and the
third one brings them to 20 kV. The geometry is illustrative, not a design.

The film is one call of plasma-plots on two labeled datasets, the potential and the ions:
`ions.plasma.plot.animation(x="x", y="r", background=potential)`. A steady solution has no time of
its own: each ion takes the time that its speed $\\sqrt{2 e (\\phi - \\phi_0) / m}$ needs along its
path, and new ions start all the time.
"""

import numpy as np
import xarray as xr
from beamtracer import BeamOptics
from beamtracer.examples.negative_ion_extraction_optics import (
    H_MINUS_MASS,
    BeamletCase,
    beamlet_config,
)
from matplotlib.path import Path
from scipy import constants

import plasma_plots  # noqa: F401  (registers .plasma)

case = BeamletCase(
    extraction_voltage=8e3, cell=0.2e-3, num_particles=80, electron_ratio=0.0
)
model = BeamOptics(beamlet_config(case).replace(save_trajectories=2)).run()
moments = model.beam_moments(case.exit_plane, "H-")
print(f"{model.stats['transmitted']} of {model.stats['launched']} ions get through")
print(f"{moments.mean_energy / 1e3:.1f} keV, {moments.rms_angle * 1e3:.0f} mrad rms")

# The potential over the whole plane, in mm and kV
half = model.potential_field.evaluate(name="potential", units="V")
mirrored = half.isel(y=slice(None, 0, -1))
potential = xr.concat([mirrored.assign_coords(y=-mirrored.y), half], dim="y").rename(
    y="r"
)
potential = (potential / 1e3).assign_coords(
    x=("x", 1e3 * potential.x.values, {"units": "mm"}),
    r=("r", 1e3 * potential.r.values, {"units": "mm"}),
)
potential = potential.transpose("x", "r")
potential.attrs.update(label=r"$\phi$", units="kV")

# The time of flight along every path, from the potential on it
speed_of_1_kv = np.sqrt(2e3 * constants.e / (H_MINUS_MASS * constants.atomic_mass))
paths = []
for path in model.trajectories:
    x, r = 1e3 * path[:, 0], 1e3 * path[:, 1]
    along = {"x": xr.DataArray(x, dims="s"), "r": xr.DataArray(r, dims="s")}
    # the last point lies a rounding error outside the mesh
    phi = potential.interp(along, kwargs={"fill_value": None}).values
    speed = speed_of_1_kv * np.sqrt(np.maximum(phi - phi[0], 0) + 1e-3)
    steps = 1e-3 * np.hypot(np.diff(x), np.diff(r))
    times = np.append(0, np.cumsum(steps / (0.5 * (speed[1:] + speed[:-1]))))
    paths.append((times, x, r))

# A steady stream: every path carries an ion at each of these phases of its flight
flight = max(times[-1] for times, _, _ in paths)
frames, ions_per_path = 40, 14
spacing = flight / ions_per_path
rng = np.random.default_rng(1)
markers = []
for side in (1, -1):
    for times, x, r in paths:
        offset = rng.uniform(0, spacing)
        for k in range(ions_per_path):
            age = offset + (k + np.arange(frames) / frames) * spacing
            markers.append(
                [
                    np.interp(age, times, values, right=np.nan)
                    for values in (x, side * r)
                ]
            )
x, r = np.moveaxis(np.array(markers), 1, 0)
ions = xr.Dataset(
    {
        "x": (("marker", "t"), x, {"label": "$x$", "units": "mm"}),
        "r": (("marker", "t"), r, {"label": "$r$", "units": "mm"}),
    },
    coords={"t": ("t", 1e9 * spacing * np.arange(frames) / frames, {"units": "ns"})},
).transpose("t", "marker")

# The grids, cut out of the potential
points = np.stack(np.meshgrid(potential.x, potential.r, indexing="ij"), axis=-1)
for grid in model.config.objects.values():
    for outline in grid.build().outlines():
        corners = Path(1e3 * np.transpose(outline))
        inside = corners.contains_points(points.reshape(-1, 2))
        solid = xr.DataArray(inside.reshape(points.shape[:2]), dims=("x", "r"))
        potential = potential.where(~solid)

film = ions.plasma.plot.animation(
    x="x",
    y="r",
    background=potential,
    background_options={"cmap": "magma", "vmax": 28},
    s=5,
    backend="plotly",
)
figure = film.fig
for drawing in (figure, *figure.frames):
    for trace in drawing.data:
        if trace.type == "scatter":
            trace.marker.color = "#d5f5ff"
figure.update_xaxes(range=[0, 24])
figure.update_yaxes(range=[-6, 6])
figure.show()
