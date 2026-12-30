"""Generate every general-purpose example figure embedded in the docs
(docs/src/assets/figures/).

Builds small, purely synthetic labeled xarray data and renders it with plasma_plots,
so the docs show real output of the actual plotting/analysis code rather than mockups,
without needing a struphy install at all. Most figures need only plasma_plots +
numpy/xarray/matplotlib; a few (marked below) need the optional ``pyvista`` extra
(``uv pip install -e ".[pyvista]"``) and a working off-screen rendering setup (see
``.github/workflows/docs.yml``).

The exceptions are the "MHD slab waves" guide, whose figures (``real_*.png``,
``real_plotly_*.json``) come from an actual struphy run -- see
``generate_real_example_figures.py`` -- and the "GVEC equilibria" guide (``gvec_*``), from real
GVEC equilibria -- see ``generate_gvec_figures.py``.

Run from the repo root: python scripts/generate_docs_figures.py
(or: make figures, which runs this and generate_real_example_figures.py)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import plasma_plots  # noqa: F401  (registers .plasma on DataArray/Dataset)
from plasma_plots.arrays import axis_label, value_label
from plasma_plots.plotting import (
    PlotResult,
    plot_convergence,
    plot_dispersion,
    plot_scalars,
    save_figure,
)

from web_figures import save_web_figure  # noqa: E402

DOCS = Path(__file__).resolve().parents[1] / "docs"
OUT = DOCS / "src" / "assets" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
# GIFs go in public/, not src/assets/: Astro's image pipeline (which processes
# everything under src/assets referenced from markdown) flattens animated
# GIFs to a single static frame. Files under public/ are served as-is.
PUBLIC_OUT = DOCS / "public" / "figures"
PUBLIC_OUT.mkdir(parents=True, exist_ok=True)
# Standalone interactive PyVista scenes (vtk.js inlined), loaded in an iframe by <PyVistaScene>.
PYVISTA_OUT = DOCS / "public" / "pyvista"
PYVISTA_OUT.mkdir(parents=True, exist_ok=True)


def field_array(name, label, unit, values, dims, coords):
    return xr.DataArray(
        values,
        dims=dims,
        coords=coords,
        name=name,
        attrs={"label": label, "units": unit},
    )


def save(result, filename):
    """Save a figure as ``filename``, with a dark variant ``<stem>.dark.<ext>`` for the theme's dark
    mode (an image only: a GIF is written as it is)."""
    stem, ext = str(filename).rsplit(".", 1)
    if ext == "gif":
        result.save(OUT / filename, close=True)
        print(f"wrote {OUT / filename}")
        return
    for path in save_figure(result, OUT / stem, formats=(ext,), dark=True):
        print(f"wrote {path}")
    fig = getattr(result, "fig", result)
    if isinstance(fig, matplotlib.figure.Figure):
        plt.close(fig)


def save_fig(fig, filename):
    save(PlotResult(fig), filename)


# =============================================================================
# Field plots: a wave packet orbiting the unit square
# =============================================================================
n_t, n_e1, n_e2 = 24, 96, 96
t = np.linspace(0.0, 2 * np.pi, n_t)
eta1 = np.linspace(0.0, 1.0, n_e1)
eta2 = np.linspace(0.0, 1.0, n_e2)
E1, E2 = np.meshgrid(eta1, eta2, indexing="ij")

radius = 0.28
center1 = 0.5 + radius * np.cos(t)
center2 = 0.5 + radius * np.sin(t)
sigma = 0.10

phi = np.empty((n_t, n_e1, n_e2))
for i in range(n_t):
    dist2 = (E1 - center1[i]) ** 2 + (E2 - center2[i]) ** 2
    phi[i] = np.exp(-dist2 / (2 * sigma**2)) * np.cos(10.0 * (E1 - center1[i]))

field = field_array(
    "phi",
    r"$\phi$",
    "a.u.",
    phi,
    ("t", "eta1", "eta2"),
    {"t": t, "eta1": eta1, "eta2": eta2},
)

save(field.plasma.plot.slice(x="eta1", y="eta2", t=-1), "slice.png")
save(
    field.plasma.plot.panels(x="eta1", y="eta2", nrows=2, ncols=3),
    "panels.png",
)
save(field.plasma.plot.lineout(x="eta1", t=-1, eta2=0.5), "lineout.png")

anim = field.plasma.plot.animation(x="eta1", y="eta2", step=2, interval=120)
anim_path = PUBLIC_OUT / "animation.gif"
anim.save(anim_path, writer="pillow", fps=8)
print(f"wrote {anim_path}")

# A solid-body rotation vector field on the same grid
vx = -(E2 - 0.5)
vy = E1 - 0.5
vector = field_array(
    "v",
    r"$\mathbf{v}$",
    "a.u.",
    np.stack(
        [
            np.broadcast_to(vx, (n_t, n_e1, n_e2)),
            np.broadcast_to(vy, (n_t, n_e1, n_e2)),
        ],
        axis=1,
    ),
    ("t", "component", "eta1", "eta2"),
    {"t": t, "eta1": eta1, "eta2": eta2},
)
save(
    vector.plasma.plot.vector(
        x="eta1", y="eta2", components=(0, 1), stride=6, t=-1
    ),
    "vector.png",
)

# A 3-D scalar blob for the orthogonal-slices and volume renders
n3 = 40
e1_3, e2_3, e3_3 = (np.linspace(0.0, 1.0, n3) for _ in range(3))
E1_3, E2_3, E3_3 = np.meshgrid(e1_3, e2_3, e3_3, indexing="ij")
blob = np.exp(
    -((E1_3 - 0.5) ** 2 + (E2_3 - 0.5) ** 2 + (E3_3 - 0.5) ** 2)
    / (2 * 0.15**2)
)
volume_data = field_array(
    "n",
    "$n$",
    "a.u.",
    blob,
    ("eta1", "eta2", "eta3"),
    {"eta1": e1_3, "eta2": e2_3, "eta3": e3_3},
)
save(volume_data.plasma.plot.volume_slices(), "volume_slices.png")

try:
    import pyvista as pv

    pv.OFF_SCREEN = True

    physical = volume_data.assign_coords(
        X=(("eta1", "eta2", "eta3"), E1_3),
        Y=(("eta1", "eta2", "eta3"), E2_3),
        Z=(("eta1", "eta2", "eta3"), E3_3),
    )
    plotter = physical.plasma.plot.volume(cmap="viridis")
    plotter.camera_position = "iso"
    plotter.screenshot(str(OUT / "volume.png"))
    plotter.close()
    print(f"wrote {OUT / 'volume.png'}")
except Exception as exc:  # pragma: no cover - optional, environment-dependent
    print(
        f"skipped volume.png (PyVista unavailable or headless rendering failed): {exc}"
    )


# =============================================================================
# Time series, growth/damping rates, and run comparisons
# =============================================================================
tt = np.linspace(0.0, 6.0, 200)
rate = 0.6
en_phi = np.exp(rate * tt) / (1.0 + 0.02 * np.exp(rate * tt)) + 1e-3 * np.cos(
    20 * tt
)
en_tot = 1.0 + 0.02 * (1.0 - np.exp(-0.5 * tt)) + 2e-3 * np.sin(15 * tt)

energy = field_array("en_phi", r"$e_\phi$", "J", en_phi, ("t",), {"t": tt})
total = field_array("en_tot", r"$e_{tot}$", "J", en_tot, ("t",), {"t": tt})

save(
    energy.plasma.plot.timeseries(fit=(0.0, 2.0), title="Field energy growth"),
    "timeseries_growth.png",
)
save(
    plot_scalars({"en_phi": energy, "en_tot": total}, logy=False),
    "scalars.png",
)

with plasma_plots.figure(2, 1, sharex=True) as composed:
    energy.plasma.plot.timeseries(fit=(0.0, 2.0), ax=composed[0])
    total.plasma.analysis.drift().plasma.plot.timeseries(
        logy=False, ax=composed[1]
    )
save(composed, "composed_energies.png")


def oscillating_energy(rate=-0.3, omega=3.0):
    time = np.linspace(0.0, 20.0, 4001)
    values = np.exp(2 * rate * time) * np.cos(omega * time) ** 2 + 1e-12
    return field_array("energy", r"$e$", "J", values, ("t",), {"t": time})


damped = oscillating_energy()
envelope = damped.plasma.analysis.envelope()
fit = damped.plasma.analysis.damping_rate(amplitude=True)
fig, ax = plt.subplots()
ax.plot(damped.t, damped, lw=0.8, label="energy")
ax.plot(envelope.t, envelope, "o", ms=3, color="C1", label="envelope peaks")
ax.plot(
    fit.time,
    fit.fitted,
    "--",
    color="C2",
    label=rf"fit: $\gamma$ = {fit.rate:.3f}",
)
ax.set(
    xlabel=axis_label(damped, "t"),
    ylabel=value_label(damped),
    title="Damping rate from the envelope",
)
ax.legend(fontsize="small")
save_fig(fig, "damping.png")

# the frequency of a damped oscillation from its zero crossings
t_osc = np.linspace(0.0, 30.0, 301)
probe_osc = field_array(
    "E",
    "$E_x$",
    "a.u.",
    np.exp(-0.06 * t_osc) * np.cos(1.3 * t_osc + 0.4),
    ("t",),
    {"t": t_osc},
)
fit_osc = probe_osc.plasma.analysis.oscillation_frequency()
shown_osc = probe_osc.plasma.plot.timeseries(
    logy=False, title=f"zero crossings: ω = {fit_osc.omega:.4f} (exact 1.3)"
)
shown_osc.ax.plot(
    fit_osc.times,
    np.zeros_like(fit_osc.times),
    "o",
    ms=5,
    mfc="none",
    label="zero crossings",
)
shown_osc.ax.legend(fontsize="small")
save(shown_osc, "oscillation_frequency.png")

run_a = field_array(
    "en_phi", r"$e_\phi$", "J", np.exp(0.55 * tt), ("t",), {"t": tt}
)
run_b = field_array(
    "en_phi", r"$e_\phi$", "J", np.exp(0.62 * tt), ("t",), {"t": tt}
)
save(
    run_a.plasma.plot.compare(run_b, mode="difference"),
    "compare_difference.png",
)
save(run_a.plasma.plot.compare(run_b, mode="ratio"), "compare_ratio.png")


# =============================================================================
# Diagnostics: norm, drift, relative error
# =============================================================================
decaying_field = field * xr.DataArray(
    1.0 / (1.0 + 0.4 * t), dims=("t",), coords={"t": t}
)
decaying_field.attrs = dict(field.attrs)
norm_t = decaying_field.plasma.analysis.norm()
save(
    norm_t.plasma.plot.lineout(x="t", title="Field norm decaying in time"),
    "norm.png",
)

save(
    total.plasma.analysis.drift().plasma.plot.lineout(
        x="t", title="Drift from the initial value"
    ),
    "drift.png",
)

en_cons = field_array(
    "en_tot",
    r"$e_{tot}$",
    "J",
    1.0 + 2e-4 * tt + 3e-5 * np.sin(30 * tt),
    ("t",),
    {"t": tt},
)
save(
    en_cons.plasma.analysis.relative_error().plasma.plot.lineout(
        x="t", title="Relative energy conservation error"
    ),
    "relative_error.png",
)


# =============================================================================
# Particles: a growing bump-on-tail distribution
# =============================================================================
n_tp, n_e1p, n_v1p = 20, 48, 160
tp = np.linspace(0.0, 5.0, n_tp)
e1p = np.linspace(0.0, 1.0, n_e1p)
v1p = np.linspace(-4.0, 4.0, n_v1p)
TP, E1P, V1P = np.meshgrid(tp, e1p, v1p, indexing="ij")

bulk = np.exp(-(V1P**2) / 2.0)
beam_amplitude = 0.1 + 0.7 * TP / tp[-1]
beam = beam_amplitude * np.exp(-((V1P - 3.0) ** 2) / (2 * 0.4**2))
f = (bulk + beam) * (1.0 + 0.15 * np.cos(2 * np.pi * E1P))

distribution = field_array(
    "f",
    "$f$",
    "a.u.",
    f,
    ("t", "eta1", "v1"),
    {"t": tp, "eta1": e1p, "v1": v1p},
)

save(distribution.plasma.plot.slice(x="eta1", y="v1", t=-1), "phase_space.png")

moments = distribution.plasma.analysis.velocity_moments()
final = moments.isel(t=-1)
fig, axes = plt.subplots(
    3, 1, figsize=(6.5, 8.5), sharex=True, layout="constrained"
)
for ax, name in zip(axes, ("density", "mean_v1", "variance_v1")):
    array = final[name]
    ax.plot(array.eta1, array)
    ax.set(ylabel=value_label(array), title=array.attrs.get("label", name))
axes[-1].set_xlabel(axis_label(array, "eta1"))
save_fig(fig, "velocity_moments.png")

averaged = distribution.plasma.analysis.spatial_average()
save(
    averaged.plasma.plot.slice(
        x="t", y="v1", title="Velocity distribution averaged over space"
    ),
    "spatial_average.png",
)


# =============================================================================
# Marker trajectories (the per-quantity orbits Dataset)
# =============================================================================
n_steps, n_markers = 80, 24
s = np.linspace(0.0, 4 * np.pi, n_steps)
rng = np.random.default_rng(0)
radii = 0.2 + 0.15 * rng.random(n_markers)
phases = rng.uniform(0, 2 * np.pi, n_markers)
pitch = 0.15 + 0.1 * rng.random(n_markers)

X = radii[None, :] * np.cos(s[:, None] + phases[None, :])
Y = radii[None, :] * np.sin(s[:, None] + phases[None, :])
Z = pitch[None, :] * s[:, None] / (2 * np.pi)

orbits = xr.Dataset(
    {
        "x": (("t", "marker"), X),
        "y": (("t", "marker"), Y),
        "z": (("t", "marker"), Z),
    },
    coords={"t": s, "marker": np.arange(n_markers)},
    attrs={"product": "orbits", "label": "marker orbits"},
)
save(orbits.plasma.plot.trajectories(show_paths=True), "trajectories.png")
marker_orbits = (
    orbits  # `orbits` becomes plasma_plots.theory.orbits further down
)

# A cloud of Lagrangian particles (e.g. an SPH gas expansion), colored by a
# tracer they carry -- their own initial radius.
n_particles = 400
rng_p = np.random.default_rng(2)
angle = rng_p.uniform(0, 2 * np.pi, n_particles)
radius0 = rng_p.rayleigh(0.15, n_particles)
tracer = radius0.copy()
expansion = 2.2
x_p = expansion * radius0 * np.cos(angle)
y_p = expansion * radius0 * np.sin(angle)
cloud = xr.Dataset(
    {
        "x": ("marker", x_p),
        "y": ("marker", y_p),
        "density": ("marker", np.exp(-(radius0**2) / (2 * 0.15**2))),
    },
    coords={"marker": np.arange(n_particles)},
    attrs={"label": "Expanding particle cloud"},
)
save(
    cloud.plasma.plot.scatter(x="x", y="y", color="density"),
    "marker_scatter.png",
)

# Marker orbits overlaid on a background field (a Poincare-style diagnostic):
# a potential well with a few near-circular confined orbits at different radii.
n_bg = 96
e1_bg, e2_bg = np.linspace(0.0, 1.0, n_bg), np.linspace(0.0, 1.0, n_bg)
E1_BG, E2_BG = np.meshgrid(e1_bg, e2_bg, indexing="ij")
well = field_array(
    "phi",
    r"$\phi$",
    "a.u.",
    np.exp(-((E1_BG - 0.5) ** 2 + (E2_BG - 0.5) ** 2) / (2 * 0.2**2)),
    ("eta1", "eta2"),
    {"eta1": e1_bg, "eta2": e2_bg},
)
n_orbit_steps, n_confined = 60, 6
s_orbit = np.linspace(0.0, 2 * np.pi, n_orbit_steps)
radii_orbit = np.linspace(0.15, 0.3, n_confined)
phases_orbit = rng_p.uniform(0, 2 * np.pi, n_confined)
orbit_e1 = 0.5 + radii_orbit[None, :] * np.cos(
    s_orbit[:, None] + phases_orbit[None, :]
)
orbit_e2 = 0.5 + radii_orbit[None, :] * np.sin(
    s_orbit[:, None] + phases_orbit[None, :]
)
confined_orbits = xr.Dataset(
    {"eta1": (("t", "marker"), orbit_e1), "eta2": (("t", "marker"), orbit_e2)},
    coords={"t": s_orbit, "marker": np.arange(n_confined)},
)
save(
    well.plasma.plot.overlay_orbits(confined_orbits, x="eta1", y="eta2"),
    "orbit_overlay.png",
)


# =============================================================================
# Diagnostics: a convergence study
# =============================================================================
sizes = np.array([8.0, 16.0, 32.0, 64.0, 128.0])
first_order = 0.4 / sizes
second_order = 0.4 / sizes**2
resolution = {"n": ("n", sizes, {"long_name": "resolution"})}
scheme_a = xr.DataArray(
    first_order, dims="n", coords=resolution, name="scheme A"
)
scheme_b = xr.DataArray(
    second_order, dims="n", coords=resolution, name="scheme B"
)
save(scheme_a.plasma.plot.convergence(scheme_b), "convergence.png")


# =============================================================================
# Diagnostics: a dispersion relation
# =============================================================================
# A few Langmuir-like modes obeying the Bohm-Gross relation omega^2 = 1 + 3k^2,
# each launched as a standing wave (both +k and -k components), plus noise.
n_t_disp, n_x_disp, length = 500, 128, 2 * np.pi
t_disp = np.linspace(0.0, 60.0, n_t_disp)
x_disp = np.linspace(0.0, length, n_x_disp, endpoint=False)
X_DISP, T_DISP = np.meshgrid(x_disp, t_disp)


def bohm_gross(k):
    return np.sqrt(1.0 + 3.0 * k**2)


rng_disp = np.random.default_rng(3)
wave = np.zeros_like(X_DISP)
for k in (2.0, 3.0, 4.0, 5.0):
    omega_k = bohm_gross(k)
    wave += np.cos(k * X_DISP - omega_k * T_DISP) + np.cos(
        k * X_DISP + omega_k * T_DISP
    )
wave += 0.05 * rng_disp.standard_normal(wave.shape)

dispersive_field = field_array(
    "phi",
    r"$\phi$",
    "a.u.",
    wave,
    ("t", "eta1"),
    {"t": t_disp, "eta1": x_disp},
)
save(
    dispersive_field.plasma.plot.dispersion(
        branches={"Bohm-Gross": bohm_gross}, kmax=7, omega_max=12
    ),
    "dispersion.png",
)

# Broadband light waves, omega = |k|, both ways along z: a straight branch, fitted without theory
rng_light = np.random.default_rng(0)
t_light, z_light = (
    np.arange(400) * 0.05,
    np.linspace(0.0, 20.0, 128, endpoint=False),
)
T_light, Z_light = np.meshgrid(t_light, z_light, indexing="ij")
light_values = np.zeros_like(T_light)
for n_light in range(1, 40):
    k_light = 2 * np.pi * n_light / 20
    for sign in (1, -1):
        light_values += rng_light.normal() * np.cos(
            k_light * Z_light
            + sign * k_light * T_light
            + rng_light.uniform(0, 2 * np.pi)
        )
e_x = xr.DataArray(
    light_values,
    dims=("t", "z"),
    coords={"t": t_light, "z": z_light},
    name="E_x",
    attrs={"label": "$E_x$"},
)
light_spectrum = e_x.plasma.analysis.dispersion(dim="z")
light_fits = light_spectrum.plasma.analysis.fit_branches(n_branches=1)
save(
    light_spectrum.plasma.plot.dispersion(
        kmin=0,
        branches={"light, ω = k": lambda k: k},
        fits=light_fits,
        dynamic_range=12,
        omega_max=25,
    ),
    "dispersion_fits.png",
)


# =============================================================================
# A Plotly figure built by hand from .plasma.data (the Selecting data guide; needs
# `uv pip install plotly`): figure JSON for the docs' <PlotlyFigure> component
# of the starlight theme, which loads plotly.js when the figure scrolls into view. The
# backend="plotly" versions of the plots are written at the end of this script.
# =============================================================================
try:
    import plotly.express as px

    def save_plotly(fig, filename, *, width=560, height=440):
        # a web figure for the theme's <PlotlyFigure>; width/height give its aspect ratio
        fig.update_layout(width=width, height=height)
        save_web_figure(PlotResult(fig), filename)

    selected = field.plasma.data.slice(x="eta1", y="eta2", t=-1)
    fig = px.imshow(
        selected.transpose("eta2", "eta1"),
        x=selected.eta1,
        y=selected.eta2,
        origin="lower",
        color_continuous_scale="viridis",
    )
    fig.update_layout(xaxis_title="eta1", yaxis_title="eta2")
    save_plotly(fig, "plotly_slice")
except Exception as exc:  # pragma: no cover - optional, environment-dependent
    print(f"skipped plotly_slice.json (plotly unavailable): {exc}")


# =============================================================================
# Spectral analysis: plasma_plots.spectral / spectral_plots
#
# A synthetic toroidal Alfven eigenmode (TAE) in a sixth of a hollow torus, with the
# parameters of Struphy's TAE tutorial: r = 0.1 + 0.9*eta1, q = 1.71 + 0.16 r^2,
# n0 = 1 - 0.8 r^2, B0 = 3, R0 = 10, harmonics m = 10, 11 with n = 6 (one per sector).
# Coupled m = 10/11 harmonics peaked either side of r* = 0.5 oscillate at the gap
# frequency and grow slowly; a continuum-damped m = 10 oscillation sits at r = 0.8.
# =============================================================================
from plasma_plots import spectral_plots as spp  # noqa: E402
from plasma_plots.spectral import (
    cross_spectrum,
    filter_time,  # noqa: E402
    matrix_pencil,
)

R0_tae, B0_tae, n_tae = 10.0, 3.0, 6


def q_tae(r):
    return 1.71 + 0.16 * np.asarray(r) ** 2


def vA_tae(r):
    return B0_tae / np.sqrt(1.0 - 0.8 * np.asarray(r) ** 2)


def alfven_continuum(r, m, n):
    """The uncoupled shear-Alfven continuum of harmonic (m, n), as for plot_continuous_spectrum."""
    return {"shear_Alfvén": vA_tae(r) / R0_tae * np.abs(n - m / q_tae(r))}


omega_tae = float(vA_tae(0.5) / (2 * q_tae(0.5) * R0_tae))
omega_continuum = float(alfven_continuum(0.8, 10, n_tae)["shear_Alfvén"])
s1, s2, s3 = np.linspace(0, 1, 28), np.linspace(0, 1, 49), np.linspace(0, 1, 9)
S1, S2, S3 = np.meshgrid(s1, s2, s3, indexing="ij")
r_tae = 0.1 + 0.9 * S1
t_tae = np.arange(300) * 2.0
rng_tae = np.random.default_rng(7)
tae_snapshots = []
for ti in t_tae:
    helical10 = 2 * np.pi * (10 * S2 - S3)
    helical11 = 2 * np.pi * (11 * S2 - S3)
    snapshot = np.exp(0.003 * ti) * (
        np.exp(-(((r_tae - 0.45) / 0.1) ** 2))
        * np.cos(helical10 - omega_tae * ti)
        + 0.8
        * np.exp(-(((r_tae - 0.56) / 0.1) ** 2))
        * np.cos(helical11 - omega_tae * ti + 0.3)
    ) + 0.6 * np.exp(-0.004 * ti) * np.exp(
        -(((r_tae - 0.8) / 0.04) ** 2)
    ) * np.cos(helical10 - omega_continuum * ti)
    tae_snapshots.append(
        snapshot + 0.02 * rng_tae.standard_normal(snapshot.shape)
    )
phi_tae = field_array(
    "phi",
    r"$\phi$",
    "a.u.",
    np.stack(tae_snapshots),
    ("t", "eta1", "eta2", "eta3"),
    {"t": t_tae, "eta1": s1, "eta2": s2, "eta3": s3},
)
radius_of = lambda eta1: 0.1 + 0.9 * eta1  # noqa: E731

band_tae = phi_tae.plasma.analysis.filter_time(
    dims=("eta1", "eta2", "eta3"), pad_bins=3
)
save(
    phi_tae.plasma.plot.power_spectrum(
        peaks=2,
        band=band_tae,
        frequencies={"TAE gap-centre estimate": omega_tae},
        omega_max=0.5,
        title="Power spectrum, averaged over the torus sector",
    ),
    "spectral_power.png",
)
save(
    phi_tae.plasma.plot.filtered(band_tae, eta1=0.4, eta2=0.0, eta3=0.0),
    "spectral_filtered.png",
)
save(
    phi_tae.plasma.plot.mode_amplitudes(top=2, fit=(100.0, 500.0)),
    "spectral_mode_amplitudes.png",
)
save(
    phi_tae.plasma.plot.mode_map(t=-1, m_range=(0, 16), n_range=(-3, 3)),
    "spectral_mode_map.png",
)
save(
    phi_tae.plasma.plot.radial_power(
        x_of=radius_of,
        xlabel=r"$r/a$",
        continuum=(alfven_continuum, [(10, n_tae), (11, n_tae)]),
        omega_max=0.3,
    ),
    "spectral_radial_power.png",
)
peaks_tae = phi_tae.plasma.analysis.spectral_peaks(n_peaks=2, window="hann")
omega_measured = float(peaks_tae.omega_refined[0])
save(
    phi_tae.plasma.plot.mode_profiles(
        omega_measured, x_of=radius_of, xlabel=r"$r/a$", top=2
    ),
    "spectral_mode_profiles.png",
)

# The TAE period is ~66: a run to t = 20 covers a third of it, below the first FFT bin.
t_short = np.arange(21) * 1.0
probe_short = field_array(
    "phi",
    r"$\phi$ at $r_*$",
    "a.u.",
    np.exp(0.003 * t_short) * np.cos(omega_tae * t_short + 0.4)
    + 1e-3 * rng_tae.standard_normal(21),
    ("t",),
    {"t": t_short},
)
save(probe_short.plasma.plot.pencil_fit(n_modes=1), "spectral_pencil.png")

# An energetic-particle-like mode chirping down in frequency, beside a steady mode
t_chirp = np.arange(1600) * 0.5
omega_chirp = 0.3 - 0.15 * t_chirp / t_chirp[-1]
chirp = field_array(
    "phi",
    r"$\phi$",
    "a.u.",
    np.sin(np.cumsum(omega_chirp) * 0.5) + 0.5 * np.cos(0.1 * t_chirp),
    ("t",),
    {"t": t_chirp},
)
save(
    chirp.plasma.plot.spectrogram(length=200.0, step=10.0, omega_max=0.45),
    "spectral_spectrogram.png",
)

# A standing shear-Alfven wave: velocity and magnetic perturbation a quarter period apart
z_wave = np.linspace(0.02, np.pi / 2 - 0.02, 24)
t_wave = np.arange(512) * 0.25
omega_wave = 2 * np.pi * 16 / 128
noise = rng_tae.normal(0, 0.15, (2, 512, 24))
u_wave = field_array(
    "u",
    "$u_x$",
    "a.u.",
    np.cos(z_wave)[None] * np.sin(omega_wave * t_wave)[:, None] + noise[0],
    ("t", "eta3"),
    {"t": t_wave, "eta3": z_wave},
)
b_wave = field_array(
    "b",
    "$b_x$",
    "a.u.",
    np.sin(z_wave)[None] * np.cos(omega_wave * t_wave)[:, None] + noise[1],
    ("t", "eta3"),
    {"t": t_wave, "eta3": z_wave},
)
save(
    u_wave.plasma.plot.cross_spectrum(b_wave, dims="eta3", omega_max=1.5),
    "spectral_cross.png",
)


# =============================================================================
# Run-level tools from struphy's TAE_example_Shrut branch: energy budgets,
# profiles at several times, mode profiles at one time, orbit projections
# =============================================================================
from plasma_plots.plotting import plot_energy_budget  # noqa: E402

# An energetic-particle drive: the wave grows while the energetic ions lose the same energy
t_en = np.linspace(0.0, 60.0, 301)
wave = (
    1e-3 * np.exp(0.08 * t_en) / (1 + 1e-3 * (np.exp(0.08 * t_en) - 1) / 0.2)
)
wiggle = 0.5 + 0.5 * np.cos(2 * 0.3 * t_en)
budget = xr.Dataset(
    {
        "en_U": ("t", wave * wiggle),
        "en_B": ("t", wave * (1 - wiggle) * 0.9),
        "en_p": ("t", wave * (1 - wiggle) * 0.1),
        "en_fv": ("t", 1.0 - 0.8 * (wave - wave[0])),
        "en_fB": ("t", 0.5 - 0.2 * (wave - wave[0])),
    },
    coords={"t": t_en},
)
budget["en_tot"] = sum(
    budget[name] for name in ("en_U", "en_B", "en_p", "en_fv", "en_fB")
) * (1 + 2e-6 * t_en / 60)
save(
    plot_energy_budget(
        budget,
        groups={
            "wave": ["en_U", "en_B", "en_p"],
            "energetic ions": ["en_fv", "en_fB"],
        },
    ),
    "energy_budget.png",
)

# Radial profiles of the synthetic TAE at a few times, and its harmonics at the last time
save(
    phi_tae.plasma.plot.profiles(
        x="eta1",
        at=[0, 100, 200, 299],
        x_of=radius_of,
        xlabel=r"$r/a$",
        eta2=0.0,
        eta3=0.0,
    ),
    "profiles.png",
)
save(
    phi_tae.plasma.plot.mode_profiles(
        t=-1, scale=(1, 6), x_of=radius_of, xlabel=r"$r/a$", top=2
    ),
    "mode_profiles_snapshot.png",
)

# Guiding-centre-like orbits in a torus: passing markers circle the axis, trapped ones bounce
# Initial (v_par, mu) from a Maxwellian; markers inside the cone v_par^2 < 2 mu dB/B bounce
rng_orb = np.random.default_rng(11)
n_gc, t_gc = 60, np.linspace(0, 80, 400)[:, None]
r_gc, th_gc = (
    rng_orb.uniform(0.2, 0.8, n_gc),
    rng_orb.uniform(0, 2 * np.pi, n_gc),
)
v0_gc, mu0_gc = rng_orb.normal(0.0, 1.0, n_gc), rng_orb.exponential(0.5, n_gc)
trapped_gc = v0_gc**2 < 2 * mu0_gc * 0.6
bounce_gc = 0.2 * t_gc + th_gc
v_par_gc = np.where(
    trapped_gc,
    v0_gc * np.cos(0.2 * t_gc),
    v0_gc * (1 - 0.3 * np.sin(0.2 * t_gc) ** 2),
)
theta_gc = th_gc + np.where(
    trapped_gc,
    1.2 * np.sin(bounce_gc) - 1.2 * np.sin(th_gc),
    0.25 * np.sign(v0_gc) * t_gc,
)
R_gc = 3.0 + (
    r_gc + 0.06 * np.where(trapped_gc, np.sin(bounce_gc), 0)
) * np.cos(theta_gc)
phi_gc = 0.1 * t_gc
x_gc, y_gc = R_gc * np.cos(phi_gc), R_gc * np.sin(phi_gc)
z_gc = (r_gc + 0.06 * np.where(trapped_gc, np.sin(bounce_gc), 0)) * np.sin(
    theta_gc
)
mu_gc = np.broadcast_to(mu0_gc, x_gc.shape) * (1 + 1e-7 * np.sin(t_gc))
for arr in (x_gc, y_gc, z_gc, v_par_gc):
    arr[300:, 1] = 0.0  # one marker leaves the domain
mu_gc = mu_gc.copy()
mu_gc[300:, 1] = 0.0
orbits_gc = xr.Dataset(
    {
        "x": (("t", "marker"), x_gc),
        "y": (("t", "marker"), y_gc),
        "z": (("t", "marker"), z_gc),
        "v_par": (("t", "marker"), v_par_gc, {"label": r"$v_\parallel$"}),
        "mu": (("t", "marker"), mu_gc, {"label": r"$\mu$"}),
    },
    coords={"t": t_gc[:, 0], "marker": np.arange(n_gc)},
)
e1_b, e2_b = np.linspace(0, 1, 5), (np.arange(64) + 0.5) / 64
E1_b, E2_b = np.meshgrid(e1_b, e2_b, indexing="ij")
boundary_field = field_array(
    "b",
    "b",
    "",
    np.ones((5, 64, 1)),
    ("eta1", "eta2", "eta3"),
    {"eta1": e1_b, "eta2": e2_b, "eta3": [0.0]},
).assign_coords(
    X=(
        ("eta1", "eta2", "eta3"),
        (3.0 + (0.1 + 0.9 * E1_b) * np.cos(2 * np.pi * E2_b))[..., None],
    ),
    Y=(("eta1", "eta2", "eta3"), np.zeros((5, 64, 1))),
    Z=(
        ("eta1", "eta2", "eta3"),
        ((0.1 + 0.9 * E1_b) * np.sin(2 * np.pi * E2_b))[..., None],
    ),
)
save(orbits_gc.plasma.plot.orbit_classification(), "orbit_classification.png")
save(
    orbits_gc.plasma.plot.poloidal(boundary=boundary_field),
    "orbits_poloidal.png",
)

# The shear-Alfven continua of the TAE harmonics, with the frequency measured above
from plasma_plots.plotting import plot_continuous_spectrum  # noqa: E402

save(
    plot_continuous_spectrum(
        alfven_continuum,
        np.linspace(0.1, 1.0, 300),
        [(10, n_tae), (11, n_tae)],
        frequencies={"measured TAE frequency": omega_measured},
        xlabel=r"$r/a$",
        title="Shear-Alfvén continua of the m = 10, 11 harmonics",
    ),
    "continuous_spectrum.png",
)
save(orbits_gc.plasma.plot.quantities(markers=4), "orbits_quantities.png")
# the orbits moving in the poloidal plane over flux surfaces, colored by class, with trails
e1_s = np.linspace(0, 1, 12)
E1_s, E2_s = np.meshgrid(e1_s, e2_b, indexing="ij")
psi_gc = (
    field_array(
        "psi",
        r"$\psi$",
        "a.u.",
        ((0.1 + 0.9 * E1_s) ** 2)[..., None],
        ("eta1", "eta2", "eta3"),
        {"eta1": e1_s, "eta2": e2_b, "eta3": [0.0]},
    )
    .assign_coords(
        X=(
            ("eta1", "eta2", "eta3"),
            (3.0 + (0.1 + 0.9 * E1_s) * np.cos(2 * np.pi * E2_s))[..., None],
        ),
        Y=(("eta1", "eta2", "eta3"), np.zeros((12, 64, 1))),
        Z=(
            ("eta1", "eta2", "eta3"),
            ((0.1 + 0.9 * E1_s) * np.sin(2 * np.pi * E2_s))[..., None],
        ),
    )
    .isel(eta3=0)
)
orbit_movie = dict(
    x="R",
    y="z",
    color="classification",
    trail=60,
    paths=True,
    max_frames=80,
    background=psi_gc,
    background_options={"levels": 6, "fill": False, "cmap": "Greys"},
)
animation_gc = orbits_gc.plasma.plot.animation(**orbit_movie)
animation_gc.save(PUBLIC_OUT / "orbits_animation.gif", writer="pillow", fps=10)
print(f"wrote {PUBLIC_OUT / 'orbits_animation.gif'}")


# =============================================================================
# Tools for the struphy-hub examples: contour lines, markers over fields and in
# motion, marker paths, side-by-side animations, gradients, relative modes
# =============================================================================
def unit_square(
    values,
    n1,
    n2,
    *,
    t=None,
    name="f",
    label="f",
    scale=(1.0, 1.0),
    offset=(0.0, 0.0),
):
    """A (t,) eta1, eta2, flat eta3 field on a rectangle x = offset + scale * eta."""
    e1, e2 = (np.arange(n1) + 0.5) / n1, (np.arange(n2) + 0.5) / n2
    E1, E2 = np.meshgrid(e1, e2, indexing="ij")
    X, Y = offset[0] + scale[0] * E1, offset[1] + scale[1] * E2
    dims = (
        ("eta1", "eta2", "eta3")
        if t is None
        else ("t", "eta1", "eta2", "eta3")
    )
    coords = {"eta1": e1, "eta2": e2, "eta3": [0.0]}
    if t is not None:
        coords["t"] = t
    coords.update(
        {
            n: (("eta1", "eta2", "eta3"), c[..., None])
            for n, c in zip("XYZ", (X, Y, 0 * X))
        }
    )
    return (
        field_array(name, label, "a.u.", values[..., None], dims, coords),
        X,
        Y,
    )


# Diocotron-like: a charged ring in an annulus, whose m = 4 interface wave grows
ring_t = np.linspace(0.0, 20.0, 41)
a1, a2 = 48, 96
r1, th1 = (np.arange(a1) + 0.5) / a1, (np.arange(a2) + 0.5) / a2
R1, TH1 = np.meshgrid(0.1 + 0.9 * r1, 2 * np.pi * th1, indexing="ij")
ring_values = np.stack(
    [
        np.exp(
            -(
                (
                    (
                        R1
                        - 0.55
                        - 0.05
                        * np.exp(0.25 * (ti - 20))
                        * np.cos(4 * TH1 - 0.3 * ti)
                        - 0.01 * np.exp(0.1 * (ti - 20)) * np.cos(3 * TH1)
                    )
                    / 0.08
                )
                ** 4
            )
        )
        for ti in ring_t
    ]
)
e1r, e2r = r1, th1
ring = field_array(
    "n",
    "$n$",
    "a.u.",
    ring_values[..., None],
    ("t", "eta1", "eta2", "eta3"),
    {"t": ring_t, "eta1": e1r, "eta2": e2r, "eta3": [0.0]},
).assign_coords(
    X=(("eta1", "eta2", "eta3"), (R1 * np.cos(TH1))[..., None]),
    Y=(("eta1", "eta2", "eta3"), (R1 * np.sin(TH1))[..., None]),
    Z=(("eta1", "eta2", "eta3"), np.zeros((a1, a2, 1))),
)
save(
    ring.plasma.plot.slice(
        coords="physical",
        plane="XY",
        t=-1,
        eta3=0,
        levels=[0.2],
        cmap="viridis",
        title="Charge density with the interface n = 0.2",
    ),
    "contour_interface.png",
)
save(
    # at the outer interface, where the wave moves the edge (a radial average would cancel it)
    ring.isel(eta3=0)
    .sel(eta1=0.59, method="nearest")
    .plasma.plot.mode_amplitudes(
        dims="eta2", names="m", relative=True, top=3, fit=(8.0, 20.0)
    ),
    "relative_modes.png",
)

# Dam-break-like: a column of fluid markers collapses to the right; its density follows
rng_db = np.random.default_rng(5)
n_db = 900
x0_db, y0_db = rng_db.uniform(0.0, 0.3, n_db), rng_db.uniform(0.0, 0.6, n_db)
t_db = np.linspace(0.0, 3.0, 31)
spread = 1 / (1 + np.exp(-3 * (t_db - 1.5)))  # 0 -> 1
x_db = x0_db[None] + (x0_db[None] / 0.3 * 0.65 + 0.05) * spread[:, None]
y_db = (
    y0_db[None] * (1 - 0.72 * spread[:, None])
    + 0.02 * np.sin(8 * x_db) * spread[:, None]
)
dam = xr.Dataset(
    {"x": (("t", "marker"), x_db), "y": (("t", "marker"), y_db)},
    coords={"t": t_db, "marker": np.arange(n_db)},
    attrs={"label": "fluid markers"},
)
g1, g2 = (np.arange(40) + 0.5) / 40, (np.arange(40) + 0.5) / 40
G1, G2 = np.meshgrid(g1, g2, indexing="ij")
kernel_width = 0.04
dam_density = np.stack(
    [
        np.exp(
            -((G1[..., None] - x_db[i]) ** 2 + (G2[..., None] - y_db[i]) ** 2)
            / (2 * kernel_width**2)
        ).sum(-1)
        / (n_db * 2 * np.pi * kernel_width**2)
        for i in range(len(t_db))
    ]
)
dam_field, _, _ = unit_square(
    dam_density, 40, 40, t=t_db, name="n", label="$n$"
)
save(
    dam.plasma.plot.scatter(
        x="x",
        y="y",
        color="x",
        color_at=0,
        t=-1,
        s=5,
        cmap="plasma",
        background=dam_field.isel(eta3=0),
        background_options={"cmap": "Blues"},
    ),
    "markers_over_density.png",
)
animation_db = dam.plasma.plot.animation(
    x="x",
    y="y",
    color="x",
    color_at=0,
    s=5,
    cmap="plasma",
    background=dam_field.isel(eta3=0),
    background_options={"cmap": "Blues"},
)
animation_db.save(PUBLIC_OUT / "markers_animation.gif", writer="pillow", fps=8)
print(f"wrote {PUBLIC_OUT / 'markers_animation.gif'}")

# Beltrami-like: markers circulating along the streamlines of psi = sin(2 pi x) sin(2 pi y)
n_bs = 64
psi, XB, YB = unit_square(
    np.zeros((n_bs, n_bs)),
    n_bs,
    n_bs,
    name="psi",
    label=r"$\psi$",
    offset=(-0.5, -0.5),
)
psi = psi.copy(
    data=(np.sin(2 * np.pi * XB) * np.sin(2 * np.pi * YB))[..., None]
    / (2 * np.pi)
)


def cellular_velocity(p):
    x_, y_ = p[..., 0], p[..., 1]
    return np.stack(
        [
            np.sin(2 * np.pi * x_) * np.cos(2 * np.pi * y_),
            -np.cos(2 * np.pi * x_) * np.sin(2 * np.pi * y_),
        ],
        axis=-1,
    )


starts = np.column_stack(
    [np.linspace(0.28, 0.46, 6), np.full(6, 0.25)]
)  # from a cell centre outwards
starts = np.vstack([starts, rng_db.uniform(-0.45, 0.45, (26, 2))])
t_bs, dt_bs = np.linspace(0, 3, 301), 0.01
path = [starts]
for _ in range(len(t_bs) - 1):  # RK4
    p0 = path[-1]
    k1 = cellular_velocity(p0)
    k2 = cellular_velocity(p0 + 0.5 * dt_bs * k1)
    k3 = cellular_velocity(p0 + 0.5 * dt_bs * k2)
    k4 = cellular_velocity(p0 + dt_bs * k3)
    path.append(p0 + dt_bs * (k1 + 2 * k2 + 2 * k3 + k4) / 6)
path = np.array(path)
beltrami = xr.Dataset(
    {
        "x": (("t", "marker"), path[..., 0]),
        "y": (("t", "marker"), path[..., 1]),
    },
    coords={"t": t_bs, "marker": np.arange(path.shape[1])},
)
save(
    beltrami.plasma.plot.paths(
        near=[tuple(p) for p in starts[:6]],
        background=psi.isel(eta3=0),
        background_options={
            "levels": 12,
            "fill": False,
            "cmap": "Greys",
            "title": "Marker paths over the streamlines",
        },
    ),
    "marker_paths.png",
)

# Hasegawa-Wakatani-like: drift-wave eddies that give way to a zonal flow
L_hw, n_hw = 20.0, 64
t_hw = np.linspace(0.0, 30.0, 31)
hw_e = (np.arange(n_hw) + 0.5) / n_hw
HX, HY = np.meshgrid(L_hw * hw_e, L_hw * hw_e, indexing="ij")
kx0, ky0 = 2 * np.pi / L_hw, 2 * np.pi / L_hw
rng_hw = np.random.default_rng(2)
modes_hw = [
    (
        rng_hw.integers(1, 5),
        rng_hw.integers(1, 5),
        rng_hw.uniform(0, 2 * np.pi),
        rng_hw.uniform(0.3, 1.0),
    )
    for _ in range(12)
]
phi_values, omega_values, n_values = [], [], []
for ti in t_hw:
    zonal_amp, wave_amp = 0.6 * np.tanh(ti / 12), np.exp(-ti / 25)
    phi_t = zonal_amp * np.sin(kx0 * 2 * HX)
    omega_t = -zonal_amp * (2 * kx0) ** 2 * np.sin(kx0 * 2 * HX)
    n_t = 0.3 * zonal_amp * np.sin(kx0 * 2 * HX)
    for mx, my, phase, amp in modes_hw:
        wave = np.cos(mx * kx0 * HX + my * ky0 * HY - 0.4 * my * ti + phase)
        phi_t = phi_t + wave_amp * amp * 0.3 * wave
        omega_t = (
            omega_t
            - wave_amp * amp * 0.3 * ((mx * kx0) ** 2 + (my * ky0) ** 2) * wave
        )
        n_t = n_t + wave_amp * amp * 0.3 * np.cos(
            mx * kx0 * HX + my * ky0 * HY - 0.4 * my * ti + phase + 0.5
        )
    phi_values.append(phi_t)
    omega_values.append(omega_t)
    n_values.append(n_t)
phi_hw, _, _ = unit_square(
    np.array(phi_values),
    n_hw,
    n_hw,
    t=t_hw,
    name="phi",
    label=r"$\phi$",
    scale=(L_hw, L_hw),
)
omega_hw = phi_hw.copy(data=np.array(omega_values)[..., None]).rename("omega")
omega_hw.attrs.update(label=r"$\omega$")
density_hw = phi_hw.copy(data=np.array(n_values)[..., None]).rename("n")
density_hw.attrs.update(label="$n$")
animation_hw = omega_hw.plasma.plot.animation(
    coords="physical",
    plane="XY",
    eta3=0,
    alongside=[density_hw],
    cmap="RdBu_r",
    symmetric=True,
    robust=True,
)
animation_hw.save(
    PUBLIC_OUT / "fields_side_by_side.gif", writer="pillow", fps=6
)
print(f"wrote {PUBLIC_OUT / 'fields_side_by_side.gif'}")

# Recipe: the E x B kinetic energy of drift waves and of the zonal flow, from gradient()
grad_phi = phi_hw.plasma.analysis.gradient()
total_energy = 0.5 * (grad_phi.sel(component=[0, 1]) ** 2).sum(
    "component"
).mean(("eta1", "eta2", "eta3"))
zonal = xr.zeros_like(phi_hw) + phi_hw.mean(
    "eta2"
)  # keeps the X, Y coordinates
grad_zonal = zonal.plasma.analysis.gradient()
zonal_energy = 0.5 * (grad_zonal.sel(component=[0, 1]) ** 2).sum(
    "component"
).mean(("eta1", "eta2", "eta3"))
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
ax.stackplot(
    t_hw,
    (total_energy - zonal_energy).values,
    zonal_energy.values,
    labels=[r"drift waves ($k_y \neq 0$)", r"zonal flow ($k_y = 0$)"],
    colors=["#168aad", "#f08a4b"],
    alpha=0.85,
)
ax.set(
    xlabel="$t$",
    ylabel=r"$\frac{1}{2}\langle|\nabla\phi|^2\rangle$",
    title="E×B kinetic energy",
)
ax.legend(loc="upper right", fontsize="small")
save_fig(fig, "zonal_energy.png")


# =============================================================================
# Comparing with theory (from the survey of all struphy-hub examples): exact
# curves over time series and profiles, errors, mode projections, traced
# dispersion branches, overlays on slices, orbit grids
# =============================================================================
from plasma_plots.plotting import plot_measured_vs_theory  # noqa: E402

# A damped standing Langmuir wave, as in the Landau-damping examples; project_mode picks its
# amplitude out of the field, and the exact envelope goes over it
gamma_ld, omega_ld, k_ld = 0.15, 1.4, 1
x_ld = (np.arange(64) + 0.5) / 64
t_ld = np.linspace(0.0, 25.0, 251)
rng_ld = np.random.default_rng(11)
e_ld = field_array(
    "e1",
    "$E_x$",
    "a.u.",
    0.1
    * np.exp(-gamma_ld * t_ld)[:, None]
    * np.cos(omega_ld * t_ld)[:, None]
    * np.sin(2 * np.pi * k_ld * x_ld)[None]
    + 2e-3 * rng_ld.standard_normal((251, 64)),
    ("t", "eta1"),
    {"t": t_ld, "eta1": x_ld},
)
amplitude_ld = e_ld.plasma.analysis.project_mode(dim="eta1", number=k_ld)
amplitude_ld.attrs.update(label=r"$\hat E_{k=1}$")
save(
    amplitude_ld.plasma.plot.timeseries(
        logy=False,
        reference={
            "$\\pm 0.1\\,e^{-\\gamma t}$": lambda t: (
                0.1 * np.exp(-gamma_ld * t)
            ),
            "_lower": lambda t: -0.1 * np.exp(-gamma_ld * t),
        },
        title="Mode k = 1 of the field against the exact envelope",
    ),
    "reference_timeseries.png",
)

# A diffusing Gaussian whose numerical diffusion coefficient is 10 % too large
D_exact, D_run = 0.01, 0.011
x_hd = np.linspace(0.0, 1.0, 101)
t_hd = np.linspace(0.0, 2.0, 41)


def heat_kernel(x, t, D=D_exact, width=0.05):
    s2 = width**2 + 2 * D * t
    return width / np.sqrt(s2) * np.exp(-((x - 0.5) ** 2) / (2 * s2))


heat = field_array(
    "T",
    "$T$",
    "a.u.",
    heat_kernel(x_hd[None], t_hd[:, None], D_run),
    ("t", "eta1"),
    {"t": t_hd, "eta1": x_hd},
)
save(
    heat.plasma.plot.profiles(
        x="eta1",
        at=[0, 10, 20, 40],
        reference={"exact": heat_kernel},
        title="Temperature profiles and the exact solution",
    ),
    "profiles_exact.png",
)
animation_hd = heat.plasma.plot.line_animation(
    reference={"exact": heat_kernel}, step=2
)
animation_hd.save(PUBLIC_OUT / "line_animation.gif", writer="pillow", fps=8)
print(f"wrote {PUBLIC_OUT / 'line_animation.gif'}")
# the same with the peak temperature below, the run's against the exact one
peak_hd = heat.max("eta1").rename("peak")
peak_hd.attrs = {"label": "peak of the run", "units": "a.u."}
exact_peak_hd = xr.DataArray(
    heat_kernel(0.5, t_hd),
    dims="t",
    coords={"t": t_hd},
    name="exact",
    attrs={"label": "exact peak", "units": "a.u."},
)
animation_hc = heat.plasma.plot.line_animation(
    reference={"exact": heat_kernel},
    alongside=[[peak_hd, exact_peak_hd]],
    step=2,
)
animation_hc.save(
    PUBLIC_OUT / "line_animation_companions.gif", writer="pillow", fps=8
)
print(f"wrote {PUBLIC_OUT / 'line_animation_companions.gif'}")
# a coordinate in physical units: the unit interval is 2 m long
heat_m = heat.plasma.analysis.map_coordinate("eta1", 2.0, name="x", units="m")
save(
    heat_m.plasma.plot.profiles(
        x="x", at=[0, 20, 40], title="Temperature over x in meters"
    ),
    "profiles_meters.png",
)
errors_hd = xr.Dataset(
    {
        "rms": heat.plasma.analysis.error(heat_kernel, relative=True),
        "max": heat.plasma.analysis.error(
            heat_kernel, norm="max", relative=True
        ),
    }
)
fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
for name, series in errors_hd.items():
    ax.plot(t_hd, series, label=f"relative {name} error")
ax.set(xlabel="$t$", ylabel="error", title="Error against the exact solution")
ax.legend()
save_fig(fig, "error_in_time.png")

# The Bohm-Gross branch, traced in the dispersion diagram and compared with the theory
spectrum_bg = plasma_plots.analysis.power_spectrum(dispersive_field)
traced_bg = spectrum_bg.plasma.analysis.trace_branch(
    bohm_gross, window=0.2, k_range=(1.5, 5.5)
).dropna("k")
save(
    dispersive_field.plasma.plot.dispersion(
        branches={"Bohm-Gross": bohm_gross},
        frequencies={"plasma frequency": 1.0},
        points={"traced": traced_bg},
        kmax=7,
        omega_max=12,
    ),
    "dispersion_traced.png",
)
save(
    plot_measured_vs_theory(
        traced_bg.omega,
        {"Bohm-Gross": bohm_gross, "cold plasma": lambda k: 1.0 + 0 * k},
        xlabel="$k$",
        ylabel=r"$\omega$",
        title="Traced frequencies against theory",
    ),
    "measured_vs_theory.png",
)

# Magnetic islands: |B| with the flux function's contours, its O- and X-points and the grid
n_is = 96
b_is, XI, YI = unit_square(
    np.zeros((n_is, n_is)), n_is, n_is, scale=(2 * np.pi, 2 * np.pi)
)
flux_exact = -np.cos(YI) - 0.3 * np.cos(XI)
b_is = xr.DataArray(
    np.stack([np.sin(YI), -0.3 * np.sin(XI), 0 * XI])[
        ..., None
    ],  # B = (dA/dy, -dA/dx, 0)
    dims=("component", "eta1", "eta2", "eta3"),
    coords={"component": [0, 1, 2], **b_is.coords},
    name="B",
    attrs={"label": "B"},
)
flux_is = b_is.plasma.analysis.flux_function()
strength = np.sqrt((b_is**2).sum("component")).rename("absB")
strength.attrs.update(label="$|B|$")
save(
    strength.plasma.plot.slice(
        coords="physical",
        plane="XY",
        eta3=0,
        cmap="magma",
        overlays={
            "contours_of": flux_is,
            "contour_levels": 14,
            "contour_color": "w",
            "boundary": True,
            "points": {
                "O-point": (np.pi, np.pi),
                "X-points": ([0.05, 2 * np.pi - 0.05], [np.pi, np.pi]),
            },
        },
        title="|B| with flux surfaces from flux_function()",
    ),
    "overlay_flux.png",
)

# A wave packet on a space-time map, with the line it should follow
x_wp = (np.arange(128) + 0.5) / 128
t_wp = np.linspace(0.0, 1.5, 61)
packet = field_array(
    "phi",
    r"$\phi$",
    "a.u.",
    np.exp(-((x_wp[None] - 0.2 - 0.4 * t_wp[:, None]) ** 2) / 0.003)
    * np.cos(60 * (x_wp[None] - 0.5 * t_wp[:, None])),
    ("t", "eta1"),
    {"t": t_wp, "eta1": x_wp},
)
save(
    packet.plasma.plot.slice(
        x="eta1",
        y="t",
        cmap="RdBu_r",
        symmetric=True,
        overlays={
            "lines": {"group velocity 0.4": lambda x: (x - 0.2) / 0.4},
            "line_color": "k",
        },
        title="Wave packet moving at the group velocity",
    ),
    "overlay_spacetime.png",
)

# Individual guiding-center orbits side by side, with their invariants and bounce periods
save(
    orbits_gc.plasma.plot.orbit_grid(
        markers=8, ncols=4, boundary=boundary_field
    ),
    "orbit_grid.png",
)

# Selecting data: the ring's last slice and a radial cut from .plasma.data, drawn with plain
# matplotlib, with the densest point and the ring's extent found on the selected arrays
last = ring.plasma.data.slice(coords="physical", plane="XY", t=-1, eta3=0)
cut = ring.plasma.data.lineout(x="eta1", t=-1, eta2=0.3, eta3=0)
radius = 0.1 + 0.9 * cut.eta1
densest = last.isel(last.argmax(...))
fig, (ax_map, ax_cut) = plt.subplots(
    2, 1, figsize=(6.5, 8.5), layout="constrained", height_ratios=(1.5, 1)
)
filled = ax_map.contourf(last.X, last.Y, last, levels=12, cmap="viridis")
ax_map.plot(float(densest.X), float(densest.Y), "w*", ms=12, label="maximum")
angle = 2 * np.pi * float(cut.eta2)
ax_map.plot(
    radius * np.cos(angle), radius * np.sin(angle), "w--", lw=1.2, label="cut"
)
ax_map.set(
    aspect="equal",
    xlabel="X",
    ylabel="Y",
    title="data.slice(...) drawn with contourf",
)
ax_map.legend(
    loc="lower left", fontsize="small", facecolor="0.25", labelcolor="w"
)
fig.colorbar(filled, ax=ax_map, label="$n$")
ax_cut.plot(radius, cut, color="#168aad")
inside = radius.where(cut >= 0.2)
ax_cut.axvspan(
    float(inside.min()),
    float(inside.max()),
    color="#f08a4b",
    alpha=0.25,
    label="n ≥ 0.2",
)
ax_cut.set(xlabel="r", ylabel="$n$", title="data.lineout(...) along the cut")
ax_cut.legend(fontsize="small")
save_fig(fig, "data_selection.png")


# =============================================================================
# Theory: plasma_plots.theory, the analytic results to compare runs against
# =============================================================================
from plasma_plots.theory import (
    exact,
    kinetic,
    numerics,  # noqa: E402
    orbits,
    slab,
    waves,
)

# Landau damping of Langmuir waves: the kinetic root against Bohm-Gross and the weak-damping formula
k_th = np.linspace(0.1, 0.6, 101)
root = kinetic.langmuir(k_th)
weak = kinetic.landau_damping_weak(k_th)
fig, (ax_w, ax_g) = plt.subplots(
    2, 1, figsize=(6.5, 7), sharex=True, layout="constrained"
)
ax_w.plot(k_th, root.real, label="kinetic root, langmuir()")
ax_w.plot(k_th, kinetic.bohm_gross(k_th).real, "--", label="Bohm–Gross")
ax_w.set(ylabel=r"$\omega/\omega_p$", title="Frequency")
ax_g.semilogy(k_th, -root.imag, label="kinetic root")
ax_g.semilogy(k_th, -weak.imag, "--", label="weak-damping formula")
ax_g.set(
    xlabel=r"$k\lambda_D$",
    ylabel=r"$-\gamma/\omega_p$",
    title="Landau damping rate",
    ylim=(1e-8, 1),
)
for ax in (ax_w, ax_g):
    ax.legend(fontsize="small")
save_fig(fig, "theory_landau.png")

# The workflow: theory functions as branches= of a measured dispersion diagram (a synthetic field
# of damped Langmuir waves at a few wavenumbers)
L_th, n_th = 20 * np.pi, 256
x_th = np.linspace(0, L_th, n_th, endpoint=False)
t_th = np.linspace(0, 80, 800)
langmuir_field = np.zeros((t_th.size, n_th))
for mode in range(1, 11):  # k = 0.1 ... 1
    k_mode = 2 * np.pi * mode / L_th
    w_mode = kinetic.langmuir(k_mode)
    langmuir_field += np.exp(w_mode.imag * t_th)[:, None] * np.cos(
        k_mode * x_th[None] - w_mode.real * t_th[:, None]
    )
e_th = field_array(
    "e1",
    "$E_x$",
    "a.u.",
    langmuir_field,
    ("t", "eta1"),
    {"t": t_th, "eta1": x_th},
)
save(
    e_th.plasma.plot.dispersion(
        branches={
            "kinetic": kinetic.langmuir,
            "Bohm–Gross": kinetic.bohm_gross,
        },
        kmax=1.1,
        omega_max=2.5,
        title="Theory as branches=: Langmuir waves",
    ),
    "theory_dispersion.png",
)

# Instabilities: bump-on-tail and two-stream growth rates, and the Weibel instability
k_bot = np.linspace(0.05, 0.5, 120)
k_ts = np.linspace(0.05, 1.2, 120)
fig, (ax_e, ax_m) = plt.subplots(2, 1, figsize=(6.5, 7), layout="constrained")
ax_e.plot(
    k_bot,
    kinetic.bump_on_tail(k_bot).imag,
    label="bump-on-tail ($n_b$ = 0.1, $v_b$ = 4.5)",
)
ax_e.plot(
    k_ts,
    kinetic.two_stream(k_ts, beam_speed=1.0, thermal_speed=0.1).imag,
    label="two-stream, warm",
)
ax_e.plot(
    k_ts,
    kinetic.two_stream_cold(k_ts, beam_speed=1.0).imag,
    "--",
    label="two-stream, cold",
)
ax_e.axhline(0, color="k", lw=0.8)
ax_e.set(
    xlabel=r"$k\lambda_D$",
    ylabel=r"$\gamma/\omega_p$",
    title="Electrostatic instabilities",
    ylim=(-0.05, 0.4),
)
k_wb = np.linspace(0.05, 2.2, 120)
for anisotropy in (2.0, 4.0, 6.0):
    ax_m.plot(
        k_wb,
        kinetic.weibel(
            k_wb, anisotropy=anisotropy, parallel_thermal_speed=0.1
        ).imag,
        label=rf"$T_\perp/T_\parallel$ = {anisotropy:g}",
    )
ax_m.axhline(0, color="k", lw=0.8)
ax_m.set(
    xlabel=r"$kc/\omega_p$",
    ylabel=r"$\gamma/\omega_p$",
    title="Weibel instability",
    ylim=(-0.02, None),
)
for ax in (ax_e, ax_m):
    ax.legend(fontsize="small")
save_fig(fig, "theory_instabilities.png")

# MHD and cold-plasma waves: the Friedrichs diagram, and cold-plasma branches at 45°
theta_f = np.linspace(0, 2 * np.pi, 361)
speeds = waves.magnetosonic_speeds(theta_f, alfven_speed=1.0, sound_speed=0.6)
fig = plt.figure(figsize=(6.5, 8.5), layout="constrained")
ax_f = fig.add_subplot(2, 1, 1, projection="polar")
for name, style in (("fast", "-"), ("shear Alfvén", "--"), ("slow", ":")):
    ax_f.plot(theta_f, np.abs(speeds[name]), style, label=name)
ax_f.set_title(r"Phase speeds, $c_s/v_A$ = 0.6 ($\mathbf{B}$ along 0°)")
ax_f.legend(fontsize="small", loc="lower left", bbox_to_anchor=(-0.15, -0.12))
ax_c = fig.add_subplot(2, 1, 2)
plasma = waves.electron_ion(
    plasma_frequency=1.0, cyclotron_frequency=0.6, mass_ratio=25
)
k_cp = np.linspace(0.01, 4, 300)
for name, omega in waves.cold_plasma_waves(k_cp, np.pi / 4, plasma).items():
    ax_c.plot(k_cp, omega.real, label=name)
ax_c.plot(k_cp, k_cp, "k:", lw=0.8, label=r"$\omega = ck$")
ax_c.set(
    xlabel=r"$kc/\omega_{pe}$",
    ylabel=r"$\omega/\omega_{pe}$",
    ylim=(0, 3),
    title=r"Cold plasma at 45°, $m_i/m_e$ = 25",
)
ax_c.legend(fontsize="x-small", ncol=2)
save_fig(fig, "theory_waves.png")

# Hall MHD along B, and the toroidal Alfvén continuum with its TAE gap
fig, (ax_h, ax_t) = plt.subplots(2, 1, figsize=(6.5, 7), layout="constrained")
k_h = np.linspace(0.01, 4, 200)
for name, omega in waves.hall_mhd_parallel(
    k_h, alfven_speed=1.0, ion_inertial_length=1.0
).items():
    ax_h.plot(k_h, omega.real, label=name)
ax_h.plot(k_h, k_h, "k:", lw=0.8, label=r"ideal MHD, $\omega = kv_A$")
ax_h.set(
    xlabel=r"$k d_i$",
    ylabel=r"$\omega/\Omega_i$",
    ylim=(0, 6),
    title="Hall MHD along B",
)
ax_h.legend(fontsize="small")
r_t = np.linspace(0.05, 1.0, 400)
R0_t = 5.0
q_t = lambda r: 1.0 + r**2  # noqa: E731
for m_t in (1, 2):
    ax_t.plot(
        r_t,
        waves.alfven_continuum(r_t, m=m_t, n=-1, q=q_t, major_radius=R0_t).real
        * R0_t,
        label=f"m = {m_t}",
    )
ax_t.axhline(
    waves.tae_frequency(1.5, major_radius=R0_t) * R0_t,
    color="k",
    lw=0.8,
    ls="--",
    label="TAE frequency, q = 1.5",
)
ax_t.set(
    xlabel="r/a",
    ylabel=r"$\omega R_0/v_A$",
    ylim=(0, 0.8),
    title="Alfvén continua, n = −1, q = 1 + r²",
)
ax_t.legend(fontsize="x-small")
save_fig(fig, "theory_continuum.png")

# Drift waves: Hasegawa-Wakatani growth rates
ky_hw = np.linspace(0.05, 3, 200)
fig, ax = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
for alpha in (0.1, 1.0, 5.0):
    ax.plot(
        ky_hw,
        waves.hasegawa_wakatani(ky_hw, adiabaticity=alpha, gradient=1.0)[
            "drift wave"
        ].imag,
        label=rf"$\alpha$ = {alpha:g}",
    )
ax.set(
    xlabel=r"$k_y\rho_s$",
    ylabel=r"$\gamma/\Omega_i$",
    title=r"Hasegawa–Wakatani drift waves, $\kappa$ = 1",
)
ax.legend(fontsize="small")
save_fig(fig, "theory_drift_waves.png")

# Slab ITG: growth of the fastest mode against k_y, following it from one k_y to the next
ky_itg = np.linspace(0.05, 1.2, 24)
wave = 2 * np.pi / 20
fig, ax = plt.subplots(figsize=(6.5, 3.8), layout="constrained")
for k_parallel in (0.005, 0.01, 0.015):
    growth, guesses = [], None
    for ky in ky_itg:
        modes = slab.slab_modes(
            ky,
            k_parallel,
            density=lambda x: 1 + 0.1 * np.cos(wave * x),
            ion_temperature=lambda x: 1 + 0.7 * np.cos(wave * x),
            length=20.0,
            points=64,
            guesses=guesses,
        )
        growth.append(modes[0].growth_rate)
        guesses = [mode.omega for mode in modes[:4]]
    ax.plot(
        ky_itg,
        1e3 * np.array(growth),
        label=rf"$k_\parallel\rho_0$ = {k_parallel:g}",
    )
ax.axhline(0, color="gray", lw=0.8)
ax.set(
    xlabel=r"$k_y\rho_0$",
    ylabel=r"$10^3\,\gamma/\Omega_i$",
    ylim=(-2, None),
    title="Slab ITG mode, drift-kinetic ions and adiabatic electrons",
)
ax.legend(fontsize="small")
save_fig(fig, "theory_slab_itg.png")

# Orbits in a large-aspect-ratio tokamak: trapped fraction and bounce frequency
fig, (ax_ft, ax_b) = plt.subplots(2, 1, figsize=(6.5, 7), layout="constrained")
eps_t = np.linspace(0.0, 0.5, 101)
for approximation, style in (("exact", "-"), ("lin-liu", "--"), ("sqrt", ":")):
    ax_ft.plot(
        eps_t,
        orbits.trapped_fraction(eps_t, approximation=approximation),
        style,
        label=approximation,
    )
ax_ft.set(
    xlabel=r"$\varepsilon = r/R_0$",
    ylabel="trapped fraction",
    title="Trapped particles",
)
ax_ft.legend(fontsize="small")
kappa2 = np.linspace(0.0, 0.999, 300)
deep = orbits.bounce_frequency(1.0, 0.0, 0.1, 2.0, 1.0)
ax_b.plot(kappa2, orbits.bounce_frequency(1.0, kappa2, 0.1, 2.0, 1.0) / deep)
ax_b.set(
    xlabel=r"$\kappa^2$ (0: deeply trapped, 1: trapped-passing boundary)",
    ylabel=r"$\omega_b/\omega_b(\kappa^2=0)$",
    title="Bounce frequency",
)
save_fig(fig, "theory_orbits.png")

# Exact solutions: the Sod shock tube and a dam break
x_ex = np.linspace(0, 1, 800)
sod = exact.sod_shock_tube(x_ex, 0.2)
fig, (ax_s, ax_d) = plt.subplots(2, 1, figsize=(6.5, 7), layout="constrained")
ax_s.plot(x_ex, sod.density, label="density")
ax_s.plot(x_ex, sod.velocity, label="velocity")
ax_s.plot(x_ex, sod.pressure, label="pressure")
ax_s.set(xlabel="x", title="Sod shock tube at t = 0.2 (riemann_euler)")
ax_s.legend(fontsize="small")
x_db = np.linspace(-2, 3, 800)
for t_value in (0.0, 0.3, 0.6, 0.9):
    ax_d.plot(
        x_db, exact.dam_break(x_db, t_value).depth, label=f"t = {t_value:g}"
    )
ax_d.set(xlabel="x", ylabel="depth", title="Dam break on a dry bed (Ritter)")
ax_d.legend(fontsize="small")
save_fig(fig, "theory_exact.png")

# MHD equilibria: Harris sheet, Bennett pinch, a Solov'ev tokamak and the Taylor state
from plasma_plots.theory import equilibria  # noqa: E402
from plasma_plots.theory.parameters import vacuum_permeability  # noqa: E402

fig, (ax_h, ax_bp, ax_sv, ax_ty) = plt.subplots(
    4, 1, figsize=(6.5, 15), layout="constrained"
)
z_h = np.linspace(-4, 4, 400)  # z / L
harris = equilibria.harris_sheet(
    z_h, 0.02, 1.0, 3.0, 7.0, background_density=0.1e17
)
magnetic_pressure = harris.b_x**2 / (2 * vacuum_permeability)
total_pressure = harris.pressure + magnetic_pressure
ax_h.plot(z_h, harris.b_x / 0.02, label=r"$B_x/B_0$")
ax_h.plot(z_h, harris.pressure / total_pressure, label=r"$p/p_{tot}$")
ax_h.plot(
    z_h, magnetic_pressure / total_pressure, label=r"$B^2/2\mu_0 p_{tot}$"
)
ax_h.plot(
    z_h,
    total_pressure / total_pressure[0],
    "--",
    color="gray",
    label=r"$p_{tot}$, constant",
)
ax_h.set(xlabel="z / L", title="Harris current sheet: pressure balance")
ax_h.legend(fontsize="small")
r_bp = np.linspace(0, 5, 400)  # r / a
pinch = equilibria.bennett_pinch(r_bp, 1e20, 1.0, 100.0, 100.0)
ax_bp.plot(r_bp, pinch.density / 1e20, label=r"$n/n_0$")
ax_bp.plot(
    r_bp, pinch.b_theta / pinch.b_theta.max(), label=r"$B_\theta/B_{max}$"
)
ax_bp.plot(
    r_bp, pinch.enclosed_current / pinch.total_current, "--", label=r"$I(r)/I$"
)
ax_bp.set(xlabel="r / a", title="Bennett pinch")
ax_bp.legend(fontsize="small")
sv_shape = dict(epsilon=0.32, kappa=1.7, delta=0.33, a_param=-0.155)
r_sv, z_sv = np.meshgrid(
    np.linspace(1.1, 2.3, 241), np.linspace(-1.0, 1.0, 321), indexing="ij"
)
sv = equilibria.solovev(r_sv, z_sv, r0=1.7, **sv_shape, psi0=0.4, b0=2.5)
sv_pressure = np.where(sv.psi_normalized < 0, sv.pressure / 1e3, np.nan)
sv_mesh = ax_sv.pcolormesh(
    r_sv, z_sv, sv_pressure, shading="auto", cmap="magma"
)
ax_sv.contour(
    r_sv,
    z_sv,
    sv.psi_normalized,
    levels=np.linspace(-0.9, -0.1, 9) * -sv.psi_normalized.min(),
    colors="white",
    linewidths=0.6,
    linestyles="solid",
)
ax_sv.plot(*equilibria.solovev_boundary(0.32, 1.7, 0.33, r0=1.7), color="C0")
r_ax = equilibria.solovev_axis(0.32, 1.7, 0.33, -0.155, r0=1.7)
ax_sv.plot(r_ax, 0.0, "x", color="white")
fig.colorbar(sv_mesh, ax=ax_sv, label="p [kPa]")
ax_sv.set(
    xlabel="R [m]",
    ylabel="Z [m]",
    title=r"Solov'ev, $\varepsilon$=0.32, $\kappa$=1.7, $\delta$=0.33",
    aspect="equal",
)
alpha_a = np.linspace(0.01, 3.4, 300)
taylor = equilibria.taylor_state(alpha_a)
ax_ty.plot(taylor.pinch, taylor.reversal, label="Taylor state")
ax_ty.axhline(0.0, color="gray", ls=":")
ax_ty.axvline(1.202, color="gray", ls=":")
ax_ty.set(
    xlabel=r"pinch parameter $\Theta$",
    ylabel="reversal parameter F",
    title="Taylor state: F < 0 for Θ > 1.202",
    ylim=(-2.5, 1.2),
)
inset = ax_ty.inset_axes([0.12, 0.12, 0.38, 0.35])
r_l = np.linspace(0, 1, 200)
lq = equilibria.lundquist_field(r_l, 3.0)
inset.plot(r_l, lq.b_z, label=r"$B_z$")
inset.plot(r_l, lq.b_theta, label=r"$B_\theta$")
inset.axhline(0.0, color="gray", lw=0.5)
inset.set_xlabel("r / a, αa = 3", fontsize="x-small")
inset.tick_params(labelsize="x-small")
inset.legend(fontsize="xx-small")
save_fig(fig, "theory_equilibria.png")

# Numerics: phase errors of time integrators, and the dispersion of spline finite elements
fig, (ax_p, ax_sp) = plt.subplots(2, 1, figsize=(6.5, 7), layout="constrained")
wdt = np.logspace(-2, 0, 100)
for method in (
    "explicit_euler",
    "implicit_midpoint",
    "stormer_verlet",
    "rk2",
    "rk4",
):
    ax_p.loglog(wdt, np.abs(numerics.phase_error(wdt, method)), label=method)
ax_p.set(
    xlabel=r"$\omega\,\Delta t$",
    ylabel="|relative frequency error|",
    title="Time integrators",
)
ax_p.legend(fontsize="small")
kdx = np.linspace(0.01, np.pi, 200)
for degree in (1, 2, 3, 4):
    ax_sp.plot(
        kdx,
        numerics.spline_galerkin_dispersion(kdx, 1.0, degree).real / kdx,
        label=f"degree {degree}",
    )
ax_sp.set(
    xlabel=r"$k\Delta x$",
    ylabel=r"$\omega_{num}/(ck)$",
    title="Numerical dispersion of the wave equation",
)
ax_sp.legend(fontsize="small")
save_fig(fig, "theory_numerics.png")

# Collisions: the Coulomb logarithm and Spitzer resistivity against temperature, the drag of a fast
# deuteron on electrons and ions, and its slowing down
from plasma_plots.theory import collisions  # noqa: E402

te_c = np.logspace(0, 4, 200)  # eV
fig, (ax_l, ax_r, ax_s) = plt.subplots(
    3, 1, figsize=(6.5, 10.5), layout="constrained"
)
ax_l.semilogx(
    te_c, collisions.coulomb_logarithm(1e19, te_c), label="electron-ion"
)
ax_l.semilogx(
    te_c,
    collisions.coulomb_logarithm(1e19, te_c, kind="ee"),
    "--",
    label="electron-electron",
)
ax_l.set(
    xlabel=r"$T_e$ [eV]",
    ylabel=r"$\ln\Lambda$",
    title=r"Coulomb logarithm, $n=10^{19}\,\mathrm{m^{-3}}$",
)
ax_l.legend(fontsize="small")
ax_r.loglog(
    te_c,
    collisions.spitzer_resistivity(te_c, density=1e19),
    label="$Z_{eff}=1$",
)
ax_r.loglog(
    te_c,
    collisions.spitzer_resistivity(te_c, z_eff=2.0, density=1e19),
    "--",
    label="$Z_{eff}=2$",
)
ax_r.set(
    xlabel=r"$T_e$ [eV]",
    ylabel=r"$\eta_\parallel$ [$\Omega$ m]",
    title="Spitzer resistivity",
)
ax_r.legend(fontsize="small")
e_crit = collisions.critical_energy(1e3, beam_mass_number=2, ion_mass_number=2)
t_slow = np.linspace(0, 0.1, 200)
ax_s.plot(
    t_slow * 1e3,
    collisions.beam_stopping_fast_ion(
        80e3, 1e19, 1e3, 2, ion_mass_number=2, time=t_slow
    )
    / 1e3,
)
ax_s.axhline(e_crit / 1e3, color="gray", ls=":", label=r"$E_c$")
ax_s.set(
    xlabel="t [ms]",
    ylabel="energy [keV]",
    title="80 keV deuteron slowing down\n$T_e$=1 keV, $n=10^{19}$ m$^{-3}$",
)
ax_s.legend(fontsize="small")
save_fig(fig, "theory_collisions.png")

# Sheaths: space-charge-limited flow between coaxial electrodes, Paschen curves, and a probe
# characteristic
from plasma_plots.theory import sheaths  # noqa: E402

fig, (ax_lb, ax_p, ax_i) = plt.subplots(
    3, 1, figsize=(6.5, 10.5), layout="constrained"
)
ratio = np.linspace(1.05, 20, 200)  # r_a / r_c
for geometry, label in (
    ("cylindrical", "cylinders"),
    ("spherical", "spheres"),
):
    current = sheaths.langmuir_blodgett(
        1000.0, ratio * 1e-3, 1e-3, geometry=geometry
    )
    ax_lb.plot(
        ratio,
        current / sheaths.child_langmuir(1000.0, (ratio - 1) * 1e-3),
        label=label,
    )
ax_lb.axhline(1.0, color="gray", ls=":")
ax_lb.set(
    xlabel=r"$r_a/r_c$",
    ylabel=r"$J_{LB}/J_{CL}$ at the collector",
    title="Langmuir–Blodgett against Child–Langmuir",
)
ax_lb.legend(fontsize="small")
pd_ = np.logspace(-1, 2, 300)  # pressure x gap [Torr cm]
for gas in ("air", "H2", "He", "Ar"):
    ax_p.loglog(pd_, sheaths.paschen_breakdown(pd_, 1.0, gas=gas), label=gas)
ax_p.set(
    xlabel="p d [Torr cm]",
    ylabel="breakdown voltage [V]",
    title="Paschen curves",
    ylim=(100, 3e4),
)
ax_p.legend(fontsize="small")
potential = np.linspace(-60, 20, 300)  # V relative to the plasma
for te_s, label in ((1.0, "1 eV"), (3.0, "3 eV"), (10.0, "10 eV")):
    ax_i.plot(
        potential,
        sheaths.oml_current(1e16, te_s, potential, 1e-4, length=1e-2) * 1e3,
        label=label,
    )
ax_i.set(
    xlabel="probe potential [V]",
    ylabel="current [mA]",
    title="OML cylindrical probe, $n=10^{16}$ m$^{-3}$",
)
ax_i.legend(fontsize="small")
save_fig(fig, "theory_sheaths.png")
# Beams: KV envelopes with and without space charge, the perveance limit, and beam attenuation
from plasma_plots.theory import (
    beams,  # noqa: E402
    parameters,
)

fig, (ax_e, ax_k, ax_a) = plt.subplots(
    3, 1, figsize=(6.5, 10.5), layout="constrained"
)
z_b = np.linspace(0.0, 1.0, 200)
ax_e.plot(
    z_b, beams.kv_envelope(z_b, 2e-3, 0.0, 1e-6) * 1e3, label="no space charge"
)
for current_b in (0.5e-3, 2e-3, 5e-3):
    k_b = beams.perveance(
        current_b, 30e3, mass=parameters.proton_mass, kind="generalized"
    )
    radius_b = beams.kv_envelope_ode(z_b, 2e-3, 0.0, 1e-6, perveance=k_b)[0]
    ax_e.plot(z_b, radius_b * 1e3, label=f"{current_b * 1e3:g} mA")
ax_e.set(
    xlabel="z [m]",
    ylabel="rms radius [mm]",
    title="Drift of a 30 keV proton beam\n$\\epsilon$ = 1 mm mrad, $r_0$ = 2 mm",
)
ax_e.legend(fontsize="small")
aspect = np.linspace(0.2, 1.5, 100)  # aperture radius / gap
for volts, label in ((10e3, "10 kV"), (30e3, "30 kV"), (100e3, "100 kV")):
    ax_k.plot(
        aspect,
        beams.child_langmuir_aperture(
            volts, aspect * 5e-3, 5e-3, mass=parameters.proton_mass
        ),
        label=label,
    )
ax_k.set(
    xlabel="aperture radius / gap",
    ylabel="proton current [A]",
    title="Child–Langmuir limit of an aperture",
)
ax_k.legend(fontsize="small")
line_density = np.logspace(17, 21, 200)  # m^-2
for sigma_b, label in (
    (1e-21, r"$10^{-21}$ m$^2$"),
    (1e-20, r"$10^{-20}$ m$^2$"),
    (1e-19, r"$10^{-19}$ m$^2$"),
):
    ax_a.semilogx(
        line_density,
        beams.neutral_beam_attenuation(line_density, sigma_b, length=1.0),
        label=label,
    )
ax_a.set(
    xlabel=r"gas line density $\int n\,dl$ [m$^{-2}$]",
    ylabel="beam transmission",
    title="Beam attenuation",
)
ax_a.legend(fontsize="small", title="cross section")
save_fig(fig, "theory_beams.png")

# Magnetron discharges: the Hull cutoff, the critical ionisation velocity, and the gradient-drift mode
from plasma_plots.theory import magnetron  # noqa: E402

fig, (ax_h, ax_v, ax_g) = plt.subplots(
    3, 1, figsize=(6.5, 10.5), layout="constrained"
)
volts = np.linspace(50, 1000, 200)
ax_h.plot(
    volts,
    magnetron.hull_cutoff(voltage=volts, gap=0.05) * 1e3,
    label="planar, gap 5 cm",
)
ax_h.plot(
    volts,
    magnetron.hull_cutoff(
        voltage=volts, anode_radius=0.06, cathode_radius=0.01
    )
    * 1e3,
    label="coaxial, 6 cm / 1 cm",
)
ax_h.set(xlabel="voltage [V]", ylabel="cutoff field [mT]", title="Hull cutoff")
ax_h.legend(fontsize="small")
for gas, mass_number in (
    ("Ar", 39.948),
    ("Cu", 63.546),
    ("Ti", 47.867),
    ("Al", 26.982),
):
    ax_v.plot(
        volts,
        magnetron.critical_ionisation_velocity(volts, mass_number=mass_number)
        / 1e3,
        label=gas,
    )
ax_v.axhline(
    magnetron.exb_drift_speed(5e3, 0.05) / 1e3,
    color="k",
    ls="--",
    label="E×B, 5 kV/m, 50 mT",
)
ax_v.set(
    xlabel="voltage [V]",
    ylabel="speed [km/s]",
    title="Critical ionisation velocity",
    yscale="log",
)
ax_v.legend(fontsize="small", loc="lower right")
k_m = np.linspace(20, 400, 200)  # rad/m
omega_m = magnetron.gradient_drift_frequency(k_m, 1e4, 0.05, 0.01, 3.0, 39.948)
ax_g.plot(k_m, omega_m.imag / 1e6, label="growth rate")
ax_g.plot(k_m, omega_m.real / 1e6, label="real frequency")
ax_g.set(
    xlabel="k [rad/m]",
    ylabel=r"$\omega$ [$10^6$ s$^{-1}$]",
    title="Gradient-drift mode in argon\nE=10 kV/m, B=0.05 T, $L_n$=1 cm",
)
ax_g.legend(fontsize="small")
save_fig(fig, "theory_magnetron.png")


# =============================================================================
# Whole-run: equilibrium profiles (optional PyVista)
#
# plot_equilibrium_profile/show_equilibrium take a struphy-shaped equilibrium
# (``.p0(eta1, eta2, eta3)``, optionally ``.n0(...)``) and domain mapping
# (``domain(eta1, eta2, eta3, squeeze_out=False) -> (X, Y, Z)``) -- normally
# ``out.equil``/``out.domain`` from a real run. These small duck-typed
# stand-ins keep this figure synthetic without a struphy install.
# =============================================================================
try:
    import pyvista as pv
    from plasma_plots.plotting import (
        plot_equilibrium_profile,
        show_equilibrium,
    )

    pv.OFF_SCREEN = True

    class RadialEquil:
        """A pressure/density profile decreasing from the core outward."""

        def p0(self, eta1, eta2, eta3):
            r = np.meshgrid(eta1, eta2, eta3, indexing="ij")[0]
            return (1 - r**2) ** 1.5 + 0.05

        def n0(self, eta1, eta2, eta3):
            r = np.meshgrid(eta1, eta2, eta3, indexing="ij")[0]
            return (1 - r**2) + 0.1

    def radial_domain(eta1, eta2, eta3, squeeze_out=True):
        """A trivial straight radial line: eta1 *is* the physical radius."""
        r = np.meshgrid(eta1, eta2, eta3, indexing="ij")[0]
        return r, np.zeros_like(r), np.zeros_like(r)

    save(
        plot_equilibrium_profile(RadialEquil(), radial_domain),
        "equilibrium.png",
    )

    class ShellEquil:
        """A poloidally-varying pressure on a toroidal boundary shell."""

        def p0(self, eta1, eta2, eta3):
            theta = 2 * np.pi * np.meshgrid(eta1, eta2, eta3, indexing="ij")[1]
            return 1.0 + 0.6 * np.cos(2 * theta)

    def shell_domain(eta1, eta2, eta3, squeeze_out=True):
        """A toroidal shell, thickened slightly along eta1 to avoid a degenerate grid."""
        E1, E2, E3 = np.meshgrid(eta1, eta2, eta3, indexing="ij")
        r_minor, R0 = 0.35 * (0.85 + 0.15 * E1), 1.0
        theta, phi_ = 2 * np.pi * E2, 2 * np.pi * E3
        x = (R0 + r_minor * np.cos(theta)) * np.cos(phi_)
        y = (R0 + r_minor * np.cos(theta)) * np.sin(phi_)
        z = r_minor * np.sin(theta)
        return x, y, z

    plotter = show_equilibrium(ShellEquil(), shell_domain, scalars="p0")
    plotter.camera_position = "iso"
    plotter.camera.zoom(1.3)
    plotter.screenshot(str(OUT / "equilibrium_3d.png"))
    plotter.close()
    print(f"wrote {OUT / 'equilibrium_3d.png'}")
except Exception as exc:  # pragma: no cover - optional, environment-dependent
    print(
        f"skipped equilibrium figures (PyVista unavailable or headless rendering failed): {exc}"
    )


# =============================================================================
# 3-D views (optional PyVista): plasma_plots.pyvista_plots
#
# A synthetic torus (the same X/Y/Z-coordinate layout every Struphy field product
# has) with a helical m=3, n=2 mode and a tokamak-like magnetic field; then a 2-D
# run, i.e. a cylinder cross-section whose eta3 direction has a single point.
# =============================================================================
try:
    import pyvista as pv
    from plasma_plots import pyvista_plots as p3

    pv.OFF_SCREEN = True

    def shot(plotter, filename, *, iso=True, zoom=1.0, interactive=True):
        """Save a PNG and, for 3-D scenes, a standalone interactive HTML for <PyVistaScene>."""
        if iso:
            plotter.camera_position = "iso"
            plotter.reset_camera()
        plotter.camera.zoom(zoom)
        view = p3.scene(plotter, window_size=[1000, 700])
        print(f"wrote {view.save_png(OUT / filename)}")
        if interactive:
            # the export leaves out the color bar (vtk.js would read 0-255); the PNG keeps it
            html = PYVISTA_OUT / filename.replace(".png", ".html")
            try:
                print(f"wrote {view.save_html(html)}")
            except Exception as exc:  # optional: needs the scene extra (see .github/workflows/docs.yml)
                print(
                    f"skipped {html.name} (interactive export unavailable): {exc}"
                )
        plotter.close()

    def torus_mapping(eta1, eta2, eta3, squeeze_out=False):
        E1, E2, E3 = np.meshgrid(eta1, eta2, eta3, indexing="ij")
        r, theta, phi_ = 0.1 + 0.9 * E1, 2 * np.pi * E2, 2 * np.pi * E3
        return (
            (3.0 + r * np.cos(theta)) * np.cos(phi_),
            (3.0 + r * np.cos(theta)) * np.sin(phi_),
            r * np.sin(theta),
        )

    t1, t2, t3 = (
        np.linspace(0, 1, 32),
        np.linspace(0, 1, 64),
        np.linspace(0, 1, 96),
    )
    TX, TY, TZ = torus_mapping(t1, t2, t3)
    torus = {
        "eta1": t1,
        "eta2": t2,
        "eta3": t3,
        **{
            n: (("eta1", "eta2", "eta3"), c)
            for n, c in zip("XYZ", (TX, TY, TZ))
        },
    }
    TR = 0.1 + 0.9 * t1[:, None, None]
    TTH, TPH = 2 * np.pi * t2[None, :, None], 2 * np.pi * t3[None, None, :]
    t_mode = np.linspace(0.0, 1.0, 16, endpoint=False)
    mode = xr.DataArray(
        np.stack(
            [
                np.sin(np.pi * TR) ** 2
                * np.cos(3 * TTH - 2 * TPH - 2 * np.pi * ti)
                + 0 * TX
                for ti in t_mode
            ]
        ),
        dims=("t", "eta1", "eta2", "eta3"),
        coords={"t": t_mode, **torus},
        name="phi",
        attrs={"label": "phi"},
    )
    shot(
        mode.plasma.plot.isosurface(values=[-0.5, 0.5], cmap="RdBu_r", t=0),
        "3d_isosurface.png",
        zoom=1.3,
    )

    # A periodic torus sector expanded to the full torus.
    sector_pol_period, sector_tor_period = 1, 6
    s1 = np.linspace(0.0, 1.0, 16)
    s2 = np.linspace(0.0, 1.0, 64, endpoint=False)
    s3 = np.linspace(0.0, 1.0, 64, endpoint=False)
    SX, SY, SZ = torus_mapping(
        s1, s2 / sector_pol_period, s3 / sector_tor_period
    )
    sector_coords = {
        "eta1": s1,
        "eta2": s2,
        "eta3": s3,
        **{
            n: (("eta1", "eta2", "eta3"), c)
            for n, c in zip("XYZ", (SX, SY, SZ))
        },
    }
    SR = 0.1 + 0.9 * s1[:, None, None]
    STH = 2 * np.pi * s2[None, :, None]
    SPH = 2 * np.pi * s3[None, None, :]
    sector_mode = xr.DataArray(
        (0.2 + 0.8 * SR) * np.cos(2 * STH - SPH) + 0 * SX,
        dims=("eta1", "eta2", "eta3"),
        coords=sector_coords,
        name="phi",
        attrs={"label": "phi"},
    )
    shot(
        sector_mode.plasma.plot.slices_3d(
            cuts={"eta1": 1.0},
            cmap="RdBu_r",
            title=f"Sector ({sector_pol_period} poloidal, {sector_tor_period} toroidal)",
        ),
        "3d_periodic_sector.png",
        zoom=1.3,
    )
    full_periodic_mode = plasma_plots.repeat_periodic(
        sector_mode,
        poloidal_period=sector_pol_period,
        toroidal_period=sector_tor_period,
        R0=3.0,
    )
    shot(
        full_periodic_mode.plasma.plot.slices_3d(
            cuts={"eta1": 1.0},
            cmap="RdBu_r",
            title=f"Full torus ({sector_pol_period} poloidal, {sector_tor_period} toroidal)",
        ),
        "3d_periodic_full.png",
        zoom=1.3,
    )

    shot(
        mode.plasma.plot.slices_3d(
            cuts={"eta3": [0.0, 0.25, 0.5, 0.75]}, cmap="RdBu_r", t=0
        ),
        "3d_slices.png",
        zoom=1.3,
    )
    shot(
        mode.plasma.plot.slices_3d(cuts={"eta1": 0.5}, cmap="RdBu_r", t=0),
        "3d_flux_surface.png",
        zoom=1.3,
    )

    TRR = np.hypot(TX, TY)
    e_phi = np.stack([-TY / TRR, TX / TRR, 0 * TRR])
    e_theta = np.stack(
        [
            -np.sin(TTH) * TX / TRR,
            -np.sin(TTH) * TY / TRR,
            np.cos(TTH) + 0 * TX,
        ]
    )
    b_field = xr.DataArray(
        3.0 / TRR * e_phi + 3.0 * TR / ((1.2 + TR**2) * TRR) * e_theta,
        dims=("component", "eta1", "eta2", "eta3"),
        coords={"component": [0, 1, 2], **torus},
        name="b_field",
        attrs={"label": "B"},
    )
    shot(
        b_field.plasma.plot.streamlines(
            n_points=60, source_center=(3.5, 0, 0), source_radius=0.35
        ),
        "3d_streamlines.png",
        zoom=1.3,
    )
    shot(
        b_field.isel(eta1=[24]).plasma.plot.glyphs(stride=3, scale=0.5),
        "3d_glyphs.png",
        zoom=1.3,
    )

    def solid_torus(eta1, eta2, eta3, squeeze_out=False):
        """A torus with a polar axis at eta1 = 0, as in most tokamak runs."""
        E1, E2, E3 = np.meshgrid(eta1, eta2, eta3, indexing="ij")
        theta, phi_ = 2 * np.pi * E2, 2 * np.pi * E3
        return (
            (3.0 + E1 * np.cos(theta)) * np.cos(phi_),
            (3.0 + E1 * np.cos(theta)) * np.sin(phi_),
            E1 * np.sin(theta),
        )

    shot(
        p3.pyvista_domain(solid_torus, n1=6, n2=24, n3=36),
        "3d_domain.png",
        zoom=1.3,
    )

    # generic surface meshes: a vessel as a (vertices, faces) pair, and two probes as PolyData
    vessel = pv.ParametricTorus(
        ringradius=3.0, crosssectionradius=1.0
    ).triangulate()
    vertices, faces = (
        np.asarray(vessel.points),
        vessel.faces.reshape(-1, 4)[:, 1:],
    )
    shot(
        p3.pyvista_surfaces(
            {
                "vessel": (vertices, faces),
                "probe 1": pv.Sphere(radius=0.3, center=(3.0, 0.0, 0.0)),
                "probe 2": pv.Sphere(radius=0.3, center=(0.0, 3.0, 0.0)),
            },
            opacity={"vessel": 0.3, "probe 1": 1.0, "probe 2": 1.0},
        ),
        "3d_surfaces.png",
        zoom=1.3,
    )

    # labelled point sets with normals, over the same vessel: one legend for surfaces and points
    rng_points = np.random.default_rng(0)
    theta_s, phi_s = rng_points.uniform(0, 2 * np.pi, (2, 150))
    normals = np.stack(
        [
            np.cos(theta_s) * np.cos(phi_s),
            np.cos(theta_s) * np.sin(phi_s),
            np.sin(theta_s),
        ]
    )
    samples = (
        3.0 * np.stack([np.cos(phi_s), np.sin(phi_s), 0 * phi_s]) + normals
    )
    points_scene = p3.pyvista_surfaces(
        {"vessel": (vertices, faces)}, opacity=0.3
    )
    p3.pyvista_points(
        {
            "wall samples": samples,
            "probes": [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0]],
        },
        vectors={"wall samples": normals},
        size={"wall samples": 6, "probes": 14},
        plotter=points_scene,
    )
    shot(points_scene, "3d_points.png", zoom=1.3)

    # guiding-center-like orbits: passing markers circle the torus, trapped ones bounce
    rng3 = np.random.default_rng(3)
    n_orb, t_orb = 40, np.linspace(0, 40, 240)[:, None]
    r0, th0, ph0 = (
        rng3.uniform(0.2, 0.8, n_orb),
        rng3.uniform(0, 2 * np.pi, n_orb),
        rng3.uniform(0, 2 * np.pi, n_orb),
    )
    trapped3 = rng3.random(n_orb) < 0.4
    bounce = 0.25 * t_orb + th0
    v_par3 = np.where(trapped3, np.cos(bounce), 1.0 + 0 * t_orb)
    path = np.where(trapped3, 1.2 * np.sin(bounce), 0.35 * t_orb)
    th_o, ph_o = th0 + 0.5 * path, ph0 + path
    R_o = 3.0 + r0 * np.cos(th_o)
    xo3, yo3, zo3 = R_o * np.cos(ph_o), R_o * np.sin(ph_o), r0 * np.sin(th_o)
    for arr in (xo3, yo3, zo3, v_par3):
        arr[150:, :2] = 0.0  # two markers leave the domain
    orbits3 = xr.Dataset(
        {
            n: (("t", "marker"), a)
            for n, a in zip(("x", "y", "z", "v_par"), (xo3, yo3, zo3, v_par3))
        },
        coords={"t": t_orb[:, 0], "marker": np.arange(n_orb)},
    )
    shot(
        orbits3.plasma.plot.orbits_3d(
            color_by="classification", domain=mode.isel(t=0)
        ),
        "3d_orbits.png",
        zoom=1.3,
    )

    # A 2-D run: a cylinder cross-section, eta3 has one point, the plane is z = 0
    c1, c2, c3 = np.linspace(0, 1, 48), np.linspace(0, 1, 96), np.array([0.0])
    C1, C2, _ = np.meshgrid(c1, c2, c3, indexing="ij")
    CR, CTH = 0.05 + 0.95 * C1, 2 * np.pi * C2
    CX, CY = CR * np.cos(CTH), CR * np.sin(CTH)
    cyl = {
        "eta1": c1,
        "eta2": c2,
        "eta3": c3,
        **{
            n: (("eta1", "eta2", "eta3"), c)
            for n, c in zip("XYZ", (CX, CY, 0 * CX))
        },
    }
    t_2d = np.linspace(0.0, 1.0, 16, endpoint=False)
    phi_2d = xr.DataArray(
        np.stack(
            [
                np.sin(np.pi * CR) * np.cos(3 * CTH - 2 * np.pi * ti)
                for ti in t_2d
            ]
        ),
        dims=("t", "eta1", "eta2", "eta3"),
        coords={"t": t_2d, **cyl},
        name="phi",
        attrs={"label": "phi"},
    )
    shot(
        phi_2d.plasma.plot.isosurface(values=7, cmap="RdBu_r", t=0),
        "2d_isosurface.png",
        iso=False,
        interactive=False,
    )
    flow_2d = xr.DataArray(
        np.stack([-CY * np.exp(-2 * CR**2), CX * np.exp(-2 * CR**2), 0 * CX])
        + 0.15
        * np.stack([np.cos(3 * CTH), np.sin(3 * CTH), 0 * CX])
        * np.sin(np.pi * CR),
        dims=("component", "eta1", "eta2", "eta3"),
        coords={"component": [0, 1, 2], **cyl},
        name="u",
        attrs={"label": "u"},
    )
    shot(
        flow_2d.plasma.plot.streamlines(n_points=80),
        "2d_streamlines.png",
        iso=False,
        interactive=False,
    )

    # GIFs go to public/ so Astro keeps them animated (see PUBLIC_OUT above)
    for movie_data, kind, options, filename in (
        (
            mode,
            "slices",
            {"cuts": {"eta3": [0.0, 0.25, 0.5, 0.75]}, "cmap": "RdBu_r"},
            "3d_slices.gif",
        ),
        (
            phi_2d,
            "isosurface",
            {"values": 7, "cmap": "RdBu_r"},
            "2d_isosurface.gif",
        ),
    ):
        path = movie_data.plasma.plot.movie(
            PUBLIC_OUT / filename,
            kind=kind,
            framerate=8,
            window_size=(800, 560),
            **options,
        )
        print(f"wrote {path}")
    # The filtered TAE from the spectral-analysis section, in its torus sector
    sector_R = 10.0 + r_tae * np.cos(2 * np.pi * S2)
    sector = {
        "X": (("eta1", "eta2", "eta3"), sector_R * np.cos(2 * np.pi * S3 / 6)),
        "Y": (("eta1", "eta2", "eta3"), sector_R * np.sin(2 * np.pi * S3 / 6)),
        "Z": (("eta1", "eta2", "eta3"), r_tae * np.sin(2 * np.pi * S2)),
    }
    tae_3d = band_tae.filtered.isel(t=-1).assign_coords(sector)
    shot(
        tae_3d.plasma.plot.slices_3d(
            cuts={"eta3": [0.0, 0.5, 1.0], "eta1": 0.44}, cmap="RdBu_r"
        ),
        "spectral_tae_3d.png",
        zoom=1.2,
    )
except Exception as exc:  # pragma: no cover - optional, environment-dependent
    print(
        f"skipped 3-D view figures (PyVista unavailable or headless rendering failed): {exc}"
    )


# =============================================================================
# Whole-run: profiling (optional scope-profiler). Its plots render through maxplotlib, which
# sets Matplotlib's global rcParams (serif fonts, ticks inside); they are restored afterwards
# so the figures below keep the plots' own style.
# =============================================================================
_rc_before_profiling = plt.rcParams.copy()
try:
    import tempfile as _tempfile
    import time as _time

    import scope_profiler as _sp
    from plasma_plots.output_accessors import OutputPlots

    class _FakeProfile:
        def __init__(self, results):
            self.results = results

    class _FakeOutput:
        """Anything with a `.profile.results` (a scope_profiler.ProfilingResults) works."""

        def __init__(self, results):
            self.profile = _FakeProfile(results)

    _profiling_tmp = _tempfile.mkdtemp()
    with _sp.session(
        verbose=False,
        file_path=str(Path(_profiling_tmp) / "profiling_data.h5"),
    ):
        for _ in range(6):
            with _sp.region("prop: faraday"):
                _time.sleep(0.001)
            with _sp.region("prop: push_eta"):
                with _sp.region("kernel: evaluate"):
                    _time.sleep(0.002)
                with _sp.region("kernel: interpolate"):
                    _time.sleep(0.001)
        with _sp.region("io: save"):
            _time.sleep(0.003)
        profiling_results = _sp.finalize(return_results=True, verbose=False)

    profile_plots = OutputPlots(_FakeOutput(profiling_results)).profile
    save(PlotResult(*profile_plots.gantt()), "profile_gantt.png")
    save(PlotResult(*profile_plots.flame()), "profile_flame.png")
    save(
        PlotResult(*profile_plots.callgraph(compact=True)),
        "profile_callgraph.png",
    )

    try:
        import plotly  # noqa: F401

        fig = profile_plots.gantt(backend="plotly")
        save_web_figure(PlotResult(fig), "plotly_profile_gantt")
    except ImportError:
        print("skipped plotly_profile_gantt.json (plotly unavailable)")
except Exception as exc:  # pragma: no cover - optional, environment-dependent
    print(f"skipped profile_*.png (scope-profiler unavailable): {exc}")
plt.rcParams.update(_rc_before_profiling)


# =============================================================================
# backend="plotly": the same plots as interactive Plotly figures (needs `uv pip install plotly`),
# as web figures (<name>.plotly.json) for the theme's <PlotlyFigure> component. The folds "The same plot with Plotly"
# in the guides show these, with the same arguments as the Matplotlib figures above.
# =============================================================================
try:
    import plotly  # noqa: F401

    save_web_figure(
        field.plasma.plot.slice(x="eta1", y="eta2", t=-1, backend="plotly"),
        "plotly_view_slice",
    )
    save_web_figure(
        vector.plasma.plot.vector(
            x="eta1",
            y="eta2",
            components=(0, 1),
            stride=6,
            t=-1,
            backend="plotly",
        ),
        "plotly_vector",
    )
    save_web_figure(
        volume_data.plasma.plot.volume_slices(backend="plotly"),
        "plotly_volume_slices",
    )
    save_web_figure(
        energy.plasma.plot.timeseries(
            fit=(0.0, 2.0), title="Field energy growth", backend="plotly"
        ),
        "plotly_timeseries",
    )
    with plasma_plots.figure(2, 1, sharex=True, backend="plotly") as composed:
        energy.plasma.plot.timeseries(fit=(0.0, 2.0), ax=composed[0])
        total.plasma.analysis.drift().plasma.plot.timeseries(
            logy=False, ax=composed[1]
        )
    save_web_figure(composed, "plotly_composed_energies")
    save_web_figure(
        run_a.plasma.plot.compare(run_b, mode="ratio", backend="plotly"),
        "plotly_compare",
    )
    save_web_figure(
        distribution.plasma.plot.slice(
            x="eta1", y="v1", t=-1, backend="plotly"
        ),
        "plotly_phase_space",
    )
    save_web_figure(
        marker_orbits.plasma.plot.trajectories(
            show_paths=True, backend="plotly"
        ),
        "plotly_trajectories",
    )
    save_web_figure(
        cloud.plasma.plot.scatter(
            x="x", y="y", color="density", backend="plotly"
        ),
        "plotly_scatter",
    )
    save_web_figure(
        well.plasma.plot.overlay_orbits(
            confined_orbits, x="eta1", y="eta2", backend="plotly"
        ),
        "plotly_overlay_orbits",
    )
    save_web_figure(
        dispersive_field.plasma.plot.dispersion(
            branches={"Bohm-Gross": bohm_gross},
            kmax=7,
            omega_max=12,
            backend="plotly",
        ),
        "plotly_dispersion",
    )
    save_web_figure(
        light_spectrum.plasma.plot.dispersion(
            kmin=0,
            branches={"light, ω = k": lambda k: k},
            fits=light_fits,
            dynamic_range=12,
            omega_max=25,
            backend="plotly",
        ),
        "plotly_dispersion_fits",
    )
    save_web_figure(
        heat.plasma.plot.line_animation(
            reference={"exact": heat_kernel},
            alongside=[[peak_hd, exact_peak_hd]],
            step=2,
            backend="plotly",
        ),
        "plotly_line_animation_companions",
    )
    save_web_figure(
        orbits_gc.plasma.plot.animation(**orbit_movie, backend="plotly"),
        "plotly_orbits_animation",
    )
    # the Plotly guide
    save_web_figure(
        ring.plasma.plot.slice(
            coords="physical",
            plane="XY",
            t=-1,
            eta3=0,
            levels=[0.2],
            backend="plotly",
        ),
        "plotly_ring_slice",
    )
    save_web_figure(
        ring.plasma.plot.animation(
            coords="physical",
            plane="XY",
            eta3=0,
            levels=[0.2],
            step=4,
            backend="plotly",
        ),
        "plotly_ring_animation",
    )
    save_web_figure(
        phi_tae.plasma.plot.power_spectrum(
            peaks=2,
            band=band_tae,
            frequencies={"TAE gap-centre estimate": omega_tae},
            omega_max=0.5,
            backend="plotly",
        ),
        "plotly_spectral_power",
    )
except (
    ImportError
) as exc:  # pragma: no cover - optional, environment-dependent
    print(f'skipped the backend="plotly" figures (plotly unavailable): {exc}')

# =============================================================================
# The command line: plasma-plots plot / movie on a netCDF file
# =============================================================================
# Drawn by the command itself (plasma_plots.cli.main), so the guide shows what it writes.

import tempfile as _cli_tempfile

from plasma_plots.cli import main as _cli_main

_cli_dir = Path(_cli_tempfile.mkdtemp())
_cli_t = np.linspace(0, 4, 81)
_cli_e1 = np.linspace(0, 1, 48)
_cli_e2 = np.linspace(0, 1, 64, endpoint=False)
_T, _E1, _E2 = np.meshgrid(_cli_t, _cli_e1, _cli_e2, indexing="ij")
xr.Dataset(
    {
        "phi": (
            ("t", "eta1", "eta2", "eta3"),
            (
                np.exp(0.3 * _T)
                * np.sin(np.pi * _E1)
                * np.cos(2 * np.pi * (3 * _E2 - 0.5 * _T))
            )[..., None],
            {"label": r"$\phi$", "units": "V"},
        ),
        "energy": (
            "t",
            np.exp(0.6 * _cli_t) * (1 + 0.3 * np.cos(6 * _cli_t)),
            {"label": "field energy", "units": "J"},
        ),
    },
    coords={
        "t": ("t", _cli_t, {"units": "s"}),
        "eta1": _cli_e1,
        "eta2": _cli_e2,
        "eta3": [0.0],
    },
).to_netcdf(_cli_dir / "run.nc")
_cli_run = str(_cli_dir / "run.nc")
for _argv in (
    [
        "plot",
        _cli_run,
        "phi",
        "slice",
        "t=-1",
        "eta3=0",
        "-o",
        str(OUT / "cli_slice.png"),
    ],
    [
        "plot",
        _cli_run,
        "energy",
        "timeseries",
        "fit=[1,4]",
        "-o",
        str(OUT / "cli_timeseries.png"),
    ],
    [
        "movie",
        _cli_run,
        "phi",
        "eta3=0",
        "step=2",
        "-o",
        str(PUBLIC_OUT / "cli_movie.gif"),
    ],
):
    if _cli_main(_argv) != 0:
        raise RuntimeError(f"plasma-plots {' '.join(_argv)} failed")
plt.close("all")

# =============================================================================
# backend="tikz": the same plots as TikZ/pgfplots code, converted by maxplotlib (needs
# `uv pip install maxplotlibx` and pdflatex); the "LaTeX figures" guide shows them compiled.
# maxplotlib sets Matplotlib's global rcParams (serif fonts, ticks inside), so they are restored
# afterwards for the figures below.
# =============================================================================
_rc_before_tikz = plt.rcParams.copy()
try:
    import shutil

    from maxplotlib.backends.tikzfigure import figure_to_tikz  # noqa: F401

    if shutil.which("pdflatex") is None:
        raise RuntimeError("pdflatex is not installed")

    def save_tikz(result, filename):
        path = OUT / filename
        result.save(path, dpi=150, transparent=False)
        print(f"wrote {path}")

    save_tikz(
        energy.plasma.plot.timeseries(
            fit=(0.0, 2.0), title="Field energy growth", backend="tikz"
        ),
        "tikz_timeseries.png",
    )
    save_tikz(
        field.plasma.plot.slice(x="eta1", y="eta2", t=-1, backend="tikz"),
        "tikz_slice.png",
    )
    with plasma_plots.figure(
        2, 1, sharex=True, backend="tikz"
    ) as composed_tikz:
        energy.plasma.plot.timeseries(fit=(0.0, 2.0), ax=composed_tikz[0])
        total.plasma.analysis.drift().plasma.plot.timeseries(
            logy=False, ax=composed_tikz[1]
        )
    save_tikz(composed_tikz, "tikz_composed_energies.png")

    # a sliced 3-D domain with its dimensions (needs simgeometry's devel branch for the
    # sections' outlines); the 2-D domain of plain shapes when simgeometry is missing
    try:
        from simgeometry.collection import GeometryCollection
        from simgeometry.objects import Cuboid, Cylinder, Sphere

        source_tikz = plasma_plots.plot_domain(
            GeometryCollection(
                {
                    "plasma grid": Cuboid(
                        (0.030, 0.0, 0.0), (0.004, 0.040, 0.040)
                    ),
                    "pipe": Cylinder(
                        (0.006, 0.0, 0.0), (0.014, 0.0, 0.0), 0.006
                    ),
                    "probe": Sphere((0.040, 0.010, 0.002), 0.004),
                },
                bounds=((0.0, -0.025, -0.025), (0.05, 0.025, 0.025)),
                voltages={"plasma grid": -20.0},
            ),
            z=0.0,
            scale=1e3,
            unit="mm",
            backend="tikz",
        )
    except (ImportError, TypeError) as exc:
        print(f"tikz_domain.png shows a 2-D domain of plain shapes: {exc}")
        # no circle: its diameter sign needs maxplotlib's mapping of U+2300 in LaTeX
        source_tikz = plasma_plots.plot_domain(
            [
                {"rectangle": (4.5, -3.0, 1.0, 6.0), "label": "anode"},
                {"rectangle": (1.0, -1.0, 1.0, 2.0), "label": "cathode"},
            ],
            unit="mm",
            colors=["0.45", "C1"],
            backend="tikz",
        )
    save_tikz(source_tikz, "tikz_domain.png")
except Exception as exc:  # pragma: no cover - optional, environment-dependent
    print(f"skipped tikz_*.png (maxplotlib or pdflatex unavailable): {exc}")
plt.close("all")
plt.rcParams.update(_rc_before_tikz)

# =============================================================================
# Field lines: an analytic tokamak with q = 1 + 2 r² and a resonant perturbation that opens an
# island chain at q = 2; a periodic slab whose lines leave through the x faces
# =============================================================================
R0_fl = 3.0


def q_fl(r):
    return 1.0 + 2.0 * r**2


def tokamak_fl(n1=24, n2=48, n3=32, epsilon=0.0, m=2, n=1):
    e1 = np.linspace(0, 1, n1)
    e2, e3 = (np.arange(n2) + 0.5) / n2, (np.arange(n3) + 0.5) / n3
    E1, E2, E3 = np.meshgrid(e1, e2, e3, indexing="ij")
    r, th, ph = 0.1 + 0.9 * E1, 2 * np.pi * E2, 2 * np.pi * E3
    R = R0_fl + r * np.cos(th)
    e_r = np.stack(
        [np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), np.sin(th)]
    )
    e_th = np.stack(
        [-np.sin(th) * np.cos(ph), -np.sin(th) * np.sin(ph), np.cos(th)]
    )
    e_ph = np.stack([-np.sin(ph), np.cos(ph), 0 * ph])
    B = (
        R0_fl / R * e_ph
        + r / (q_fl(r) * R0_fl) * e_th
        + epsilon * np.sin(m * th - n * ph) * e_r
    )
    return xr.DataArray(
        B,
        dims=("component", "eta1", "eta2", "eta3"),
        coords={
            "component": [0, 1, 2],
            "eta1": e1,
            "eta2": e2,
            "eta3": e3,
            "X": (("eta1", "eta2", "eta3"), R * np.cos(ph)),
            "Y": (("eta1", "eta2", "eta3"), R * np.sin(ph)),
            "Z": (("eta1", "eta2", "eta3"), r * np.sin(th)),
        },
        name="B",
        attrs={"label": "$B$"},
    )


B_fl = tokamak_fl(epsilon=0.001)
lines_fl = B_fl.plasma.analysis.field_lines(
    seeds={
        "eta1": np.linspace(0.3, 0.9, 16),
        "eta2": 0.5 / 48,
        "eta3": 0.5 / 32,
    },
    turns=100,
)
save(
    lines_fl.plasma.plot.field_lines(plane="RZ", color_by="iota", max_lines=8),
    "fieldlines_rz.png",
)
iota_fl = lines_fl.plasma.analysis.rotational_transform().swap_dims(
    line="eta1_start"
)
iota_fl.eta1_start.attrs["label"] = r"$\eta_1$ of the seed"
save(
    iota_fl.plasma.plot.lineout(
        reference={
            "exact": lambda eta1: (
                (1 - ((0.1 + 0.9 * eta1) / R0_fl) ** 2) ** 1.5
                / q_fl(0.1 + 0.9 * eta1)
            )
        }
    ),
    "fieldlines_iota.png",
)
save(
    lines_fl.plasma.plot.poincare(boundary=B_fl.isel(component=0)),
    "poincare.png",
)
save(
    lines_fl.plasma.plot.poincare(
        color_by="classification",
        islands=True,
        boundary=B_fl.isel(component=0),
    ),
    "poincare_islands.png",
)
phi_fl = (
    np.cos(3 * 2 * np.pi * B_fl.eta2 - 2 * np.pi * B_fl.eta3)
    + 0 * B_fl.isel(component=0, drop=True)
).rename("phi")
phi_fl.attrs = {"label": r"$\phi$"}
save(
    phi_fl.plasma.plot.along_field_lines(
        lines_fl.isel(line=[0, 2, 4, 6]).sel(s=slice(0, 60)), k_parallel=True
    ),
    "along_field_lines.png",
)
save(
    phi_fl.plasma.plot.surface_map(
        eta1=0.5,
        iota=float(lines_fl.iota[5]),
        count=5,
        lines=lines_fl.isel(line=[5]),
    ),
    "surface_map.png",
)
n_slab = 24
e_slab = (np.arange(n_slab) + 0.5) / n_slab
S1, S2, S3 = np.meshgrid(e_slab, e_slab, e_slab, indexing="ij")
slab_fl = xr.DataArray(
    np.stack([0.2 + 0.1 * np.sin(2 * np.pi * S2), 0 * S1, 1 + 0 * S1]),
    dims=("component", "eta1", "eta2", "eta3"),
    coords={
        "component": [0, 1, 2],
        "eta1": e_slab,
        "eta2": ("eta2", e_slab, {"period": 1.0}),
        "eta3": ("eta3", e_slab, {"period": 1.0}),
        "X": (("eta1", "eta2", "eta3"), S1),
        "Y": (("eta1", "eta2", "eta3"), 2 * np.pi * S2),
        "Z": (("eta1", "eta2", "eta3"), 2 * np.pi * S3),
    },
    name="B",
)
edge_fl = slab_fl.plasma.analysis.field_lines(
    seeds={
        "eta1": 0.5,
        "eta2": np.linspace(0.02, 0.98, 25),
        "eta3": np.linspace(0.02, 0.98, 13),
    },
    direction="both",
    length=30.0,
)
save(edge_fl.plasma.plot.connection_length(), "connection_length.png")
save(edge_fl.plasma.plot.footprint(), "footprint.png")

# =============================================================================
# Magnetic topology: a tearing island's O- and X-points and its reconnected flux
# =============================================================================
n_cp = 64
e_cp = (np.arange(n_cp) + 0.5) / n_cp
C1, C2 = np.meshgrid(e_cp, e_cp, indexing="ij")
X_cp, Y_cp = 2 * np.pi * C1, 2 * np.pi * C2
t_cp = np.linspace(0, 6, 13)
A_cp = xr.DataArray(
    np.stack(
        [-np.cos(Y_cp) + 0.02 * np.exp(0.5 * ti) * np.cos(X_cp) for ti in t_cp]
    )[..., None],
    dims=("t", "eta1", "eta2", "eta3"),
    coords={
        "t": t_cp,
        "eta1": ("eta1", e_cp, {"period": 1.0}),
        "eta2": ("eta2", e_cp, {"period": 1.0}),
        "eta3": [0.0],
        "X": (("eta1", "eta2", "eta3"), X_cp[..., None]),
        "Y": (("eta1", "eta2", "eta3"), Y_cp[..., None]),
        "Z": (("eta1", "eta2", "eta3"), 0 * X_cp[..., None]),
    },
    name="A",
    attrs={"label": "$A$"},
)
with plasma_plots.figure(2, 1) as fig_cp:
    A_cp.plasma.plot.critical_points(
        coords="physical", t=-1, eta3=0, ax=fig_cp[0]
    )
    A_cp.plasma.analysis.reconnected_flux(
        relative=False
    ).plasma.plot.timeseries(fit=(2.0, 6.0), ax=fig_cp[1])
save(fig_cp, "critical_points.png")

# =============================================================================
# δf weights, marker density and losses, on synthetic markers
# =============================================================================
rng_df = np.random.default_rng(5)
n_df, nt_df = 400, 60
t_df = np.linspace(0, 20, nt_df)
w0_df = 1e-3 * rng_df.standard_normal(n_df)
w_df = w0_df[None] * np.exp(0.2 * t_df)[:, None]
eta1_df = rng_df.uniform(0.05, 0.95, n_df) ** 0.7
v_par_df = rng_df.normal(0, 1, n_df)
mu_df = rng_df.exponential(0.5, n_df)
prompt = np.abs(v_par_df) < 0.4 * np.sqrt(mu_df)
loss_step = np.where(
    prompt,
    rng_df.integers(3, 20, n_df),
    np.where(eta1_df > 0.85, rng_df.integers(20, nt_df, n_df), nt_df + 1),
)
alive_df = np.arange(nt_df)[:, None] < loss_step[None]


def _column(values, **attrs):
    return (("t", "marker"), np.where(alive_df, values, 0.0), attrs)


markers_df = xr.Dataset(
    {
        "eta1": _column(eta1_df[None] + 0 * w_df, label=r"$\eta_1$"),
        "x": _column(3 + 0 * w_df),
        "y": _column(0 * w_df),
        "z": _column(0.1 + 0 * w_df),
        "v_par": _column(v_par_df[None] + 0 * w_df, label=r"$v_\parallel$"),
        "mu": _column(mu_df[None] + 0 * w_df, label=r"$\mu$"),
        "weight": _column(w_df, label="$w$"),
    },
    coords={"t": t_df, "marker": np.arange(n_df)},
)
save(
    markers_df.plasma.plot.weight_histogram(t=[0, 10.0, -1], bins=40),
    "weight_histogram.png",
)
n_ref = xr.DataArray(
    np.linspace(0.01, 1, 50) ** 0.7 * 0
    + (1 - np.linspace(0.01, 1, 50) ** 2) ** 0.5,
    dims="eta1",
    coords={"eta1": np.linspace(0.01, 1, 50)},
    name="n",
    attrs={"label": "$n_0$"},
)
save(
    markers_df.plasma.plot.marker_density(
        x="eta1", bins=20, against=n_ref, t=0
    ),
    "marker_density.png",
)
with plasma_plots.figure(2, 1) as fig_df:
    markers_df.plasma.plot.lost_fraction(ax=fig_df[0])
    markers_df.plasma.plot.loss_map(ax=fig_df[1])
save(fig_df, "losses.png")

try:
    import plotly  # noqa: F401

    save_web_figure(
        lines_fl.plasma.plot.poincare(backend="plotly"), "plotly_poincare"
    )
except ImportError:
    print("skipped plotly_poincare.json (plotly unavailable)")

# ---------------------------------------------------------------------------------------------
# Charts and styles (guides/charts), phase space (guides/particles), geometry (guides/field-plots)
# ---------------------------------------------------------------------------------------------
from plasma_plots.charts import plot_breakdown, plot_matrix, plot_stacked  # noqa: E402
from plasma_plots.hero import from_array  # noqa: E402
from plasma_plots.theory.negative_ions import (  # noqa: E402
    electron_detachment_cross_section,
    mutual_neutralization_cross_section,
)
from plasma_plots.theory.parameters import proton_mass  # noqa: E402
from plasma_plots.theory.sheaths import child_langmuir  # noqa: E402

rng_ch = np.random.default_rng(7)

# a parameter scan: beamlet divergence over the extraction voltage, five seeds each
voltage_ch = np.linspace(4.0, 12.0, 9)
optimum_ch = 8.0
divergence_ch = xr.DataArray(
    6.0
    + 0.35 * (voltage_ch[:, None] - optimum_ch) ** 2
    + rng_ch.normal(0.0, 0.4, (9, 5)),
    dims=("voltage", "seed"),
    coords={
        "voltage": ("voltage", voltage_ch, {"label": "U_ex", "units": "kV"}),
        "seed": np.arange(5),
    },
    name="divergence",
    attrs={"label": "beamlet divergence", "units": "mrad"},
)
save(
    divergence_ch.plasma.plot.scan(
        samples="seed",
        band=True,
        label="PIC, 5 seeds",
        reference={
            "perveance match": lambda u: 6.0 + 0.35 * (u - optimum_ch) ** 2
        },
    ),
    "charts_scan.png",
)
try:
    import plotly  # noqa: F401

    save_web_figure(
        divergence_ch.plasma.plot.scan(samples="seed").to_plotly(),
        "plotly_scan",
    )
except ImportError:
    print("skipped plotly_scan.json (plotly unavailable)")

# a breakdown: the power deposited along a beamline
power_ch = xr.DataArray(
    [0.4e6, 1.9e6, 0.7e6, 3.6e6, 0.2e6],
    dims="component",
    coords={
        "component": [
            "grids",
            "neutralizer",
            "residual-ion dump",
            "calorimeter",
            "duct",
        ]
    },
    name="P",
    attrs={"label": "deposited power", "units": "W"},
)
save(
    power_ch.plasma.plot.breakdown(
        sort=True, total=True, scale=1e-6, xlabel="deposited power (MW)"
    ),
    "charts_breakdown.png",
)

# twin and stacked profiles
r_ch = np.linspace(0.0, 1.0, 80)
n_ch = field_array(
    "n",
    "$n_e$",
    "m$^{-3}$",
    1e19 * (1 - r_ch**2) ** 1.5 + 1e17,
    "r",
    {"r": r_ch},
)
Te_ch = field_array(
    "T_e", "$T_e$", "eV", 20 * (1 - r_ch**2) + 1, "r", {"r": r_ch}
)
Ti_ch = field_array(
    "T_i", "$T_i$", "eV", 8 * (1 - r_ch**2) ** 2 + 1, "r", {"r": r_ch}
)
phi_ch = field_array(
    "phi", r"$\phi$", "V", 3.0 * Te_ch.values, "r", {"r": r_ch}
)
save(n_ch.plasma.plot.twin(Te_ch, logy=(True, False)), "charts_twin.png")
save(
    plot_stacked(
        [n_ch, {"$T_e$": Te_ch, "$T_i$": Ti_ch}, phi_ch],
        height_ratios=[1, 1.4, 1],
    ),
    "charts_stacked.png",
)

# cross sections: tabulated points against the analytic fits of the theory module
energy_ch = np.geomspace(0.5, 300.0, 14)
catalogue_ch = xr.Dataset(
    {
        "electron detachment": (
            "energy",
            electron_detachment_cross_section(energy_ch)
            * (1 + 0.08 * rng_ch.normal(size=14)),
        ),
        "mutual neutralization": (
            "energy",
            mutual_neutralization_cross_section(energy_ch)
            * (1 + 0.08 * rng_ch.normal(size=14)),
        ),
    },
    coords={"energy": ("energy", energy_ch, {"label": "E", "units": "eV"})},
)
for name in catalogue_ch.data_vars:
    catalogue_ch[name].attrs["units"] = "m$^2$"
save(
    catalogue_ch.plasma.plot.cross_sections(
        reference={
            "detachment fit": electron_detachment_cross_section,
            "neutralization fit": mutual_neutralization_cross_section,
        },
        ylabel=r"$\sigma$ [m$^2$]",
    ),
    "charts_cross_sections.png",
)

# a roofline: measured codes against a laptop core's compute and bandwidth ceilings
cases_rf = xr.Dataset(
    {
        "intensity": ("case", [1.35, 1.42, 1.44, 4.14, 2.32, 10.66, 0.69]),
        "performance": ("case", [6.94, 9.33, 10.44, 13.1, 3.26, 6.68, 0.53]),
        "intensity_low": ("case", [1.33, 1.41, 1.42, 4.07, 2.11, 10.17, 0.59]),
        "intensity_high": ("case", [1.37, 1.43, 1.46, 4.22, 2.58, 11.2, 0.82]),
    },
    coords={
        "case": [
            "3D slab",
            "vectorised push",
            "vectorised deposit",
            "float32 markers",
            "1D Landau",
            "2D E×B",
            "1D two-stream",
        ]
    },
)
save(
    cases_rf.plasma.plot.roofline(
        compute={"FP64 AVX2 FMA": 80.6, "FP64 scalar": 13.1},
        bandwidth={"L1": 392.0, "L2": 147.0, "DRAM": 33.0},
        arrows=[
            ("3D slab", "vectorised push"),
            ("vectorised push", "vectorised deposit"),
            ("vectorised deposit", "float32 markers"),
        ],
        ylim=(0.1, 300),
    ),
    "charts_roofline.png",
)

# a matrix: the 5-point Laplacian on an 8 x 8 grid, split over four ranks
nx_ch = 8
eye_ch = np.eye(nx_ch)
second_ch = -2 * eye_ch + np.eye(nx_ch, k=1) + np.eye(nx_ch, k=-1)
laplace_ch = np.kron(eye_ch, second_ch) + np.kron(second_ch, eye_ch)
save(
    plot_matrix(laplace_ch, rank_boundaries=[16, 32, 48]), "charts_matrix.png"
)

# the Child-Langmuir law: a "measured" current density of a 1 cm proton diode
voltage_cl = np.linspace(2e3, 2e4, 10)
J_cl = xr.DataArray(
    child_langmuir(voltage_cl, 0.01, proton_mass)
    * (1 + 0.03 * rng_ch.normal(size=10)),
    dims="V",
    coords={"V": ("V", voltage_cl, {"label": "V", "units": "V"})},
    name="J",
    attrs={"label": "J (PIC)", "units": "A/m$^2$"},
)
save(
    J_cl.plasma.plot.child_langmuir(gap=0.01, mass=proton_mass),
    "charts_child_langmuir.png",
)

# a Dataset overview: profiles and a slice of one state
x_v = np.linspace(0.0, 1.0, 64)
y_v = np.linspace(0.0, 0.5, 32)
state_v = xr.Dataset(
    {
        "n": ("x", 1 + 0.5 * np.sin(2 * np.pi * x_v), {"label": "$n$"}),
        "u": ("x", 0.2 * np.cos(2 * np.pi * x_v), {"label": "$u$"}),
        "phi": (
            ("x", "y"),
            np.sin(2 * np.pi * x_v)[:, None] * np.cos(2 * np.pi * y_v)[None],
            {"label": r"$\phi$"},
        ),
    },
    coords={"x": x_v, "y": y_v},
)
save(state_v.plasma.plot.variables(), "variables.png")

# phase space of a two-stream instability: two species, and the weighted histogram
n_ps = 6000
x_ps = rng_ch.random(n_ps)
beam_ps = np.where(np.arange(n_ps) < n_ps // 2, 1.0, -1.0)
v_ps = beam_ps * (1 + 0.25 * np.sin(4 * np.pi * x_ps)) + rng_ch.normal(
    0, 0.12, n_ps
)
markers_ps = xr.Dataset(
    {
        "x": (("t", "marker"), x_ps[None], {"label": "$x$"}),
        "vx": (("t", "marker"), v_ps[None], {"label": "$v_x$"}),
        "w": (("t", "marker"), np.ones((1, n_ps))),
    },
    coords={
        "t": [12.0],
        "marker": np.arange(n_ps),
        "beam": ("marker", np.where(beam_ps > 0, "beam +", "beam -")),
    },
)
with plasma_plots.figure(2, 1, sharex=True) as fig_ps:
    markers_ps.plasma.plot.phase_space(
        x="x", v="vx", species="beam", t=-1, ax=fig_ps[0]
    )
    markers_ps.plasma.plot.phase_space(
        x="x",
        v="vx",
        kind="histogram",
        weight="w",
        bins=(64, 48),
        t=-1,
        ax=fig_ps[1],
    )
save(fig_ps, "phase_space_markers.png")

# electrodes over a potential, with labeled contour lines
x_g = np.linspace(0.0, 10.0, 121)
y_g = np.linspace(-4.0, 4.0, 97)
X_g, Y_g = np.meshgrid(x_g, y_g, indexing="ij")
phi_g = xr.DataArray(
    10.0
    * np.tanh((X_g - 5.0) / 2.0)
    * np.exp(-((Y_g / 3.5) ** 2) * (X_g > 3) * 0.3),
    dims=("x", "y"),
    coords={
        "x": ("x", x_g, {"units": "mm"}),
        "y": ("y", y_g, {"units": "mm"}),
    },
    name="phi",
    attrs={"label": r"$\phi$", "units": "kV"},
)
electrodes_g = [
    {"rectangle": (2.5, 1.5, 1.0, 2.5)},
    {"rectangle": (2.5, -4.0, 1.0, 2.5)},
    {"rectangle": (6.5, 1.0, 1.0, 3.0)},
    {"rectangle": (6.5, -4.0, 1.0, 3.0)},
]
save(
    phi_g.plasma.plot.slice(
        x="x",
        y="y",
        levels=8,
        symmetric=True,
        cmap="RdBu_r",
        overlays={"geometry": electrodes_g, "contour_labels": True},
    ),
    "slice_geometry.png",
)

# a domain as a technical drawing with its measurements (guides/field-plots); the shapes of
# plasma_plots.geometry draw like simgeometry's, without it
electrodes_d = [
    {"rectangle": (4.5, -3.0, 1.0, 6.0), "label": "anode"},
    {"circle": (1.5, 0.0, 0.8), "label": "cathode"},
]
save(
    plasma_plots.plot_domain(electrodes_d, unit="mm", colors=["0.45", "C1"]),
    "domain_dimensions.png",
)
# the same electrodes with boundary conditions, a radius, an angle, hatches and an extra distance
save(
    plasma_plots.plot_domain(
        [
            {
                "polygon": [[4.5, 5.5, 6.1, 4.9], [-3.0, -3.0, 3.0, 3.0]],
                "label": "anode",
            },
            {"circle": (1.5, 0.0, 0.8), "label": "cathode"},
        ],
        bounds=((0.0, -4.0), (8.0, 4.0)),
        unit="mm",
        colors=["0.45", "C1"],
        boundaries={
            "xmin": "cathode, 0 V",
            "xmax": "anode, 1 kV",
            "ymin": "periodic",
            "ymax": "periodic",
        },
        circles="radius",
        angles=True,
        hatch=True,
        extra_dimensions=[((1.5, 0.0), (4.5, -3.0))],
    ),
    "domain_features.png",
)

# the styles: one plot in three of them
t_st = np.linspace(0.0, 10.0, 200)
series_st = [
    xr.DataArray(
        np.cos(t_st * (1 + 0.2 * k)) * np.exp(-0.1 * k * t_st),
        dims="t",
        coords={"t": t_st},
        name=f"mode {k}",
    )
    for k in range(4)
]
for name in ("colorblind", "dark", "paper"):
    with plasma_plots.style(name):
        save(
            series_st[0].plasma.plot.timeseries(
                *series_st[1:], logy=False, title=name
            ),
            f"style_{name}.png",
        )

# =============================================================================
# Quadtrees: two clusters of charges, their tree and a Barnes-Hut walk
# =============================================================================
from plasma_plots.trees import build_quadtree, plot_quadtree  # noqa: E402

rng_qt = np.random.default_rng(0)
points_qt = np.clip(
    np.concatenate(
        [
            rng_qt.normal(-0.4, 0.12, (2, 600)),
            rng_qt.normal(0.35, 0.2, (2, 600)),
        ],
        axis=1,
    ),
    -0.99,
    0.99,
)
charges_qt = rng_qt.choice([-1.0, 1.0], points_qt.shape[1])
cells_qt = build_quadtree(points_qt, leaf_capacity=8, bounds=(0.0, 0.0, 1.0))
save(plot_quadtree(cells_qt, points=points_qt), "trees_depth.png")
save(plot_quadtree(cells_qt, color="count"), "trees_count.png")
save(
    plot_quadtree(
        cells_qt, points=points_qt, point_color=charges_qt, target=(0.3, -0.3)
    ),
    "trees_walk.png",
)
try:
    import plotly  # noqa: F401

    save_web_figure(
        plot_quadtree(
            cells_qt, points=points_qt, target=(0.3, -0.3), backend="plotly"
        ),
        "plotly_trees_walk",
    )
    # the tree following two clusters that orbit and spread
    from plasma_plots.trees import animate_quadtree  # noqa: E402

    angle_qt = np.linspace(0.0, 1.5 * np.pi, 30)
    rotation_qt = [
        np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        for a in angle_qt
    ]
    history_qt = [
        np.clip(r @ points_qt * (1.0 + 0.4 * a / angle_qt[-1]), -0.99, 0.99)
        for r, a in zip(rotation_qt, angle_qt)
    ]
    save_web_figure(
        animate_quadtree(
            points=history_qt,
            point_color=charges_qt,
            times=angle_qt,
            sweep="angle",
            bounds=(0.0, 0.0, 1.0),
            leaf_capacity=8,
            backend="plotly",
        ),
        "plotly_trees_movie",
    )
except ImportError:
    print("skipped plotly_trees_walk.json (plotly unavailable)")

# =============================================================================
# Refined meshes: a drifting blob on a quadtree mesh, its ranks and density
# =============================================================================
from plasma_plots.amr import (  # noqa: E402
    amr_cells,
    amr_to_grid,
    animate_amr,
    plot_amr,
)


def blob_mesh(centre, *, max_level=6, tolerance=0.08):
    """The leaves of a quadtree refined where a Gaussian blob varies, and the density there."""

    def density(x, y):
        r2 = (x - centre[0]) ** 2 + (y - centre[1]) ** 2
        return 0.05 + np.exp(-r2 / (2 * 0.06**2))

    leaves, stack = [], [((0.0, 0.0, 1.0, 1.0), 0)]
    while stack:
        (x0, y0, x1, y1), level = stack.pop()
        xs, ys = np.meshgrid(np.linspace(x0, x1, 5), np.linspace(y0, y1, 5))
        values = density(xs, ys)
        if level < max_level and values.max() - values.min() > tolerance:
            xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            for box in ((x0, y0, xm, ym), (xm, y0, x1, ym), (x0, ym, xm, y1)):
                stack.append((box, level + 1))
            stack.append(((xm, ym, x1, y1), level + 1))
        else:
            leaves.append((x0, y0, x1, y1, level))
    leaves = np.array(leaves)
    boxes = leaves[:, :4]  # a box of 1 mm
    centres = 0.5 * (leaves[:, :2] + leaves[:, 2:4])
    n = 1e17 * density(centres[:, 0], centres[:, 1])
    # four ranks along a Morton curve, each with about the same number of particles
    cells_at = np.minimum(
        (centres * 2**max_level).astype(int), 2**max_level - 1
    )
    key = np.zeros(len(leaves), dtype=np.int64)
    for bit in range(max_level):
        key |= ((cells_at[:, 0] >> bit) & 1) << (2 * bit)
        key |= ((cells_at[:, 1] >> bit) & 1) << (2 * bit + 1)
    order = np.argsort(key)
    work = (n * np.prod(leaves[:, 2:4] - leaves[:, :2], axis=1))[order]
    ranks = np.empty(len(leaves), dtype=int)
    ranks[order] = np.minimum(
        (4 * np.cumsum(work) / work.sum()).astype(int), 3
    )
    counts = np.rint(work[np.argsort(order)] / work.sum() * 2e4).astype(int)
    return (
        amr_cells(boxes, levels=leaves[:, 4], ranks=ranks, counts=counts),
        xr.DataArray(
            n, dims="cell", attrs={"label": "$n_i$", "units": "m$^{-3}$"}
        ),
    )


cells_amr, density_amr = blob_mesh((0.35, 0.45))
axes_amr = {"xlabel": "$x$ [mm]", "ylabel": "$y$ [mm]"}
try:
    import plotly  # noqa: F401

    save_web_figure(
        plot_amr(cells_amr, **axes_amr, backend="plotly"), "plotly_amr_levels"
    )
    save_web_figure(
        plot_amr(
            cells_amr, color="rank", fill=True, **axes_amr, backend="plotly"
        ),
        "plotly_amr_ranks",
    )
    save_web_figure(
        plot_amr(
            cells_amr, density_amr, log=True, **axes_amr, backend="plotly"
        ),
        "plotly_amr_density",
    )
    grid_amr = amr_to_grid(cells_amr, density_amr)
    grid_amr.x.attrs.update(units="mm")
    grid_amr.y.attrs.update(units="mm")
    save_web_figure(
        grid_amr.plasma.plot.slice(
            x="x",
            y="y",
            equal_aspect=True,
            overlays={"cells": cells_amr, "cell_linewidth": 0.5},
            backend="plotly",
        ),
        "plotly_amr_overlay",
    )
    times_amr = np.linspace(0.0, 1.0, 12)
    frames_amr = [
        blob_mesh((0.3 + 0.4 * s, 0.45 + 0.1 * s)) for s in times_amr
    ]
    save_web_figure(
        animate_amr(
            [c for c, _ in frames_amr],
            [n for _, n in frames_amr],
            times=times_amr,
            sweep=r"$\omega_{pe} t / 100$",
            log=True,
            **axes_amr,
            backend="plotly",
        ),
        "plotly_amr_movie",
    )

    # a front of heat that burns the ground it crosses, and a zoom into finer and finer grids
    grid_l = np.linspace(-1.0, 1.0, 96)
    x_l, y_l = np.meshgrid(grid_l, grid_l, indexing="ij")
    times_l = np.linspace(0.0, 1.0, 16)
    radius_l = np.hypot(x_l + 0.3, y_l + 0.2) * (
        1 + 0.2 * np.sin(5 * y_l + 3 * x_l)
    )
    ahead_l = radius_l[None] - 1.2 * times_l[:, None, None]
    axes_l = {"t": times_l, "x": grid_l, "y": grid_l}
    trees_l = 0.6 + 0.3 * np.sin(9 * x_l) * np.cos(7 * y_l)
    ground_l = xr.DataArray(
        trees_l * np.where(ahead_l > 0, 1.0, 0.1), axes_l, name="ground"
    )
    heat_l = xr.DataArray(
        np.exp(-((ahead_l / 0.06) ** 2)), axes_l, name="heat"
    )
    save_web_figure(
        ground_l.plasma.plot.animation(
            x="x",
            y="y",
            equal_aspect=True,
            cmap="YlGn",
            overlays={
                "layers": [
                    {
                        "data": heat_l.where(heat_l > 0.3),
                        "cmap": "inferno",
                        "colorbar": True,
                    }
                ]
            },
            backend="plotly",
        ),
        "plotly_layers",
    )

    def rings_l(width):
        x, y = 0.3 + width * grid_l, 0.2 + width * grid_l
        if width == 1.0:
            x = y = grid_l
        r = np.hypot(x[:, None] - 0.3, y[None] - 0.2)
        return xr.DataArray(
            np.sin(6 * np.log(r + 1e-9)), {"x": x, "y": y}, name="rings"
        )

    save_web_figure(
        rings_l(1.0).plasma.plot.zoom(
            (0.3, 0.2),
            200,
            frames=40,
            x="x",
            y="y",
            equal_aspect=True,
            overlays={"layers": [rings_l(4.0**-k) for k in range(1, 5)]},
            backend="plotly",
        ),
        "plotly_zoom",
    )
except ImportError:
    print("skipped plotly_amr_*.json (plotly unavailable)")

# =============================================================================
# Energy distributions: a Maxwellian with a depleted tail, and three regions
# =============================================================================
energy_ed = np.linspace(0.1, 40.0, 160)
rng_ed = np.random.default_rng(3)


def eedf_of(temperature, tail, noise):
    """An EEDF in eV with a tail beyond 15 eV depleted by inelastic collisions."""
    g = np.exp(-energy_ed / temperature) * np.where(
        energy_ed > 15.0, np.exp(-(energy_ed - 15.0) / tail), 1.0
    )
    return (
        np.sqrt(energy_ed)
        * g
        * (1.0 + noise * rng_ed.normal(size=energy_ed.size))
    )


energy_coord = (
    "energy",
    energy_ed,
    {"long_name": r"$\epsilon$", "units": "eV"},
)
eedf_ed = xr.DataArray(
    eedf_of(4.0, 3.0, 0.05),
    dims="energy",
    coords={"energy": energy_coord},
    attrs={"label": "Electron energy distribution"},
)
regions_ed = xr.DataArray(
    np.stack([eedf_of(t, 3.0, 0.05) for t in (2.5, 4.0, 6.0)]),
    dims=("region", "energy"),
    coords={
        "region": ["bulk", "sheath edge", "spoke"],
        "energy": energy_coord,
    },
    attrs={"label": "Electron energy distribution"},
)
try:
    import plotly  # noqa: F401

    save_web_figure(
        eedf_ed.plasma.plot.energy_distribution(
            fit=("maxwellian", "generalized"),
            window=(0.5, 15.0),
            backend="plotly",
        ),
        "plotly_eedf",
    )
    save_web_figure(
        regions_ed.plasma.plot.energy_distribution(
            window=(0.5, 12.0), backend="plotly"
        ),
        "plotly_eedf_regions",
    )
except ImportError:
    print("skipped plotly_eedf*.json (plotly unavailable)")

# =============================================================================
# Balances: an open system's energy, and particles per rank
# =============================================================================
rng_bal = np.random.default_rng(4)
t_bal = np.linspace(0.0, 20e-6, 401)
source_bal = 4e-3 * (1.0 + 0.3 * np.sin(2 * np.pi * t_bal / 8e-6))
loss_bal = 3e-3 * (1.0 + 0.2 * rng_bal.normal(size=t_bal.size))
energy_bal = np.empty(t_bal.size)
energy_bal[0] = 1.0
for i in range(1, t_bal.size):  # each step closed to the tolerance 1e-10
    energy_bal[i] = energy_bal[i - 1] + source_bal[i] - loss_bal[i]
    energy_bal[i] += 3e-11 * rng_bal.normal() * energy_bal[i]
log_bal = xr.Dataset(
    {
        "energy": ("t", energy_bal, {"label": "energy", "units": "J/m"}),
        "source": ("t", source_bal, {"label": "source", "units": "J/m"}),
        "wall_loss": ("t", loss_bal, {"label": "wall loss", "units": "J/m"}),
    },
    coords={"t": ("t", t_bal * 1e6, {"long_name": "$t$", "units": r"$\mu$s"})},
)
steps_bal = np.arange(60.0)
drift_bal = np.clip((steps_bal - 25.0) / 35.0, 0.0, None)[:, None]
particles_bal = xr.DataArray(
    2.5e5
    * (1.0 + 0.04 * rng_bal.normal(size=(60, 8)))
    * (1.0 + 0.6 * drift_bal * (np.arange(8) == 5) - 0.1 * drift_bal),
    dims=("t", "rank"),
    coords={
        "t": ("t", steps_bal, {"long_name": "step"}),
        "rank": np.arange(8),
    },
    attrs={"label": "particles"},
)
try:
    import plotly  # noqa: F401

    save_web_figure(
        log_bal.plasma.plot.energy_balance(
            energy="energy",
            sources="source",
            sinks="wall_loss",
            tolerance=1e-10,
            backend="plotly",
        ),
        "plotly_energy_balance",
    )
    save_web_figure(
        particles_bal.plasma.plot.load_balance(backend="plotly"),
        "plotly_load_balance",
    )
except ImportError:
    print("skipped plotly_*_balance.json (plotly unavailable)")

# =============================================================================
# A probe spectrum in Hz against the spread of a benchmark
# =============================================================================
t_pr = np.arange(0.0, 300e-6, 0.25e-6)
rng_pr = np.random.default_rng(5)
probe_pr = xr.DataArray(
    1e16
    * (
        1.0
        + 0.25 * np.sin(2 * np.pi * 43.8e3 * t_pr)
        + 0.06 * np.sin(2 * np.pi * 131e3 * t_pr + 1.0)
        + 0.05 * rng_pr.normal(size=t_pr.size)
    ),
    dims="t",
    coords={"t": ("t", t_pr, {"units": "s"})},
    attrs={"label": "$n_i$ at the probe", "units": "m$^{-3}$"},
)
try:
    import plotly  # noqa: F401

    save_web_figure(
        probe_pr.plasma.plot.power_spectrum(
            window="hann",
            peaks=2,
            ordinary=True,
            omega_max=250e3,
            frequencies={"benchmark": (41.1e3, 46.1e3)},
            backend="plotly",
        ),
        "plotly_spectral_benchmark",
    )
except ImportError:
    print("skipped plotly_spectral_benchmark.json (plotly unavailable)")

# an animated header picture from a travelling wave
t_h = np.linspace(0.0, 1.0, 40)
x_h = np.linspace(0.0, 4.0, 200)
wave_h = xr.DataArray(
    np.sin(np.pi * (x_h[None] - 2 * t_h[:, None]))
    * np.exp(-((x_h[None] - 2.6) ** 2) / 2.0),
    dims=("t", "x"),
    coords={"t": t_h, "x": x_h},
)
print(
    f"wrote {from_array(wave_h, tracer=True).save(OUT / 'hero_from_array.svg')}"
)


# =============================================================================
# Mapped domains (guides/geometry): a D-shaped ring from one formula, and a torus of that section
# =============================================================================
from plasma_plots.mapped_domains import plot_mapped_domain  # noqa: E402


class DShape:
    """A ring in the shape of a D."""

    ndim = 2
    bounds = ((0.3, 1.0), (0.0, 2 * np.pi))

    def physical(self, logical):
        r, t = logical
        bent = t + 0.4 * r * np.sin(t)
        return 3 + r * np.cos(bent), 1.6 * r * np.sin(t)


class DTorus:
    """The ring turned around the vertical axis."""

    ndim = 3
    bounds = (*DShape.bounds, (0.0, 2 * np.pi))

    def physical(self, logical):
        r, t, z = logical
        big, height = DShape().physical((r, t))
        return big * np.cos(z), -big * np.sin(z), height


save_web_figure(
    plot_mapped_domain(DShape(), backend="plotly"), "plotly_mapped_domain"
)
save_web_figure(
    plot_mapped_domain(DTorus(), cells=(6, 24, 32)), "plotly_mapped_torus"
)

plt.close("all")
print("done")
