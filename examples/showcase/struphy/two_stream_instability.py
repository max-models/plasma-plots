"""Struphy: two-stream instability

Two electron beams pass through each other, and the wave they drive rolls them up into holes in phase space: a particle-in-cell run of Struphy.

[Struphy](https://struphy-hub.github.io/) follows the electrons as markers, in the electric field that
their own current drives (the Vlasov–Ampère equations), and bins them in position and velocity while
it runs. The beams move at $\\pm 2.4$ with a thermal spread of 0.5. A small ripple in their density
grows until its field is strong enough to trap electrons, which then circle in the troughs of the
wave. The holes that they leave in phase space attract each other and merge.

The output needs no conversion: `out.evaluate` returns the distribution function as a labeled array,
and the film is `f.plasma.plot.animation(x="eta1", y="v1")`.
"""

import os
import tempfile

os.environ["OMP_NUM_THREADS"] = "1"  # the fastest for so few markers

from struphy import (
    BinningPlot,
    BoundaryParameters,
    DerhamOptions,
    EnvironmentOptions,
    LoadingParameters,
    SavingParameters,
    Simulation,
    SortingParameters,
    Time,
    WeightsParameters,
    domains,
    grids,
    maxwellians,
    perturbations,
)
from struphy.models import VlasovAmpereOneSpecies

model = VlasovAmpereOneSpecies(alpha=1.0, epsilon=-1.0)
model.kinetic_ions.set_markers(
    loading_params=LoadingParameters(
        ppc=1000, seed=1, moments=(0.0, 0.0, 0.0, 2.5, 1.0, 1.0)
    ),
    weights_params=WeightsParameters(),
    boundary_params=BoundaryParameters(),
    sorting_params=SortingParameters(boxes_per_dim=(16, 1, 1), do_sort=True),
    saving_params=SavingParameters(
        binning_plots=(
            BinningPlot(
                slice="e1_v1", n_bins=(128, 90), ranges=((0.0, 1.0), (-6.0, 6.0))
            ),
        )
    ),
    bufsize=0.4,
)
for propagator in vars(model.propagators).values():
    if hasattr(propagator, "Options"):
        propagator.options = propagator.Options()
model.initial_poisson.options = model.initial_poisson.Options(stab_mat="M0")


def beams(ripple=None):
    """Two beams of half the density each, with a ripple in it."""
    return [
        maxwellians.Maxwellian3D(n=(0.5, ripple), u1=(velocity, None), vth1=(0.5, None))
        for velocity in (2.4, -2.4)
    ]


right, left = beams()
model.kinetic_ions.var.add_background(right + left)
right, left = beams(perturbations.ModesCos(ls=(1, 2, 3), amps=(1e-3, 3e-3, 1e-3)))
model.kinetic_ions.var.add_initial_condition(right + left)

with tempfile.TemporaryDirectory() as folder:
    out = Simulation(
        model=model,
        env=EnvironmentOptions(
            out_folders=folder, sim_folder="two_stream", save_step=5
        ),
        time_opts=Time(dt=0.2, Tend=50.0),
        domain=domains.Cuboid(r1=62.8),
        grid=grids.TensorProductGrid(num_elements=(64, 1, 1)),
        derham_opts=DerhamOptions(degree=(2, 1, 1)),
    ).run()
    f = out.evaluate("kinetic_ions/e1_v1_density/f").load()

film = f.plasma.plot.animation(
    x="eta1", y="v1", max_frames=50, robust=True, cmap="magma", backend="plotly"
)
film.fig.show()
