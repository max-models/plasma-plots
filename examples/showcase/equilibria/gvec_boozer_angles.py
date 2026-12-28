"""GVEC: a stellarator in Boozer angles

The strength of the field on the flux surfaces of a stellarator, from the axis to the edge, in the angles where field lines are straight.

[GVEC](https://gvec.readthedocs.io) computes the equilibrium of a stellarator with three field
periods, the one of its own tutorial, in a few seconds and evaluates it on Boozer angles.
`plasma_plots.from_gvec` reads its Dataset, and the film walks outwards through the flux surfaces:
`b.plasma.plot.animation(x="zeta_B", y="theta_B", sweep="rho")`. Particles that are trapped between
two maxima of the field along a line decide how well a stellarator confines, so these contours are
what an optimisation shapes: straight ones would make it quasi-symmetric.

More of GVEC's equilibria are in the guide [GVEC equilibria](/plasma-plots/guides/gvec/).
"""

import os
import tempfile

os.environ.setdefault("OMP_NUM_THREADS", "2")  # before importing gvec

import gvec  # noqa: E402
import numpy as np  # noqa: E402

import plasma_plots  # noqa: E402

parameters = {
    "ProjectName": "stellarator",
    "which_hmap": 1,
    "PhiEdge": 1.0,
    "iota": {"type": "polynomial", "coefs": [0.625, 0.35]},
    "pres": {"type": "polynomial", "coefs": [1.0, -1.0], "scale": 1000.0},
    "nfp": 3,
    "X1_b_cos": {(0, 0): 3.0, (1, 0): 1.0, (1, 1): 0.4},
    "X2_b_sin": {(1, 0): 1.0, (1, 1): -0.4, (0, 1): -0.25},
    "init_average_axis": True,
    "sgrid_nElems": 2,
    "X1_mn_max": [3, 3],
    "X2_mn_max": [3, 3],
    "LA_mn_max": [3, 3],
    "X1X2_deg": 5,
    "LA_deg": 5,
    "totalIter": 1000,
    "minimize_tol": 1.0e-6,
}
with tempfile.TemporaryDirectory() as folder:
    state = gvec.run(parameters, runpath=folder, quiet=True).state
    surfaces = plasma_plots.from_gvec(
        state.evaluate_sfl(
            "mod_B",
            "N_FP",
            rho=np.linspace(0.05, 1.0, 9),
            theta=96,
            zeta=128,
            sfl="boozer",
        )
    )

# The field is smooth in rho: nine surfaces are enough for a film of 32
b = surfaces.mod_B.interp(rho=np.linspace(0.05, 1.0, 32), method="cubic")
film = b.plasma.plot.animation(
    x="zeta_B", y="theta_B", sweep="rho", levels=14, cmap="viridis", backend="plotly"
)
film.fig.show()
