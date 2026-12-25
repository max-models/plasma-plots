"""Gyrokinetic modes of a plasma slab in a straight magnetic field, with every order of k⊥ρ_i.

The slab of :mod:`plasma_plots.theory.slab`, with ions that feel the potential averaged over
their Larmor circle and whose density is that of the particles, not of the guiding centres. Same
units: lengths in ρ₀ = √(m_i T₀)/(eB), times in 1/Ω_i.

Examples
--------
At k_y ρ₀ = 0.8 the Larmor circles take a quarter off the growth of the drift-kinetic mode:

>>> import numpy as np
>>> from plasma_plots.theory.slab import slab_modes
>>> profiles = [
...     lambda x, a=a: 1 + a * np.cos(2 * np.pi * x / 20) for a in (0.1, 0.7)
... ]
>>> fluid_like = slab_modes(0.8, 0.01, *profiles, length=20.0)[0]
>>> full = gyrokinetic_slab_modes(
...     0.8, 0.01, *profiles, length=20.0, points=32
... )[0]
>>> round(full.growth_rate / fluid_like.growth_rate, 2)
0.75
"""

from __future__ import annotations

import numpy as np
from methodcard import method
from scipy.special import j0, roots_legendre

from plasma_plots.theory.slab import SlabMode, _positive, slab_modes
from plasma_plots.theory.special import plasma_dispersion


class _Gyrokinetic:
    """The eigenvalue problem A(ω) φ = 0 on a periodic grid, for one frequency at a time."""

    def __init__(
        self,
        ky,
        k_parallel,
        density,
        ion_temperature,
        electron_temperature,
        length,
        points,
        debye_length,
        velocities,
    ):
        self.x = x = np.arange(points) * length / points
        self.ky, self.k_parallel = ky, abs(k_parallel)

        def profile(name, values):
            values = _positive(name, values(x) if callable(values) else values)
            if values.ndim and values.shape != x.shape:
                raise ValueError(
                    f"{name} needs one value per grid point, {x.size} here; "
                    f"got shape {values.shape}"
                )
            return np.broadcast_to(values, x.shape)

        n = profile("density", density)
        self.temperature = t = profile("ion_temperature", ion_temperature)
        electrons = profile("electron_temperature", electron_temperature)
        kx = 2 * np.pi * np.fft.fftfreq(points, length / points)
        forward = np.fft.fft(np.eye(points), axis=0)

        def multiply(factor):
            """The matrix that multiplies by ``factor(k_x)`` in Fourier space."""
            return np.fft.ifft(factor[:, None] * forward, axis=0)

        # the highest mode of an even number of points has no derivative on the grid
        slope = 1j * np.where(2 * np.abs(np.fft.fftfreq(points)) == 1, 0.0, kx)
        self.density_gradient = (multiply(slope) @ np.log(n)).real
        self.temperature_gradient = (multiply(slope) @ np.log(t)).real
        across = np.sqrt(kx**2 + ky**2)
        # one set of v⊥ for all x, so that the average of a node is one matrix: up to seven
        # thermal speeds of the hottest ions, close enough together for the coldest ones and for J0
        fastest = 7 * np.sqrt(t.max())
        if velocities is None:
            cold = 16 * np.sqrt(t.max() / t.min())
            velocities = int(np.ceil(cold + across.max() * fastest / np.pi))
        nodes, weights = roots_legendre(velocities)
        speeds = 0.5 * fastest * (nodes + 1)
        self.energies = energies = speeds**2 / 2
        share = (0.5 * fastest * weights * speeds)[:, None] / t
        share = share * np.exp(-energies[:, None] / t)
        share = share / share.sum(axis=0)
        #: n f⊥/T_i of each v⊥, and its average over the Larmor circle
        self.weight = n * share / t
        self.average = [multiply(j0(across * np.sqrt(2 * e))).real for e in energies]
        static = np.diag(n / electrons) + debye_length**2 * (
            multiply(across**2 + k_parallel**2).real
        )
        for e, weight, average in zip(energies, self.weight, self.average, strict=True):
            ring = multiply(j0(np.abs(kx) * np.sqrt(2 * e))).real @ weight
            static = static + np.diag(ring) - average @ (weight[:, None] * average)
        self.static = static

    def matrix(self, omega):
        """A(ω): electrons, vacuum and polarization, less the density of the gyrocentres."""
        t, slope_t = self.temperature, self.temperature_gradient
        z = omega / (np.sqrt(2 * t) * self.k_parallel)
        zz = z * plasma_dispersion(z)
        total = self.static.astype(complex)
        for e, weight, average in zip(
            self.energies, self.weight, self.average, strict=True
        ):
            drive = zz * (self.density_gradient + slope_t * (e / t - 1.5))
            drive = drive + slope_t * z**2 * (1 + zz)
            response = weight * (1 + zz - self.ky * t / omega * drive)
            total += average @ (response[:, None] * average)
        return total

    def polish(self, omega, tol=1e-10, maxiter=60):
        """The mode that inverse iteration from ``omega`` leads to, ``(ω, φ)``, or None."""
        reach = 100 * abs(omega)
        phi = np.linalg.svd(self.matrix(omega))[2][-1].conj()
        for _ in range(maxiter):
            h = 1e-6 * abs(omega)
            slope = (self.matrix(omega + h) - self.matrix(omega - h)) / (2 * h)
            new = np.linalg.solve(self.matrix(omega), slope @ phi)
            step = 1.0 / np.vdot(phi, new)
            omega, phi = omega - step, new / np.linalg.norm(new)
            # far below the axis the response overflows
            if not (0 < abs(omega) < reach and omega.imag > -2 * abs(omega.real)):
                return None
            if abs(step) < tol * abs(omega):
                return omega, phi
        return None


@method(
    equations={
        "field": r"\frac{e^2 n}{T_e}\phi - \varepsilon_0\nabla^2\phi + \sum_{v_\perp}\left[\langle n F_\perp/T_i\rangle\phi - \langle (n F_\perp/T_i)\langle\phi\rangle\rangle\right] = e\,\delta n_{gc}[\langle\phi\rangle]",
        "average": r"\langle\phi\rangle_{\mathbf k} = J_0(k_\perp v_\perp/\Omega_i)\,\phi_{\mathbf k}",
    },
    assumptions=(
        r"gyrocentres with a Maxwellian of the local $n(x)$ and $T_i(x)$; electrons with $\delta n_e = n\,e\phi/T_e$",
        r"uniform straight $\mathbf B$ without shear, a periodic slab; Fourier modes in $x$, Gauss–Legendre nodes in $v_\perp$",
        "the modes that the given starting frequencies lead to, without a count",
    ),
    references=(
        "[Cowley, Kulsrud and Sudan, Phys. Fluids B 3, 2767 (1991)](https://doi.org/10.1063/1.859913)",
    ),
)
def gyrokinetic_slab_modes(
    ky,
    k_parallel,
    density,
    ion_temperature,
    length,
    electron_temperature=1.0,
    points=48,
    debye_length=0.0,
    guesses=None,
    velocities=None,
):
    """Compute the modes of a periodic slab with gyrokinetic ions and adiabatic electrons.

    The problem of :func:`plasma_plots.theory.slab.slab_modes` for any k⊥ρ_i: the potential
    that moves a gyrocentre is averaged over its Larmor circle, its charge is spread over that
    circle, and the polarization is that of the whole Maxwellian. At long wavelengths the two
    agree.

    Parameters
    ----------
    ky, k_parallel, density, ion_temperature, length, electron_temperature, debye_length
        As in :func:`plasma_plots.theory.slab.slab_modes`. The density is that of the
        gyrocentres; callables must be periodic in ``length``.
    points : int, optional
        The number of points along x, at least 4. Default: ``48``; the error falls
        exponentially with it for smooth profiles.
    guesses : complex or array_like of complex, optional
        Starting frequencies. Default: the first drift-kinetic modes, moved to the growing
        side, and multiples of the first.
    velocities : int, optional
        The number of nodes in v⊥. Default: enough for the coldest ions and the shortest
        waves of the grid.

    Returns
    -------
    list of SlabMode
        The modes found, from the fastest-growing on; of an equally growing pair the one with
        the lower Re ω first. They are not counted: a slab can have others that no start leads
        to.

    Raises
    ------
    ValueError
        If ``k_parallel`` is zero, a profile is not positive or does not fit the grid,
        ``points`` is below 4 or ``guesses`` is empty or not finite.
    """
    if not np.isfinite(k_parallel) or k_parallel == 0:
        raise ValueError(f"k_parallel must be finite and not zero; got {k_parallel!r}")
    if points != int(points) or points < 4:
        raise ValueError(f"points must be a whole number of at least 4; got {points!r}")
    if guesses is None:
        first = slab_modes(
            ky,
            k_parallel,
            density,
            ion_temperature,
            length,
            electron_temperature,
            points=points if not callable(density) else max(points, 64),
            debye_length=debye_length,
        )[:6]
        size = abs(first[0].omega)
        guesses = [
            complex(m.omega.real, max(m.omega.imag, 0.1 * size)) for m in first
        ] + [s * f * size + 0.5j * f * size for s in (-1, 1) for f in (0.5, 1, 2, 3)]
    guesses = np.asarray(guesses, dtype=complex).ravel()
    if guesses.size == 0 or not np.isfinite(guesses).all():
        raise ValueError("guesses must be one or more finite frequencies")
    problem = _Gyrokinetic(
        float(ky),
        float(k_parallel),
        density,
        ion_temperature,
        electron_temperature,
        float(length),
        int(points),
        float(debye_length),
        None if velocities is None else int(velocities),
    )
    found = []
    with np.errstate(all="ignore"):
        for guess in guesses:
            try:
                mode = problem.polish(guess)
            except np.linalg.LinAlgError:  # a singular or overflowing matrix on the way
                mode = None
            if mode and all(abs(mode[0] - w) > 1e-7 * abs(w) for w, _ in found):
                found.append(mode)
    # equal growth rates differ in the last digits only: order those by Re ω
    digits = 1e-7 * max((abs(w) for w, _ in found), default=1.0)
    found.sort(key=lambda m: (-round(m[0].imag / digits), m[0].real))
    return [
        SlabMode(complex(w), problem.x, phi / phi[np.argmax(np.abs(phi))])
        for w, phi in found
    ]
