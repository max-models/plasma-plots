"""Ion-temperature-gradient modes and drift waves of a plasma slab in a straight magnetic field.

Drift-kinetic ions (guiding centres with the E×B drift and the motion along B) and electrons that
answer the potential adiabatically, in a uniform field without shear. The density and the
temperatures vary along x only; a mode has the wavenumber k_y across B and x, and k∥ along B:
:func:`ion_response` is the local kinetic response of the ions, :func:`slab_modes` solves the
radial eigenvalue problem for given profiles.

Units
-----
Lengths in ρ₀ = √(m_i T₀)/(eB), times in 1/Ω_i = m_i/(eB), temperatures in T₀, densities in n₀ and
the potential in T₀/e; hence speeds in √(T₀/m_i). A wave along k_y > 0 with ω > 0 moves in the
electron diamagnetic direction where the density falls with x.

All frequencies are complex for ``exp(i(k_y y + k∥ z − ωt))``: a positive imaginary part is a growth
rate, a negative one a damping rate.

Examples
--------
A temperature gradient steeper than the density gradient drives the ion-temperature-gradient
mode; in a periodic slab it grows equally fast on both sides of the hot region:

>>> import numpy as np
>>> wave = 2 * np.pi / 20
>>> modes = slab_modes(
...     0.5,
...     0.01,
...     density=lambda x: 1 + 0.1 * np.cos(wave * x),
...     ion_temperature=lambda x: 1 + 0.7 * np.cos(wave * x),
...     length=20.0,
... )
>>> [
...     complex(round(mode.omega.real, 5), round(mode.omega.imag, 5))
...     for mode in modes[:2]
... ]
[(-0.00915+0.00749j), (0.00915+0.00749j)]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from methodcard import method

from plasma_plots.theory.kinetic import _newton, _out, _response
from plasma_plots.theory.special import plasma_dispersion

_SQRT2 = np.sqrt(2.0)


def _positive(name, values):
    """The values as a float array; an error unless all are positive and finite."""
    values = np.asarray(values, dtype=float)
    if not (np.isfinite(values).all() and (values > 0).all()):
        raise ValueError(f"{name} must be positive and finite everywhere")
    return values


@method(
    equations={
        "response": r"\frac{\delta n_i}{n_i} = -\frac{e\phi}{T_i}\left[1 + zZ - \frac{k_y T_i}{eB\omega}\left(zZ\left(\frac{n_i'}{n_i} - \frac{T_i'}{2T_i}\right) + \frac{T_i'}{T_i}z^2(1 + zZ)\right)\right]",
        "argument": r"z = \frac{\omega}{\sqrt 2\,|k_\parallel|\,v_{ti}}, \qquad v_{ti} = \sqrt{T_i/m_i}",
    },
    assumptions=(
        r"$\omega \ll \Omega_i$ and $k_\perp\rho_i \ll 1$: guiding centres without gyro-averages",
        r"uniform straight $\mathbf B$; the gradients are those at the point, for a Maxwellian background",
        r"$Z$ is the plasma dispersion function, continued below the real axis (Landau)",
    ),
    references=(
        "[Kadomtsev and Pogutse, Turbulence in Toroidal Systems, Rev. Plasma Phys. 5 (1970)]",
    ),
)
def ion_response(
    omega,
    ky,
    k_parallel,
    density_gradient=0.0,
    temperature_gradient=0.0,
    temperature=1.0,
    derivative=0,
):
    """Compute the density response of drift-kinetic ions to a potential, at given gradients.

    With z = ω/(√2 |k∥| √T_i), the plasma dispersion function Z and W = 1 + z Z(z),

    δn_i/(n_i φ) = −(1/T_i) [W − (k_y T_i/ω) (z Z (n'/n − T'/(2T)) + (T'/T) z² W)],

    the velocity integral of the linearized drift-kinetic equation for a Maxwellian with the
    gradients n'/n and T'/T along x. Below the real axis it is the analytic continuation
    (Landau's), so that damped modes come out right. For ω → 0 it is finite, for
    ω ≫ k∥ √T_i it tends to that of cold ions, −(k_y/ω) n'/n + k∥²/ω².

    Parameters
    ----------
    omega : complex or array_like
        The frequency ω in units of Ω_i.
    ky : float or array_like
        The wavenumber across B and the gradients, in units of 1/ρ₀.
    k_parallel : float or array_like
        The wavenumber along B, nonzero, in units of 1/ρ₀; its sign does not matter.
    density_gradient : float or array_like, optional
        n'/n, the derivative of ln n along x, in units of 1/ρ₀. Default: ``0.0``.
    temperature_gradient : float or array_like, optional
        T_i'/T_i, the derivative of ln T_i along x, in units of 1/ρ₀. Default: ``0.0``.
    temperature : float or array_like, optional
        T_i in units of T₀, positive. Default: ``1.0``.
    derivative : {0, 1}, optional
        1 for the derivative of the response in ω. Default: ``0``.

    Returns
    -------
    complex or numpy.ndarray
        δn_i/(n_i φ), in units of e/T₀, or its derivative in ω.

    Raises
    ------
    ValueError
        If ``k_parallel`` is zero (the ions have no motion along B, and the response no
        kinetic part), ``temperature`` is not positive or ``derivative`` is not 0 or 1.

    See Also
    --------
    slab_modes : The modes of a slab with given profiles.

    Examples
    --------
    >>> # a static potential: −1/T_i
    >>> ion_response(1e-9j, ky=0.5, k_parallel=0.01).real
    -0.99999...
    """
    if derivative not in (0, 1):
        raise ValueError(f"derivative must be 0 or 1; got {derivative!r}")
    k = np.abs(np.asarray(k_parallel, dtype=float))
    if not (np.isfinite(k).all() and (k > 0).all()):
        raise ValueError(
            "k_parallel must be finite and nonzero: at k_parallel = 0 the response has no "
            "parallel motion and the ions no Landau resonance"
        )
    temperature = _positive("temperature", temperature)
    transit = _SQRT2 * k * np.sqrt(temperature)
    z = np.asarray(omega, dtype=complex) / transit
    w, dw = _response(z)
    # Z itself, without the division (W − 1)/z near zero
    small = np.abs(z) < 1
    near = plasma_dispersion(np.where(small, z, 0.5))
    dispersion = np.where(small, near, (w - 1) / np.where(small, 1.0, z))
    slope = np.asarray(density_gradient, dtype=float) - 0.5 * np.asarray(
        temperature_gradient, dtype=float
    )
    heat = np.asarray(temperature_gradient, dtype=float)
    drift = np.asarray(ky, dtype=float) * temperature / transit
    if derivative == 0:
        value = w - drift * (dispersion * slope + heat * z * w)
    else:
        value = (dw - drift * (-2 * w * slope + heat * (w + z * dw))) / transit
    return _out(-value / temperature)


@dataclass(frozen=True)
class SlabMode:
    """A mode of a plasma slab, from :func:`slab_modes`.

    Attributes
    ----------
    omega : complex
        The frequency ω in units of Ω_i; its imaginary part is the growth rate.
    x : numpy.ndarray
        The grid points, in units of ρ₀.
    potential : numpy.ndarray
        The complex eigenfunction φ(x), with the largest |φ| equal to 1 (and φ real there).
    """

    omega: complex
    x: np.ndarray
    potential: np.ndarray

    @property
    def growth_rate(self) -> float:
        """The growth rate, the imaginary part of ω (negative for a damped mode)."""
        return self.omega.imag


def _solve_tridiagonal(diagonal, lower, upper, rhs):
    """Solve tridiagonal systems along axis 0 for a batch of diagonals (Thomas' algorithm).

    ``diagonal`` and ``rhs`` are ``(n, batch)``, ``lower[i]`` couples row i to i − 1 and
    ``upper[i]`` row i to i + 1; both are ``(n,)``.
    """
    n = diagonal.shape[0]
    ratio, x = np.empty_like(diagonal), np.array(rhs, dtype=complex)
    pivot = diagonal[0]
    x[0] = x[0] / pivot
    for i in range(1, n):
        ratio[i - 1] = upper[i - 1] / pivot
        pivot = diagonal[i] - lower[i] * ratio[i - 1]
        x[i] = (x[i] - lower[i] * x[i - 1]) / pivot
    for i in range(n - 2, -1, -1):
        x[i] -= ratio[i] * x[i + 1]
    return x


def _rounded(omega, digits):
    """The real and imaginary parts, rounded to ``digits`` digits of |ω|."""
    unit = 10.0 ** (np.floor(np.log10(np.abs(omega) + 1e-300)) - digits)
    return np.round(omega.real / unit) * unit, np.round(omega.imag / unit) * unit


class _Slab:
    """The discretized eigenvalue problem A(ω) φ = 0 of :func:`slab_modes`.

    A(ω) is tridiagonal (with corners if periodic) and symmetric; every method takes a batch of
    frequencies ``(m,)`` with their vectors ``(n, m)``.
    """

    def __init__(
        self,
        ky,
        k_parallel,
        density,
        ion_temperature,
        electron_temperature,
        length,
        points,
        periodic,
        debye_length,
    ):
        self.x = np.arange(points if periodic else points + 1) * length / points
        self.h = h = length / points
        self.length, self.periodic = length, periodic

        def profile(name, values):
            if callable(values):
                values = values(self.x)
            values = _positive(name, values)
            if values.ndim and values.shape != self.x.shape:
                raise ValueError(
                    f"{name} needs one value per grid point, {self.x.size} here; "
                    f"got shape {values.shape}"
                )
            return np.broadcast_to(values, self.x.shape)

        # the points where φ is unknown: all, or those between the two walls
        self.inside = inside = slice(None) if periodic else slice(1, -1)

        def gradient(values):
            log = np.log(values)
            return ((np.roll(log, -1) - np.roll(log, 1)) / (2 * h))[inside]

        density = profile("density", density)
        temperature = profile("ion_temperature", ion_temperature)
        electrons = profile("electron_temperature", electron_temperature)
        self.ky, self.k_parallel = ky, k_parallel
        self.density = density[inside]
        self.temperature = temperature[inside]
        # the electrons drive the drift and sound waves of cold ions
        self.total_temperature = (temperature + electrons)[inside]
        self.density_gradient = gradient(density)
        self.temperature_gradient = gradient(temperature)
        # −div⊥(n ∇⊥φ) − λ_D² ∇²φ + (n/T_e) φ, without the part of the x differences
        vacuum = debye_length**2
        self.local = self.density * (ky**2 + 1 / electrons[inside]) + vacuum * (
            ky**2 + k_parallel**2
        )
        between = (0.5 * (density + np.roll(density, -1)) + vacuum) / h**2
        self.right, self.left = between[inside], np.roll(between, 1)[inside]

    def ions(self, omega, derivative=0):
        """n δn_i/(n φ), the ion density per potential, ``(n, m)``."""
        return self.density[:, None] * ion_response(
            omega,
            self.ky,
            self.k_parallel,
            self.density_gradient[:, None],
            self.temperature_gradient[:, None],
            self.temperature[:, None],
            derivative,
        )

    def diagonal(self, omega):
        """The diagonal of A(ω), ``(n, m)``."""
        return (self.local + self.left + self.right)[:, None] - self.ions(omega)

    def apply(self, diagonal, phi):
        """A φ."""
        up, down = np.roll(phi, -1, axis=0), np.roll(phi, 1, axis=0)
        if not self.periodic:
            up[-1] = down[0] = 0
        return diagonal * phi - self.right[:, None] * up - self.left[:, None] * down

    def solve(self, diagonal, rhs):
        """A⁻¹ rhs; the corners of a periodic A by the Sherman–Morrison formula."""
        if not self.periodic:
            return _solve_tridiagonal(diagonal, -self.left, -self.right, rhs)
        corner = -self.left[0]
        gamma = -diagonal[0]
        cut = diagonal.copy()
        cut[0] -= gamma
        cut[-1] -= corner**2 / gamma
        u = np.zeros_like(diagonal)
        u[0], u[-1] = gamma, corner
        m = diagonal.shape[1]
        both = _solve_tridiagonal(
            np.hstack([cut, cut]), -self.left, -self.right, np.hstack([rhs, u])
        )
        y, z = both[:, :m], both[:, m:]
        ratio = corner / gamma
        return y - z * (y[0] + ratio * y[-1]) / (1 + z[0] + ratio * z[-1])

    def polish(self, omega, phi, tol=1e-12, maxiter=40):
        """Iterate frequencies and vectors to modes; returns them and which have converged.

        A(ω) is symmetric (not Hermitian), so φᵀA(ω)φ/φᵀA'(ω)φ is a Newton step in ω whose error
        is of second order in that of φ (a Rayleigh quotient iteration).
        """
        omega, phi = np.array(omega, dtype=complex), np.array(phi, dtype=complex)
        converged = np.zeros(omega.shape, dtype=bool)
        active = np.arange(omega.size)
        for _ in range(maxiter):
            w = omega[active]
            slope = -self.ions(w, derivative=1)
            diagonal = self.diagonal(w)
            v = self.solve(diagonal, slope * phi[:, active])
            v = v / np.abs(v).max(axis=0)
            step = np.sum(v * self.apply(diagonal, v), axis=0) / np.sum(
                slope * v * v, axis=0
            )
            omega[active], phi[:, active] = w - step, v
            done = np.abs(step) <= tol * np.abs(w)
            converged[active[done]] = True
            # frequencies that run away have no mode near them
            keep = np.isfinite(step) & ~done & (np.abs(w - step) < 1e6 * self.scale)
            active = active[keep]
            if active.size == 0:
                break
        return omega, phi, converged

    @property
    def scale(self):
        """A frequency that no mode of interest exceeds by much: k∥ c_s and the drifts."""
        drift = np.abs(self.ky) * self.total_temperature
        gradients = np.abs(self.density_gradient) + np.abs(self.temperature_gradient)
        transit = np.abs(self.k_parallel) * np.sqrt(self.total_temperature)
        return float(np.max(transit + drift * gradients))

    def bumps(self, centres):
        """A localized vector around each of the unknowns ``centres``, ``(n, m)``."""
        x = np.arange(self.density.size) * self.h
        distance = np.abs(x[:, None] - x[centres])
        if self.periodic:
            distance = np.minimum(distance, self.length - distance)
        return np.exp(-((distance / (0.1 * self.length)) ** 2))

    def starts(self, positions=16, harmonics=6):
        """Frequencies and vectors to start from: the modes of the local dispersion relation.

        At ``positions`` along x and for ``harmonics`` radial wavenumbers, the roots of
        n (k² + 1/T_e) = n δn_i/(n φ) reached from the sound and drift frequencies.
        """
        n = self.density.size
        at = np.unique(np.linspace(0, n - 1, positions).round().astype(int))
        temperature = self.temperature[at, None, None]
        gradients = (
            self.density_gradient[at, None, None],
            self.temperature_gradient[at, None, None],
        )
        waves = (2 * np.pi * np.arange(harmonics) / self.length) ** 2
        left = (self.local / self.density)[at, None, None] + waves[None, :, None]
        total = self.total_temperature[at, None, None]
        transit = np.abs(self.k_parallel) * np.sqrt(total)
        drift = np.abs(self.ky) * total * sum(np.abs(g) for g in gradients)
        size = np.concatenate([transit, 3 * transit, drift, 0.3 * drift], axis=-1)
        signs = np.array([1 + 0.5j, 1 - 0.3j, -1 + 0.5j, -1 - 0.3j])
        guesses = (size[..., None] * signs).reshape(at.size, 1, -1)
        guesses = np.broadcast_to(guesses, (at.size, harmonics, guesses.shape[-1]))

        def local(omega, derivative=0):
            ions = ion_response(
                omega, self.ky, self.k_parallel, *gradients, temperature, derivative
            )
            return -ions if derivative else left - ions

        omega, found = _newton(local, lambda w: local(w, 1), guesses)
        found &= (np.abs(omega) < 20 * self.scale) & (omega.imag > -np.abs(omega.real))
        centres = np.broadcast_to(at[:, None, None], omega.shape)[found]
        omega = omega[found]
        if omega.size == 0:
            return omega, centres
        # one start for each group of close roots at a position
        key = np.stack([centres, *_rounded(omega, digits=1)])
        _, first = np.unique(key, axis=1, return_index=True)
        return omega[first], centres[first]


@method(
    equations={
        "field": r"-\nabla_\perp\cdot\left(\frac{n\,m_i}{B^2}\nabla_\perp\phi\right) - \varepsilon_0\nabla^2\phi + \frac{e^2 n}{T_e}\phi = e\,\delta n_i[\phi]",
        "mode": r"\phi(x, y, z, t) = \hat\phi(x)\, e^{i(k_y y + k_\parallel z - \omega t)}",
    },
    order=2,
    assumptions=(
        r"the assumptions of the ion response; electrons with $\delta n_e = n\,e\phi/T_e$ ($\omega \ll k_\parallel v_{te}$)",
        r"uniform straight $\mathbf B$ without shear; the polarization density of the ions at long wavelength",
        r"centred differences in $x$ for the operator and for the gradients of $\ln n$, $\ln T_i$",
    ),
    references=(
        "[Kadomtsev and Pogutse, Turbulence in Toroidal Systems, Rev. Plasma Phys. 5 (1970)]",
        "[Cowley, Kulsrud and Sudan, Phys. Fluids B 3, 2767 (1991)](https://doi.org/10.1063/1.859913)",
    ),
)
def slab_modes(
    ky,
    k_parallel,
    density,
    ion_temperature,
    length,
    electron_temperature=1.0,
    points=128,
    boundary="periodic",
    debye_length=0.0,
    guesses=None,
):
    """Compute the modes of a slab with drift-kinetic ions and adiabatic electrons.

    Solves the radial eigenvalue problem for φ(x) exp(i(k_y y + k∥ z − ωt)),

    −∇⊥·(n ∇⊥φ) − λ_D² ∇²φ + (n/T_e) φ = δn_i[φ],

    with the polarization density of the ions on the left and their guiding-centre density
    (:func:`ion_response`, with the gradients at each x) on the right, by second-order
    differences on a uniform grid.

    A slab has many modes: radial harmonics, and in a periodic slab a pair on the two sides of a
    symmetric profile that grow equally fast and move in opposite directions. The modes come
    sorted by growth, the fastest-growing first, and of an equally growing pair the one with the
    lower Re ω first; both are returned. They are found from many starts, the roots of
    the local dispersion relation along x, so the first one is the fastest growing unless the
    potential of a faster one resembles none of these; for one mode of interest, give
    ``guesses``, or take the mode nearest to a frequency out of the list.

    Parameters
    ----------
    ky : float
        The wavenumber across B and x, in units of 1/ρ₀.
    k_parallel : float
        The wavenumber along B, nonzero, in units of 1/ρ₀.
    density, ion_temperature : callable, array_like or float
        n(x)/n₀ and T_i(x)/T₀, positive: functions of x, or the values at the grid points
        ``x = i length/points``: ``i = 0 ... points − 1`` in a periodic slab, and
        ``i = 0 ... points`` between walls.
    length : float
        The length of the slab along x, in units of ρ₀.
    electron_temperature : callable, array_like or float, optional
        T_e(x)/T₀, likewise. Default: ``1.0``.
    points : int, optional
        The number of cells along x, at least 4. Default: ``128``.
    boundary : {"periodic", "zero"}, optional
        A periodic slab, or φ = 0 at x = 0 and x = length. Default: ``"periodic"``.
    debye_length : float, optional
        λ_D = √(ε₀T₀/(n₀e²)) in units of ρ₀, for the vacuum term of the field equation.
        Default: ``0.0`` (left out: a quasi-neutral plasma).
    guesses : complex or array_like of complex, optional
        Starting frequencies, used instead of the built-in ones.

    Returns
    -------
    list of SlabMode
        The modes found, from the fastest-growing to the most damped; empty if no start
        converged. Without a gradient every mode is damped.

    Raises
    ------
    ValueError
        If ``k_parallel`` is zero, a profile is not positive or does not fit the grid,
        ``points`` is below 4, ``length`` is not positive, ``ky`` not finite,
        ``debye_length`` negative or ``boundary`` unknown.

    See Also
    --------
    ion_response : The local response of the ions.
    plasma_plots.theory.waves.drift_wave : The limit of cold ions.

    Examples
    --------
    The drift wave of cold ions between two walls, ω = k_y T_e/L_n/(1 + k⊥² T_e):

    >>> import numpy as np
    >>> modes = slab_modes(
    ...     0.5,
    ...     1e-4,
    ...     density=lambda x: np.exp(-x / 50),
    ...     ion_temperature=1e-4,
    ...     length=10.0,
    ...     boundary="zero",
    ... )
    >>> mode = min(modes, key=lambda mode: abs(mode.omega - 0.0074))
    >>> round(mode.omega.real, 5)
    0.00742
    """
    if boundary not in ("periodic", "zero"):
        raise ValueError(f"boundary must be 'periodic' or 'zero'; got {boundary!r}")
    if points != int(points) or points < 4:
        raise ValueError(f"points must be a whole number of at least 4; got {points!r}")
    if not (np.isfinite(length) and length > 0):
        raise ValueError(f"length must be positive; got {length!r}")
    if not np.isfinite(ky):
        raise ValueError(f"ky must be finite; got {ky!r}")
    if not (np.isfinite(debye_length) and debye_length >= 0):
        raise ValueError(f"debye_length must not be negative; got {debye_length!r}")
    slab = _Slab(
        float(ky),
        float(k_parallel),
        density,
        ion_temperature,
        electron_temperature,
        float(length),
        int(points),
        boundary == "periodic",
        float(debye_length),
    )
    slab.ions(np.zeros(1))  # refuses k_parallel = 0 before any search
    with np.errstate(all="ignore"):
        if guesses is None:
            omega, centres = slab.starts()
        else:
            guesses = np.asarray(guesses, dtype=complex).ravel()
            size = slab.density.size
            at = np.unique(np.linspace(0, size - 1, 16).round().astype(int))
            omega, centres = np.repeat(guesses, at.size), np.tile(at, guesses.size)
        omega, phi, converged = slab.polish(omega, slab.bumps(centres))
    omega, phi = omega[converged], phi[:, converged]
    modes, seen = [], []
    # equal growth rates differ in the last digits only: order those by Re ω
    for i in np.lexsort((omega.real, -_rounded(omega, digits=8)[1])):
        if any(abs(omega[i] - other) <= 1e-8 * abs(other) for other in seen):
            continue
        seen.append(omega[i])
        potential = np.zeros(slab.x.shape, dtype=complex)
        potential[slab.inside] = phi[:, i]
        potential = potential / potential[np.argmax(np.abs(potential))]
        modes.append(SlabMode(complex(omega[i]), slab.x, potential))
    return modes
