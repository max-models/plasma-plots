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

import warnings
from dataclasses import dataclass

import numpy as np
from methodcard import method

from plasma_plots.theory.kinetic import _newton, _out, _response
from plasma_plots.theory.special import plasma_dispersion

_SQRT2 = np.sqrt(2.0)
#: The points of the first search for the modes of a finer slab.
COARSE = 128
# growth below this part of the largest frequency of the slab is not told from an undamped wave
FLOOR = 1e-7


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
        self.profiles = density, temperature, electrons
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

    def determinant(self, omega):
        """ln det A(ω) up to a constant, and its derivative in ω, ``(m,)`` each.

        Row i of A φ = 0 gives φ_{i+1} from φ_i and φ_{i−1}. Over the whole slab that is a
        2 × 2 matrix M(ω) with det M = 1, and a mode is a periodic φ (trace M = 2) or, between
        walls, one that starts and ends at zero. No pole: the response is entire in ω.
        """
        diagonal, slope = self.diagonal(omega), -self.ions(omega, derivative=1)
        # the steps (φ_i, φ_{i−1}) → (φ_{i+1}, φ_i) as ((a, b), (c, d)), and d/dω of them
        right, left = self.right[:, None], self.left[:, None]
        zero = np.zeros_like(diagonal)
        steps = (diagonal / right, zero - left / right, zero + 1, zero)
        slopes = (slope / right, zero, zero, zero)
        size = np.zeros(omega.size)  # the logarithm of all factors
        while steps[0].shape[0] > 1:
            n = steps[0].shape[0]
            odd = [m[n - 1 :] if n % 2 else m[:0] for m in (*steps, *slopes)]
            (a, b, c, d), (p, q, r, t) = (
                [m[1 : n - n % 2 : 2] for m in part] for part in (steps, slopes)
            )
            (e, f, g, h), (u, v, w, x) = (
                [m[0 : n - n % 2 : 2] for m in part] for part in (steps, slopes)
            )
            products = [a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h]
            changes = [
                p * e + q * g + a * u + b * w,
                p * f + q * h + a * v + b * x,
                r * e + t * g + c * u + d * w,
                r * f + t * h + c * v + d * x,
            ]
            # evanescent solutions grow without bound: keep the products near one
            factor = 1.0 / np.max([np.abs(m) for m in products], axis=0)
            size = size + np.sum(np.log(factor), axis=0)
            both = [
                np.concatenate([m * factor, rest])
                for m, rest in zip((*products, *changes), odd, strict=True)
            ]
            steps, slopes = both[:4], both[4:]
        value, change = steps[0][0], slopes[0][0]
        if self.periodic:
            value, change = (
                value + steps[3][0] - 2 * np.exp(size),
                change + slopes[3][0],
            )
        return np.log(value) - size, change / value

    def contour(self, box, resolution=1.0, rounds=30):
        """ln det A and its derivative around the rectangle ``box = (left, right, floor, top)``.

        Returns the points, the change of ln det A between them and its derivative at them, or
        None if the path cannot be resolved. An interval is halved until its change, its derivatives
        and the value at its middle agree on a smooth curve (closer for a lower ``resolution``).
        """
        left, right, floor, top = box
        # dense near the slow frequencies, where the modes and the Landau resonances are
        slow = np.geomspace(FLOOR * self.scale, 10 * self.scale, 100)
        along = np.concatenate([-slow[::-1], [0.0], slow])
        along = [left, *along[(along > left) & (along < right)], right]
        up = [floor, *slow[(slow > floor) & (slow < top)], top]
        path = np.concatenate(
            [
                np.array(along) + 1j * floor,
                right + 1j * np.array(up[1:]),
                np.array(along[-2::-1]) + 1j * top,
                left + 1j * np.array(up[-2::-1]),
            ]
        )
        value, slope = self.determinant(path)
        open_ = np.ones(path.size - 1, dtype=bool)  # intervals still to check
        for _ in range(rounds):
            change = np.diff(value)
            change = change.real + 1j * np.angle(np.exp(1j * change.imag))
            if not np.isfinite(change).all():
                return None
            if not open_.any():
                return path, change, slope
            at = np.flatnonzero(open_)
            step = path[at + 1] - path[at]
            middle = 0.5 * (path[at] + path[at + 1])
            more = self.determinant(middle)
            # the slopes of modes on both sides of a point cancel, so the ends of an interval can
            # look smooth with a turn between them: its middle must lie on the cubic too
            cubic = 0.5 * change[at] + 0.125 * step * (slope[at] - slope[at + 1])
            error = more[0] - value[at] - cubic
            error = np.abs(error.real + 1j * np.angle(np.exp(1j * error.imag)))
            slopes = np.maximum(np.abs(slope[at]), np.abs(slope[at + 1]))
            wide = (slopes * np.abs(step) > resolution) | (error > 0.05 * resolution)
            wide |= np.abs(change[at]) > 0.8 * resolution
            open_[at] = wide
            path = np.insert(path, at + 1, middle)
            value = np.insert(value, at + 1, more[0])
            slope = np.insert(slope, at + 1, more[1])
            open_ = np.insert(open_, at + 1, wide)
        return None

    def count(self, box):
        """The number of modes in the rectangle of :meth:`contour`; None if unresolved."""
        around = self.contour(box)
        if around is None:
            return None
        return round(around[1].imag.sum() / (2 * np.pi))

    def remaining(self, known, box, rng, depth=12):
        """Estimates of the modes in the rectangle besides ``known``.

        The integral of ω^k d ln det A around it is 2πi times the sum of ω^k over its modes
        (Delves and Lyness 1967); without the known ones the sums give a polynomial. A
        rectangle with more than a few others is cut in two.
        """
        left, right, floor, top = box
        around = self.contour(box, resolution=0.5)
        inside = known[(known.real > left) & (known.real < right)]
        inside = inside[(inside.imag > floor) & (inside.imag < top)]
        number = 0
        if around is not None:
            path, change, slope = around
            number = round(change.imag.sum() / (2 * np.pi)) - inside.size
        if (around is None or number > 3) and depth:
            # not in the middle, where the purely growing modes of a symmetric slab lie
            part = rng.uniform(0.35, 0.65)
            if right - left > 2 * (top - floor):
                middle = left + part * (right - left)
                halves = (left, middle, floor, top), (middle, right, floor, top)
            else:
                middle = floor * (top / floor) ** part
                halves = (left, right, floor, middle), (left, right, middle, top)
            found = [self.remaining(known, half, rng, depth - 1) for half in halves]
            return np.concatenate(found)
        if number <= 0:
            return np.empty(0, dtype=complex)
        # ln det A between two points as the cubic with its values and derivatives
        nodes, weights = np.polynomial.legendre.leggauss(6)
        at, weights = 0.5 * (nodes[:, None] + 1), 0.5 * weights[:, None]
        step = np.diff(path)
        rate = (
            6 * at * (1 - at) * change
            + (1 - 4 * at + 3 * at**2) * step * slope[:-1]
            + (3 * at**2 - 2 * at) * step * slope[1:]
        )
        centre, size = 0.5 * (left + right) + 1j * floor, max(right - left, top - floor)
        points = (path[:-1] + at * step - centre) / size
        powers = np.arange(1, number + 1)
        sums = np.array(
            [
                np.sum(weights * rate * points**k) / (2j * np.pi)
                - np.sum(((inside - centre) / size) ** k)
                for k in powers
            ]
        )
        # Newton's identities: the polynomial with these sums of powers of its roots
        polynomial = np.ones(number + 1, dtype=complex)
        for k in powers:
            polynomial[k] = -np.sum(polynomial[:k][::-1] * sums[:k]) / k
        return centre + np.roots(polynomial) * size

    def others(self, known, floor, reach, rng, sums=False, tol=1e-7, maxiter=40):
        """Modes in the rectangle of :meth:`count` besides ``known``, by Newton's method.

        On det A(ω)/Π(ω − known), which has no zero at the known modes any more, from
        frequencies drawn by ``rng`` or, with ``sums``, from those of :meth:`remaining`.
        """
        # from slow resonant modes to fast drift waves, and around the known ones
        between = np.array([[30 * floor, 0.2 * reach]] * 2)
        if known.size:
            between[1] = 0.5 * np.abs(known).min(), 2 * np.abs(known).max()
        lower, upper = np.log(np.repeat(between, 48, axis=0)).T
        sizes = np.exp(rng.uniform(lower, upper))
        omega = sizes * np.exp(1j * rng.uniform(0.0, np.pi, sizes.size))
        if sums:
            # in a rectangle around the known ones, or else in the whole
            near = min(1.5 * np.abs(known).max(initial=0.0), reach)
            for size in (near, reach) if known.size else (reach,):
                left = self.remaining(known, (-size, size, floor, size), rng)
                if left.size:
                    omega = left
                    break
        found = []
        for _ in range(maxiter):
            _, change = self.determinant(omega)
            change = change - np.sum(1.0 / (omega[:, None] - known), axis=1)
            step = 1.0 / change
            # steps no longer than half the frequency: far from the modes det A is flat
            step = step * np.minimum(1.0, 0.5 * np.abs(omega) / np.abs(step))
            omega = omega - step
            done = np.abs(step) <= tol * np.abs(omega)
            found.extend(omega[done])
            # far below the axis det A grows without bound, and no start comes back
            near = (np.abs(omega) < reach) & (omega.imag > -np.abs(omega.real) - floor)
            omega = omega[~done & near]
            if omega.size == 0:
                break
        new = []
        for w in found:
            if floor < w.imag < reach and abs(w.real) < reach:
                if all(abs(w - other) > 1e-8 * abs(w) for other in new):
                    new.append(w)
        return np.array(new, dtype=complex)

    def complete(self, omega, phi):
        """Add the growing modes that are missing.

        Returns the frequencies and vectors, and how many are still missing (None if the
        growing modes cannot be counted).
        """
        # the undamped waves of cold ions lie on the real axis: count above it
        floor = FLOOR * self.scale
        # beyond this |ω| the response of the ions is below n/T_e: no mode
        reach = 10 * self.scale
        number = self.count((-reach, reach, floor, reach))
        growing = omega[omega.imag > floor]
        rng = np.random.default_rng(0)
        for attempt in range(20):
            if number is None or growing.size >= number:
                break
            new = self.others(growing, floor, reach, rng, sums=attempt % 2 == 1)
            new = new[: number - growing.size]
            if new.size == 0:
                continue
            vectors = rng.standard_normal((self.density.size, new.size))
            # At a mode's frequency a few solves leave its potential only. (No refinement by
            # polish: it can go over to a neighbour, whose potential looks much the same.)
            for _ in range(4):
                vectors = self.solve(self.diagonal(new), vectors)
                vectors = vectors / np.abs(vectors).max(axis=0)
            kept = np.isfinite(vectors).all(axis=0)
            new, vectors = new[kept], vectors[:, kept]
            omega, phi = np.append(omega, new), np.hstack([phi, vectors])
            growing = np.append(growing, new)
        return omega, phi, None if number is None else max(number - growing.size, 0)

    def search(self, coarse=None):
        """All growing modes and some damped ones: what :meth:`complete` returns.

        ``coarse`` is the same slab on fewer points: its modes are the starts then.
        """
        if coarse is None:
            omega, centres = self.starts()
            phi = self.bumps(centres)
        else:
            omega, phi, _ = coarse.search()
            x, xp = self.x[self.inside], coarse.x[coarse.inside]
            period = self.length if self.periodic else None
            # between walls φ is flat from the outermost point on: a start only
            phi = np.stack([np.interp(x, xp, v, period=period) for v in phi.T], axis=-1)
        return self.complete(*self.distinct(*self.polish(omega, phi)))

    @staticmethod
    def distinct(omega, phi, converged):
        """The converged modes, each once."""
        first = []
        for i in np.flatnonzero(converged):
            if all(abs(omega[i] - omega[j]) > 1e-8 * abs(omega[j]) for j in first):
                first.append(i)
        return omega[first], phi[:, first]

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
    lower Re ω first. They are found from many starts, the roots of the local dispersion
    relation along x. The growing modes are then counted (the turns of det A(ω) around the
    upper half plane, for growth rates above 10⁻⁷ of the largest k∥ √(T_i + T_e) plus
    diamagnetic frequencies) and the missing ones added, so that the list holds all of them,
    and the first is the fastest growing. Of the damped modes it holds those that a start has
    led to. For one mode of interest take the one nearest to a frequency out of the list, or
    give ``guesses``.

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
        Starting frequencies, used instead of the built-in ones; the growing modes are not
        counted then. Several give the modes that any of them leads to, sorted likewise: the
        first is the fastest growing of those.

    Returns
    -------
    list of SlabMode
        The modes found, from the fastest-growing to the most damped; empty if no start
        converged. Without a gradient every mode is damped. Modes that coincide (a slab that
        holds the same profile twice) are listed once each if they grow.

    Raises
    ------
    ValueError
        If ``k_parallel`` is zero, a profile is not positive or does not fit the grid,
        ``points`` is below 4, ``length`` is not positive, ``ky`` not finite,
        ``debye_length`` negative, ``boundary`` unknown, or ``guesses`` empty or not finite.

    Warns
    -----
    RuntimeWarning
        If a growing mode is known to be missing from the list, or they could not be counted.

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
    if not np.isfinite(points) or points != int(points) or points < 4:
        raise ValueError(f"points must be a whole number of at least 4; got {points!r}")
    if not (np.isfinite(length) and length > 0):
        raise ValueError(f"length must be positive; got {length!r}")
    if not np.isfinite(ky):
        raise ValueError(f"ky must be finite; got {ky!r}")
    if not (np.isfinite(debye_length) and debye_length >= 0):
        raise ValueError(f"debye_length must not be negative; got {debye_length!r}")
    points = int(points)

    def slab_of(density, ion_temperature, electron_temperature, points):
        return _Slab(
            float(ky),
            float(k_parallel),
            density,
            ion_temperature,
            electron_temperature,
            float(length),
            points,
            boundary == "periodic",
            float(debye_length),
        )

    profiles = (density, ion_temperature, electron_temperature)
    slab = slab_of(*profiles, points)
    if guesses is not None:
        guesses = np.asarray(guesses, dtype=complex).ravel()
        if guesses.size == 0 or not np.isfinite(guesses).all():
            raise ValueError("guesses must be one or more finite frequencies")
    slab.ions(np.zeros(1))  # refuses k_parallel = 0 before any search
    with np.errstate(all="ignore"):
        if guesses is None:
            coarse = None
            if points > 2 * COARSE:
                cells = np.arange(COARSE if slab.periodic else COARSE + 1) / COARSE
                period = length if slab.periodic else None
                coarse = slab_of(
                    *(
                        np.interp(cells * length, slab.x, values, period=period)
                        for values in slab.profiles
                    ),
                    COARSE,
                )
            omega, phi, missing = slab.search(coarse)
        else:
            size = slab.density.size
            at = np.unique(np.linspace(0, size - 1, 16).round().astype(int))
            omega, centres = np.repeat(guesses, at.size), np.tile(at, guesses.size)
            omega, phi = slab.distinct(*slab.polish(omega, slab.bumps(centres)))
            missing = 0
    if missing is None or missing > 0:
        found = "could not be counted" if missing is None else f"lack {missing}"
        warnings.warn(
            f"slab_modes: the growing modes {found}; the list may not hold the fastest",
            RuntimeWarning,
            stacklevel=2,
        )
    modes = []
    # equal growth rates differ in the last digits only: order those by Re ω
    for i in np.lexsort((omega.real, -_rounded(omega, digits=8)[1])):
        potential = np.zeros(slab.x.shape, dtype=complex)
        potential[slab.inside] = phi[:, i]
        potential = potential / potential[np.argmax(np.abs(potential))]
        modes.append(SlabMode(complex(omega[i]), slab.x, potential))
    return modes
