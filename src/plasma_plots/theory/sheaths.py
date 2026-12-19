"""Sheaths, space-charge-limited flow, probes and low-pressure discharges, in SI units.

Densities are in m⁻³, temperatures in eV (k_B T / e), voltages in V, lengths in m and currents in
A, as in :mod:`~plasma_plots.theory.parameters`. Ions have the mass ``mass_number × m_p`` and the
charge ``charge_number × e``; the functions that apply to any particle (space-charge-limited
flow, probes) take ``mass`` in kg and ``charge`` in C instead, with the electron as the default.

Contents
--------
* **Sheaths**: :func:`bohm_speed`, :func:`bohm_current_density`, :func:`floating_potential`,
  :func:`sheath_width`, and :func:`kinetic_sheath`, the collisionless kinetic source sheath
  and sheath of a planar source with several ion species and wall emission (virtual
  cathode included).
* **Space-charge-limited flow**: :func:`child_langmuir` (planar, with an optional injection
  speed), :func:`child_langmuir_mixture` (several species, e.g. gas and metal ions, with
  charge-exchange collisions),
  :func:`jaffe_limit` (planar, the limit of an injected beam),
  :func:`child_langmuir_emitter` (a finite strip or disc) and :func:`langmuir_blodgett`
  (coaxial cylinders and concentric spheres).
* **Probes**: :func:`oml_current` and :func:`ion_saturation_current`.
* **Transport and breakdown**: :func:`ambipolar_diffusion`, :func:`bohm_diffusion`,
  :func:`paschen_breakdown` and :func:`mean_free_path`.

Conventions
-----------
* **Potentials** are magnitudes unless stated: ``voltage`` is the potential difference that
  accelerates (or repels) the particles, never negative in the result of a sheath width.
  :func:`floating_potential` is the exception and returns the (negative) wall potential relative
  to the plasma.
* **Sheath-edge density** is the bulk density times exp(−1/2) in the Bohm current: the
  presheath drop of Te/2 of a collisionless plasma.

References
----------
M. A. Lieberman and A. J. Lichtenberg, Principles of Plasma Discharges and Materials
Processing, 2nd ed. (Wiley, 2005).

F. F. Chen, Introduction to Plasma Physics and Controlled Fusion, 3rd ed. (Springer, 2016).

I. Langmuir and K. B. Blodgett, Phys. Rev. 24, 49 (1924).

L. Schiesko, D. Wünderlich and I. M. Montellano, J. Appl. Phys. 127, 033302 (2020).

Examples
--------
The Bohm speed and ion saturation current density of a 1e18 m⁻³, 5 eV hydrogen plasma:

>>> print(
...     f"{bohm_speed(5.0):.4g} m/s, {bohm_current_density(1e18, 5.0):.4g} A/m²"
... )
2.188e+04 m/s, 2127 A/m²
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from plasma_plots.theory.parameters import (
    boltzmann_constant,
    debye_length,
    electron_mass,
    elementary_charge,
    ev_to_joule,
    proton_mass,
    sound_speed,
    vacuum_permittivity,
)

_e = elementary_charge
_SHEATH_EDGE = math.exp(-0.5)

#: Constants (A in 1/(Pa m), B in V/(Pa m)) of the Paschen law for some gases, converted from
#: the usual 1/(cm Torr) and V/(cm Torr). These are fits of the first Townsend coefficient,
#: α/p = A exp(−B p/E), valid only over a limited range of E/p (V/(cm Torr)), with the
#: values of the standard compilation (Raizer, Gas Discharge Physics, Springer 1991):
#: air A = 15, B = 365, E/p = 100-800 (also Bazelyan and Raizer, Spark Discharge, p. 32; as
#: 112.5 /(kPa cm) and 2737.5 V/(kPa cm), Husain and Nema, IEEE Trans. Electr. Insul. 1982);
#: N2 12, 342, 100-600; H2 5, 130, 150-600; He 3, 34, 20-150; Ne 4, 100, 100-400; Ar 12, 180,
#: 100-600. Verification: air, Ar and the E/p ranges of air, N2 and H2 were checked against
#: secondary web tables, Ne and the He, Ne and Ar ranges were not found in a source; He B = 34
#: (not 25) follows the tabulations (arXiv:2206.13440, B = 26 /mbar = 34.7; arXiv:1612.07170).
PASCHEN_GASES = {
    name: (a / (1e-2 * 133.322368), b / (1e-2 * 133.322368))
    for name, (a, b) in {
        "air": (15.0, 365.0),
        "N2": (12.0, 342.0),
        "H2": (5.0, 130.0),
        "He": (3.0, 34.0),
        "Ne": (4.0, 100.0),
        "Ar": (12.0, 180.0),
    }.items()
}


def _out(value):
    return np.asarray(value, dtype=float)[()]


def _array(value):
    return np.asarray(value, dtype=float)


# ---------------------------------------------------------------------------------------------
# Sheaths
# ---------------------------------------------------------------------------------------------
def bohm_speed(
    electron_temperature,
    ion_temperature=0.0,
    mass_number=1,
    charge_number=1,
    ion_gamma=1.0,
):
    """Compute the Bohm speed u_B = √((Z T_e + γ_i T_i) / m_i) at the sheath edge.

    Parameters
    ----------
    electron_temperature : float or array_like
        Electron temperature T_e, in eV.
    ion_temperature : float or array_like, optional
        Ion temperature T_i, in eV. Default: ``0`` (cold ions).
    mass_number : float or array_like, optional
        Ion mass in proton masses. Default: ``1``.
    charge_number : float or array_like, optional
        Ion charge number Z. Default: ``1``.
    ion_gamma : float, optional
        Adiabatic index γ_i of the ions. Default: ``1`` (isothermal ions; the fluid Bohm
        criterion with 3 gives the 1-D adiabatic ions of :func:`parameters.sound_speed`).

    Returns
    -------
    float or numpy.ndarray
        u_B, in m/s: the speed the ions have to reach at the sheath edge.

    References
    ----------
    Lieberman and Lichtenberg, section 6.2: u_B = √(e T_e / M) for cold ions.

    Chen, Introduction to Plasma Physics, section 8.2.

    Examples
    --------
    >>> print(f"{bohm_speed(5.0):.4g} m/s")  # hydrogen
    2.188e+04 m/s
    >>> print(f"{bohm_speed(5.0, mass_number=40):.4g} m/s")  # argon
    3460 m/s
    """
    return sound_speed(
        electron_temperature,
        ion_temperature,
        mass_number=mass_number,
        charge_number=charge_number,
        electron_gamma=1.0,
        ion_gamma=ion_gamma,
    )


def bohm_current_density(
    density, electron_temperature, mass_number=1, charge_number=1, ion_temperature=0.0
):
    """Compute the ion current density J = Z e n_s u_B to a wall, with n_s = n exp(−1/2).

    Parameters
    ----------
    density : float or array_like
        Plasma density n far from the wall (the bulk density), in m⁻³.
    electron_temperature : float or array_like
        Electron temperature T_e, in eV.
    mass_number : float or array_like, optional
        Ion mass in proton masses. Default: ``1``.
    charge_number : float or array_like, optional
        Ion charge number Z. Default: ``1``.
    ion_temperature : float or array_like, optional
        Ion temperature T_i, in eV, entering the Bohm speed. Default: ``0``.

    Returns
    -------
    float or numpy.ndarray
        J, in A/m².

    References
    ----------
    Lieberman and Lichtenberg, section 6.2: n_s = n₀ exp(−1/2) ≈ 0.61 n₀ and J = e n_s u_B.

    Examples
    --------
    >>> print(f"{bohm_current_density(1e18, 5.0):.4g} A/m²")
    2127 A/m²
    """
    n = _array(density)
    u_b = bohm_speed(electron_temperature, ion_temperature, mass_number, charge_number)
    return _out(_SHEATH_EDGE * charge_number * _e * n * u_b)


def ion_saturation_current(
    density,
    electron_temperature,
    area,
    mass_number=1,
    charge_number=1,
    ion_temperature=0.0,
):
    """Compute the ion saturation current I = Z e n_s u_B A of a strongly negative planar probe.

    Valid when the sheath is thin compared with the probe (otherwise see :func:`oml_current`).

    Parameters
    ----------
    density : float or array_like
        Plasma density n, in m⁻³.
    electron_temperature : float or array_like
        Electron temperature T_e, in eV.
    area : float or array_like
        Collecting area A, in m².
    mass_number, charge_number, ion_temperature
        As in :func:`bohm_current_density`.

    Returns
    -------
    float or numpy.ndarray
        I, in A (positive: the magnitude of the ion current).

    References
    ----------
    Chen, Introduction to Plasma Physics, section 8.2.5 (electrostatic probes):
    I_is = 0.61 e n A √(T_e/M).

    Examples
    --------
    >>> # 1 mm² hydrogen probe
    >>> print(f"{ion_saturation_current(1e18, 5.0, 1e-6):.4g} A")
    0.002127 A
    """
    return _out(
        bohm_current_density(
            density, electron_temperature, mass_number, charge_number, ion_temperature
        )
        * area
    )


def floating_potential(
    electron_temperature,
    mass_number=1,
    charge_number=1,
    secondary_emission=0.0,
    ion_temperature=0.0,
    electron_mass=electron_mass,
):
    """Compute the floating potential V_f of a wall relative to the plasma.

    The wall charges until the ion current Z Γ_i (at the Bohm flux) equals the net electron
    current (1 − δ) Γ_e of a Maxwellian, Γ_e = n_s √(T_e/(2π m_e)) exp(e V_f / T_e), giving

    V_f = (T_e / 2) ln( Z² (Z + γ_i T_i/T_e) 2π m_e / (m_i (1 − δ)²) ).

    Parameters
    ----------
    electron_temperature : float or array_like
        Electron temperature T_e, in eV.
    mass_number : float or array_like, optional
        Ion mass in proton masses. Default: ``1``.
    charge_number : float or array_like, optional
        Ion charge number Z. Default: ``1``.
    secondary_emission : float or array_like, optional
        Secondary-electron emission coefficient δ, the electrons emitted per incident electron
        (``0 <= δ < 1``). Default: ``0``.
    ion_temperature : float or array_like, optional
        Ion temperature T_i, in eV, entering the Bohm speed (isothermal ions). Default: ``0``.
    electron_mass : float, optional
        Electron mass, in kg. Default: the electron mass.

    Returns
    -------
    float or numpy.ndarray
        V_f, in V, negative: the wall potential minus the plasma potential.

    Raises
    ------
    ValueError
        If ``secondary_emission`` is not below 1 (the wall then emits more than it collects and
        a space-charge-limited sheath forms instead).

    References
    ----------
    Lieberman and Lichtenberg, section 6.2: V_f = −(T_e/2) ln(M/(2π m)) for hydrogen-like
    ions; Hobbs and Wesson, Plasma Phys. Control. Fusion 9, 85 (1967), for the emission factor
    1/(1 − δ).

    Examples
    --------
    >>> print(f"{floating_potential(1.0):.4f} V")  # hydrogen: about −2.84 T_e
    -2.8388 V
    >>> print(f"{floating_potential(1.0, mass_number=40):.4f} V")  # argon
    -4.6832 V
    """
    delta = _array(secondary_emission)
    if np.any(delta >= 1) or np.any(delta < 0):
        raise ValueError("secondary_emission must be in [0, 1)")
    te = _array(electron_temperature)
    u_b = bohm_speed(te, ion_temperature, mass_number, charge_number)
    # ion flux Z u_B against the electron flux (1 − δ) √(e T_e / (2π m_e)) exp(V/T_e)
    electron_thermal_flux = np.sqrt(te * _e / (2 * np.pi * electron_mass))
    return _out(
        te * np.log(charge_number * u_b / ((1 - delta) * electron_thermal_flux))
    )


def sheath_width(density, electron_temperature, voltage, model="child-langmuir"):
    """Compute the width of a sheath with the potential drop ``voltage`` to a wall.

    Parameters
    ----------
    density : float or array_like
        Electron (= ion) density n at the sheath edge, in m⁻³.
    electron_temperature : float or array_like
        Electron temperature T_e, in eV, for the Debye length.
    voltage : float or array_like
        Potential drop V₀ across the sheath, in V (its sign doesn't matter).
    model : {"child-langmuir", "matrix"}, optional
        ``"child-langmuir"``: a collisionless, space-charge-limited ion sheath carrying the Bohm
        current, s = (√2/3) λ_D (2 V₀/T_e)^{3/4}; ``"matrix"``: the electrons are gone and the
        ions have the uniform density n, s = √(2 ε₀ V₀/(e n)) = λ_D √(2 V₀/T_e).
        Default: ``"child-langmuir"``.

    Returns
    -------
    float or numpy.ndarray
        The sheath width s, in m.

    Raises
    ------
    ValueError
        If ``model`` is unknown.

    References
    ----------
    Lieberman and Lichtenberg, section 6.3 (the matrix sheath and the Child–Langmuir
    sheath).

    Examples
    --------
    >>> print(f"{sheath_width(1e16, 3.0, 100.0):.4g} m")
    0.001416 m
    >>> print(f"{sheath_width(1e16, 3.0, 100.0, model='matrix'):.4g} m")
    0.001051 m
    """
    ratio = 2 * np.abs(_array(voltage)) / _array(electron_temperature)
    lam = debye_length(density, electron_temperature)
    if model == "child-langmuir":
        return _out(math.sqrt(2) / 3 * lam * ratio**0.75)
    if model == "matrix":
        return _out(lam * np.sqrt(ratio))
    raise ValueError(f"model must be 'child-langmuir' or 'matrix'; got {model!r}")


# ---------------------------------------------------------------------------------------------
# Kinetic source sheath
# ---------------------------------------------------------------------------------------------
def _erfcx(x):
    """exp(x²) erfc(x) for x >= 0, without overflow."""
    x = np.asarray(x, dtype=float)
    small = np.where(x < 25, x, 0.0)
    exact = np.exp(small**2) * np.vectorize(math.erfc, otypes=[float])(small)
    big = np.where(x < 25, 25.0, x)
    asymptotic = (1 - 1 / (2 * big**2) + 3 / (4 * big**4) - 15 / (8 * big**6)) / (
        big * math.sqrt(math.pi)
    )
    return np.where(x < 25, exact, asymptotic)


def _g1(y):
    """G₁(y) = e^y erfc(√y), for y >= 0."""
    return _erfcx(np.sqrt(np.maximum(y, 0.0)))


def _g2(y):
    """G₂(y) = e^y erfc(−√y) = e^y (1 + erf √y), for y >= 0."""
    y = np.maximum(y, 0.0)
    return np.exp(y) * (2.0 - _erfcx(np.sqrt(y)) * np.exp(-y))


def _g_primitive(kind, y):
    """A primitive of G₁ (``kind`` 1) or G₂ (``kind`` 2): G₁ + 2√(y/π) or G₂ − 2√(y/π)."""
    root = 2.0 * np.sqrt(np.maximum(y, 0.0) / np.pi)
    return _g1(y) + root if kind == 1 else _g2(y) - root


def _flux_speed(temperature, mass):
    """The one-way flux of a half-Maxwellian per unit density, √(T/(2π m)), in m/s."""
    return math.sqrt(temperature * _e / (2.0 * math.pi * mass))


def _bisect(function, low, high, iterations=60):
    """The root of ``function`` between ``low`` and ``high`` (arrays, elementwise)."""
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    f_low = function(low)
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        f_middle = function(middle)
        same = np.sign(f_middle) == np.sign(f_low)
        low = np.where(same, middle, low)
        f_low = np.where(same, f_middle, f_low)
        high = np.where(same, high, middle)
    root = 0.5 * (low + high)
    return root.item() if root.size == 1 else root


def _root(function, low, high, tolerance=1e-12, iterations=100):
    """The root of the scalar ``function`` bracketed by ``low`` and ``high``.

    The Illinois variant of regula falsi, with a bisection step wherever ``function`` is
    not finite.
    """
    f_low, f_high = function(low), function(high)
    side = 0
    for _ in range(iterations):
        if np.isfinite(f_low) and np.isfinite(f_high) and f_high != f_low:
            middle = (low * f_high - high * f_low) / (f_high - f_low)
        else:
            middle = 0.5 * (low + high)
        f_middle = function(middle)
        if not np.isfinite(f_middle) or np.sign(f_middle) == np.sign(f_low):
            low, f_low = middle, f_middle
            if side == -1 and np.isfinite(f_high):
                f_high *= 0.5
            side = -1
        else:
            high, f_high = middle, f_middle
            if side == 1 and np.isfinite(f_low):
                f_low *= 0.5
            side = 1
        if abs(high - low) <= tolerance * max(1.0, abs(low)) or f_middle == 0:
            break
    return float(middle)


class KineticSheath:
    """The collisionless kinetic source sheath and sheath of Schiesko et al. (2020).

    The result of :func:`kinetic_sheath`: the potentials, the fluxes and the source
    densities, and the densities and the potential profile they give. Potentials are in V
    relative to the point x₀ where the source sheath meets the sheath.

    Attributes
    ----------
    regime : str
        ``"sub-critical"`` (the potential falls monotonically to the wall) or ``"critical"``
        (the wall emission is space-charge limited: a virtual cathode, a potential minimum
        φ_m below the wall potential φ_s, reflects part of it back to the wall).
    source_potential, minimum_potential, wall_potential : float
        φ_p, φ_m and φ_s, in V; φ_m = φ_s in the sub-critical regime.
    ion_fluxes : numpy.ndarray
        The flux of each ion species to the wall, in m⁻² s⁻¹.
    electron_flux : float
        The flux of plasma electrons that reaches the wall, in m⁻² s⁻¹.
    secondary_flux, emitted_flux : float
        The fluxes of secondary electrons and of the other emitted species that cross the
        potential minimum into the plasma, in m⁻² s⁻¹.
    electron_density : float
        The source density n_pe of the plasma electrons (the density of the full Maxwellian
        whose half the source injects), in m⁻³.
    secondary_density, emitted_density : float
        The same for the wall-emitted species at the wall, in m⁻³.
    """

    def __init__(self, species, regime, potentials, fluxes, densities):
        """Store the solution; built by :func:`kinetic_sheath`."""
        self._species = species
        self.regime = regime
        self.source_potential, self.minimum_potential, self.wall_potential = potentials
        self.ion_fluxes, self.electron_flux, self.secondary_flux, self.emitted_flux = (
            fluxes
        )
        self.electron_density, self.secondary_density, self.emitted_density = densities

    def _terms(self, beyond_minimum):
        """The densities as terms (name, charge, coefficient, scale, reference, sign, kind).

        A term's density is ``coefficient × G_kind(sign (φ − reference) / scale)``.
        """
        s = self._species
        phi_p, phi_m = self.source_potential, self.minimum_potential
        delta = self.wall_potential - phi_m
        terms = [
            (f"ion {k}", z, 0.5 * n, t / z, phi_p, -1.0, 1)
            for k, (n, t, z) in enumerate(
                zip(s["ion_densities"], s["ion_temperatures"], s["ion_charges"])
            )
        ]
        te = s["electron_temperature"]
        barrier = self.electron_density * math.exp(-(phi_p - phi_m) / te)
        # beyond the minimum (towards the wall) the plasma electrons only go to the wall and
        # the emitted particles are both emitted and reflected: G₁ and G₂ swap
        terms.append(
            ("electrons", -1.0, 0.5 * barrier, te, phi_m, 1.0, 2 - beyond_minimum)
        )
        for name, density, temperature in (
            ("secondary", self.secondary_density, s["secondary_temperature"]),
            ("emitted", self.emitted_density, s["emitted_temperature"]),
        ):
            if density > 0.0:
                coefficient = 0.5 * density * math.exp(-delta / temperature)
                terms.append(
                    (
                        name,
                        -1.0,
                        coefficient,
                        temperature,
                        phi_m,
                        1.0,
                        1 + beyond_minimum,
                    )
                )
        return terms

    def densities(self, potential, beyond_minimum=False):
        """Compute the density of each species at the potential φ.

        Parameters
        ----------
        potential : float or array_like
            φ, in V, between φ_m and φ_p.
        beyond_minimum : bool, optional
            In the critical regime, the densities between the potential minimum and the
            wall instead of between the source and the minimum. Default: ``False``.

        Returns
        -------
        dict
            ``"ions"`` (one row per ion species), ``"electrons"``, ``"secondary"`` and
            ``"emitted"``, in m⁻³.
        """
        phi = _array(potential)
        zero = np.zeros_like(phi)
        out = {"ions": [], "electrons": zero, "secondary": zero, "emitted": zero}
        for name, _, coefficient, scale, reference, sign, kind in self._terms(
            beyond_minimum
        ):
            y = sign * (phi - reference) / scale
            value = coefficient * (_g1(y) if kind == 1 else _g2(y))
            if name.startswith("ion"):
                out["ions"].append(value)
            else:
                out[name] = value
        out["ions"] = np.array(out["ions"])
        return {
            key: value if key == "ions" else _out(value) for key, value in out.items()
        }

    def _charge_primitive(self, potential, beyond_minimum=False):
        """A primitive of the charge density ρ/e over φ, in V m⁻³."""
        phi = _array(potential)
        total = np.zeros_like(phi)
        for _, charge, coefficient, scale, reference, sign, kind in self._terms(
            beyond_minimum
        ):
            y = sign * (phi - reference) / scale
            total = total + charge * coefficient * scale * sign * _g_primitive(kind, y)
        return total

    def profile(self, points=200, cutoff=1e-3):
        """Integrate Poisson's equation for the potential profiles.

        The source sheath and the sheath approach the potential φ₀ = 0 of the point between
        them only logarithmically (the field and the charge vanish there), so they are given
        separately, each to the potential ``cutoff`` × T_e from φ₀; the neutral region in
        between has any length.

        Parameters
        ----------
        points : int, optional
            Points per part of a profile. Default: ``200``.
        cutoff : float, optional
            Where the profiles stop, in units of T_e from φ₀. Default: ``1e-3``.

        Returns
        -------
        dict
            ``"sheath"``: ``"x"`` (m, the distance from the wall), ``"potential"`` (V) and
            the :meth:`densities` along it; ``"source_sheath"``: the same with ``"x"`` the
            distance from the source plane.
        """
        phi_p, phi_m = self.source_potential, self.minimum_potential
        end = cutoff * self._species["electron_temperature"]
        scale = 2.0 * _e / vacuum_permittivity

        def leg(start, stop, kinetic, beyond):
            """φ from ``start`` (where E = 0 when ``kinetic``) to ``stop``, and x along it."""
            parts = []
            middle = 0.5 * (start + stop) if kinetic else start
            if kinetic:
                u = np.linspace(0.0, math.sqrt(abs(middle - start)), points)
                parts.append(start + np.sign(stop - start) * u**2)
            ratio = np.geomspace(abs(middle), abs(stop), points)
            parts.append(np.sign(middle) * (ratio[1:] if kinetic else ratio))
            phi = np.concatenate(parts)
            field2 = np.abs(
                scale
                * (
                    self._charge_primitive(phi, beyond)
                    - self._charge_primitive(start, beyond)
                )
            )
            if kinetic:
                field2[0] = 0.0
            # x(φ) = ∫ dφ / |φ'|: the trapezoid rule in u near a start where E = 0
            slope = np.zeros_like(phi)
            slope[1:] = 1.0 / np.sqrt(field2[1:])
            if kinetic:
                slope[0] = 2.0 * slope[1]
            steps = np.abs(np.diff(phi)) * 0.5 * (slope[1:] + slope[:-1])
            if kinetic:
                # the first interval: ∫ dφ/√(c φ) = 2 Δφ / |φ'| at its end
                steps[0] = 2.0 * abs(phi[1] - phi[0]) * slope[1]
            return phi, np.concatenate(([0.0], np.cumsum(steps)))

        def with_densities(x, phi, beyond):
            data = {"x": x, "potential": phi}
            data.update(self.densities(phi, beyond))
            return data

        if self.regime == "critical":
            # wall → minimum: E = 0 at the minimum, so integrate from it and flip
            phi_a, x_a = leg(phi_m, self.wall_potential, True, True)
            phi_a, x_a = phi_a[::-1], x_a[-1] - x_a[::-1]
            phi_b, x_b = leg(phi_m, -end, True, False)
            a = with_densities(x_a, phi_a, True)
            b = with_densities(x_b[1:] + x_a[-1], phi_b[1:], False)
            sheath = {key: np.concatenate([a[key], b[key]], axis=-1) for key in a}
        else:
            # from the wall, where E ≠ 0: φ' from the energy integral relative to φ₀
            phi, _ = leg(self.wall_potential, -end, False, False)
            field2 = scale * np.abs(
                self._charge_primitive(0.0) - self._charge_primitive(phi)
            )
            slope = 1.0 / np.sqrt(field2)
            x = np.concatenate(
                (
                    [0.0],
                    np.cumsum(np.abs(np.diff(phi)) * 0.5 * (slope[1:] + slope[:-1])),
                )
            )
            sheath = with_densities(x, phi, False)
        phi, x = leg(phi_p, end, True, False)
        return {"sheath": sheath, "source_sheath": with_densities(x, phi, False)}

    def __repr__(self):
        """Show the regime and the potentials."""
        return (
            f"KineticSheath({self.regime}, phi_p={self.source_potential:.4g} V, "
            f"phi_m={self.minimum_potential:.4g} V, phi_s={self.wall_potential:.4g} V)"
        )


def kinetic_sheath(
    electron_temperature,
    ion_densities,
    ion_temperatures,
    ion_mass_numbers=1.0,
    ion_charge_numbers=1,
    secondary_yield=0.0,
    secondary_temperature=None,
    emitted_density=0.0,
    emitted_temperature=None,
    emitted_mass=proton_mass + 2 * electron_mass,
    wall_current=0.0,
    electron_mass=electron_mass,
):
    """Solve the collisionless kinetic source-sheath model of Schiesko et al. (2020).

    A planar source injects half-Maxwellian positive ions of any charge and electrons
    towards a wall; the wall may emit secondary electrons and another negative species
    (H⁻), also as half-Maxwellians. Without collisions every density is an erfc-type
    function of the potential, and the potentials follow from three conditions: zero charge
    at the point x₀ (φ₀ = 0) where the source sheath meets the sheath, a globally neutral
    source sheath (zero field at the source and at x₀), and, once the emission is
    space-charge limited, zero field at the potential minimum φ_m of the virtual cathode.
    The current to the wall (zero for a floating wall) fixes the electron density.

    In the critical regime the region between the source and the minimum only sees the
    emission through the part that crosses the minimum, so φ_p, φ_m and that flux stay at
    their values at the onset and the wall rises as φ_s − φ_m = T_w ln(δ/δ_c) (Eq. 47). The
    model holds while φ_s < φ_p, and only for comparable temperatures of the species (for
    T_i ≪ T_e its Bohm criterion is over-satisfied).

    Parameters
    ----------
    electron_temperature : float
        T_e of the injected electrons, in eV.
    ion_densities : float or array_like
        The source density n_pk of each ion species (the full Maxwellian whose half the
        source injects), in m⁻³.
    ion_temperatures : float or array_like
        T_k of each ion species, in eV.
    ion_mass_numbers : float or array_like, optional
        Ion masses in proton masses. Default: ``1``.
    ion_charge_numbers : int or array_like, optional
        Ion charge numbers Z_k. Default: ``1``.
    secondary_yield : float, optional
        δ_e: secondary electrons emitted per plasma electron that reaches the wall.
        Default: ``0``.
    secondary_temperature : float, optional
        T of the secondary electrons, in eV. Default: T_e.
    emitted_density : float, optional
        The wall density n_s of an emitted negative species (the full Maxwellian whose
        half the wall emits), in m⁻³; the paper's δ_i is n_s over the first ion density.
        Default: ``0``.
    emitted_temperature : float, optional
        T of the emitted species, in eV. Default: T_e.
    emitted_mass : float, optional
        Mass of the emitted species, in kg. Default: an H⁻ ion; ``electron_mass`` for
        electrons emitted at a given density.
    wall_current : float, optional
        γ_i: the net current density to the wall over the current density of the first ion
        species (Eq. 33). Default: ``0``, a floating wall.
    electron_mass : float, optional
        Electron mass, in kg.

    Returns
    -------
    KineticSheath
        The regime, the potentials φ_p, φ_m, φ_s, the fluxes and the source densities, with
        :meth:`KineticSheath.densities` and :meth:`KineticSheath.profile`.

    Raises
    ------
    ValueError
        If the emission is too strong for the model (φ_s would exceed φ_p), or the inputs
        are not positive.

    References
    ----------
    L. Schiesko, D. Wünderlich and I. M. Montellano, J. Appl. Phys. 127, 033302 (2020),
    after E. Ordonez, Phys. Fluids B 4, 778 (1992), and L. A. Schwager and C. K. Birdsall,
    Phys. Fluids B 2, 1057 (1990), for the source. For T_e = 1 eV and 0.8 eV protons the
    floating wall is close to Stangeby's fluid result (:func:`floating_potential` with the
    ion temperature).

    Examples
    --------
    A floating wall in a hydrogen plasma, without and with H⁻ emission at 3 times the
    proton source density (a virtual cathode, Fig. 1 of the paper):

    >>> kinetic_sheath(1.0, 1e17, 0.8)
    KineticSheath(sub-critical, phi_p=0.3873 V, phi_m=-2.549 V, phi_s=-2.549 V)
    >>> kinetic_sheath(
    ...     1.0, 1e17, 0.8, emitted_density=3e17, emitted_temperature=0.5
    ... )
    KineticSheath(critical, phi_p=0.6868 V, phi_m=-1.663 V, phi_s=-0.7976 V)
    """
    te = float(electron_temperature)
    ions = np.broadcast_arrays(
        np.atleast_1d(_array(ion_densities)),
        np.atleast_1d(_array(ion_temperatures)),
        np.atleast_1d(_array(ion_mass_numbers)) * proton_mass,
        np.atleast_1d(_array(ion_charge_numbers)),
    )
    densities, temperatures, masses, charges = (np.array(a) for a in ions)
    t_secondary = te if secondary_temperature is None else float(secondary_temperature)
    t_emitted = te if emitted_temperature is None else float(emitted_temperature)
    if (
        te <= 0
        or np.any(densities <= 0)
        or np.any(temperatures <= 0)
        or np.any(charges <= 0)
        or min(t_secondary, t_emitted) <= 0
        or secondary_yield < 0
        or emitted_density < 0
    ):
        raise ValueError("temperatures, densities and charges must be positive")
    ion_fluxes = densities * np.array(
        [_flux_speed(t, m) for t, m in zip(temperatures, masses)]
    )
    species = {
        "electron_temperature": te,
        "ion_densities": densities,
        "ion_temperatures": temperatures,
        "ion_charges": charges,
        "secondary_temperature": t_secondary,
        "emitted_temperature": t_emitted,
    }
    v_e = _flux_speed(te, electron_mass)
    v_secondary = _flux_speed(t_secondary, electron_mass)
    v_emitted = _flux_speed(t_emitted, emitted_mass)
    ion_charge = 0.5 * float(np.sum(charges * densities))

    def state(delta):
        """The sheath with φ_s − φ_m = ``delta``, or None when its currents cannot balance."""
        secondary_part = secondary_yield * math.exp(-delta / t_secondary)
        emitted_flux = emitted_density * v_emitted * math.exp(-delta / t_emitted)
        net = (
            float(np.sum(charges * ion_fluxes))
            - wall_current * charges[0] * ion_fluxes[0]
            + emitted_flux
        )
        if secondary_part >= 1.0 or net <= 0.0:
            return None
        electron_flux = net / (1.0 - secondary_part)
        return {
            "delta": delta,
            "electron_flux": electron_flux,
            "secondary_flux": secondary_part * electron_flux,
            "emitted_flux": emitted_flux,
            "barrier_density": electron_flux / v_e,
            "secondary_density": secondary_yield * electron_flux / v_secondary,
        }

    def sheath(st, phi_p, phi_m):
        """A KineticSheath of the state ``st`` at the potentials (scalars)."""
        regime = "critical" if st["delta"] > 0 else "sub-critical"
        return KineticSheath(
            species,
            regime,
            (float(phi_p), float(phi_m), float(phi_m + st["delta"])),
            (ion_fluxes, st["electron_flux"], st["secondary_flux"], st["emitted_flux"]),
            (
                st["barrier_density"] * math.exp((phi_p - phi_m) / te),
                st["secondary_density"],
                float(emitted_density),
            ),
        )

    def solve(st):
        """φ_p and φ_m of the state ``st``, and the field energy at the minimum (or None).

        For a given φ_m the negative densities at φ₀ do not depend on φ_p, so the zero
        charge at φ₀ gives φ_p; the neutral source sheath then gives φ_m. The physical root
        is the first sign change of that residual coming from the deepest φ_m.
        """
        probe = sheath(st, 0.0, 0.0)

        def negative_at_zero(phi_m):
            probe.source_potential, probe.minimum_potential = 0.0, phi_m
            probe.wall_potential = phi_m + st["delta"]
            probe.electron_density = st["barrier_density"] * math.exp(-phi_m / te)
            d = probe.densities(0.0)
            return d["electrons"] + d["secondary"] + d["emitted"]

        def ions_at_zero(phi_p):
            y = charges[:, None] * np.atleast_1d(phi_p)[None, :] / temperatures[:, None]
            return 0.5 * np.sum((charges * densities)[:, None] * _g1(y), axis=0)

        def source_potential(phi_m):
            target = np.array([negative_at_zero(p) for p in np.atleast_1d(phi_m)])
            high = 60.0 * float(np.max(temperatures / charges))
            phi_p = _bisect(
                lambda p: ions_at_zero(p) - target, 0.0 * target, high + 0 * target
            )
            return np.where(ions_at_zero(high) < target, phi_p, np.nan)

        def residual(phi_m):
            """∫_0^{φ_p} ρ dφ (the neutral source sheath), and φ_p."""
            values, sources = [], []
            for m, p in zip(np.atleast_1d(phi_m), source_potential(phi_m)):
                if not np.isfinite(p):
                    values.append(np.nan)
                    sources.append(np.nan)
                    continue
                probe.source_potential, probe.minimum_potential = float(p), float(m)
                probe.wall_potential = float(m) + st["delta"]
                probe.electron_density = st["barrier_density"] * math.exp((p - m) / te)
                values.append(
                    float(probe._charge_primitive(p) - probe._charge_primitive(0.0))
                )
                sources.append(float(p))
            return np.array(values), np.array(sources)

        # the deepest φ_m: the negative charge at φ₀ equals all the ion charge (φ_p = 0)
        deepest = -60.0 * te
        if negative_at_zero(deepest) < ion_charge:
            return None
        deepest = _root(lambda m: negative_at_zero(m) - ion_charge, deepest, -1e-9 * te)
        grid = deepest + (0.0 - deepest) * np.linspace(1e-6, 1.0 - 1e-6, 200)
        values, _ = residual(grid)
        changes = np.nonzero((values[:-1] > 0) & (values[1:] <= 0))[0]
        if changes.size == 0:
            return None
        i = changes[0]
        phi_m = _root(lambda m: float(residual(m)[0][0]), grid[i], grid[i + 1])
        phi_p = float(residual(phi_m)[1][0])
        result = sheath(st, phi_p, phi_m)
        energy = float(result._charge_primitive(0.0) - result._charge_primitive(phi_m))
        return result, energy

    first = state(0.0)
    found = None if first is None else solve(first)
    if found is not None and found[1] >= 0.0:
        return found[0]
    # space-charge limited: raise φ_s − φ_m until the field vanishes at the minimum

    def field_energy(delta):
        st = state(delta)
        out = None if st is None else solve(st)
        return -np.inf if out is None else out[1]

    high = min(t_secondary, t_emitted)
    while field_energy(high) < 0.0:
        high *= 2.0
        if high > 200.0 * te:
            raise ValueError("no solution of the kinetic sheath model")
    delta = _root(field_energy, 0.0, high)
    result, _ = solve(state(delta))
    if result.wall_potential > result.source_potential:
        raise ValueError(
            "the emission is too strong for the model: the wall would be above the source"
        )
    return result


# ---------------------------------------------------------------------------------------------
# Space-charge-limited flow
# ---------------------------------------------------------------------------------------------
def child_langmuir(
    voltage, gap, mass=electron_mass, charge=elementary_charge, initial_velocity=0.0
):
    """Compute the space-charge-limited current density J of a planar diode.

    For particles starting at rest, J = (4/9) ε₀ √(2|q|/m) V^{3/2} / d². Particles injected with
    the speed v₀ carry, when the field at the emitter is zero,

    J = (4/9) ε₀ √(2|q|/m) S (S + 3 w₀)² / d²,  w₀ = v₀ √(m/(2|q|)),  S = √(w₀² + V) − w₀,

    which is the Child–Langmuir law for v₀ = 0 and the space-charge-free 2 ε₀ v₀ V / d² for large
    v₀. For v₀ > 0 this is not the largest current the gap passes: a potential dip in front of
    the emitter lets more through, up to the limit of :func:`jaffe_limit` (1.0995 J_CL against
    1.0963 J_CL here at an injection energy of 10⁻³ eV, 31.1 against 6.6 at 2 eV).

    Parameters
    ----------
    voltage : float or array_like
        Accelerating voltage V across the gap, in V.
    gap : float or array_like
        Gap width d, in m.
    mass : float or array_like, optional
        Particle mass m, in kg. Default: the electron mass.
    charge : float or array_like, optional
        Particle charge q, in C (its sign doesn't matter). Default: e.
    initial_velocity : float or array_like, optional
        Injection speed v₀ along the gap, in m/s. Default: ``0``.

    Returns
    -------
    float or numpy.ndarray
        J, in A/m².

    References
    ----------
    C. D. Child, Phys. Rev. 32, 492 (1911); I. Langmuir, Phys. Rev. 21, 419 (1923).

    Lieberman and Lichtenberg, section 6.3. The injected case follows from integrating
    Poisson's equation once with v² = v₀² + 2|q|φ/m and j = ρ v.

    Examples
    --------
    >>> # 1 keV electrons across 1 cm
    >>> print(f"{child_langmuir(1e3, 1e-2):.4g} A/m²")
    738.1 A/m²
    >>> # H⁻ ions, 10 kV over 1 cm
    >>> print(f"{child_langmuir(1e4, 1e-2, mass=1.00794 * proton_mass):.4g} A/m²")
    542.5 A/m²
    """
    v = np.abs(_array(voltage))
    q = np.abs(_array(charge))
    m = _array(mass)
    speed_scale = np.sqrt(2 * q / m)
    w0 = _array(initial_velocity) / speed_scale
    s = np.sqrt(w0**2 + v) - w0
    return _out(
        4
        / 9
        * vacuum_permittivity
        * speed_scale
        * s
        * (s + 3 * w0) ** 2
        / np.square(gap)
    )


def _collisional_mixture(voltage, gap, f, m, z, lam):
    """The collisional branch of :func:`child_langmuir_mixture`.

    Units: length λ_r (the shortest λ), potential Φ = (J K λ_r² / ε₀)^{2/3} with
    K = Σ_j f_j √(m_j / (Z_j e)), and u_j = m_j v_j² / (Z_j e) in units of Φ. Then

    dφ/dξ = E,  dE/dξ = Σ_j g_j / √u_j,  du_j/dξ = 2 E − π u_j λ_r / λ_j,

    with g_j = f_j √(m_j / Z_j) / Σ_k f_k √(m_k / Z_k), and J = ε₀ (V / φ(d/λ_r))^{3/2} /
    (K λ_r²). Near ξ = 0 the ions are still collisionless: φ = a ξ^{4/3}, a^{3/2} = 9/(4√2).
    """
    weight = f * np.sqrt(m / z)
    g = weight / np.sum(weight)
    k = np.sum(f * np.sqrt(m / (z * _e)))
    ref = np.min(lam)
    rate = np.pi * ref / lam  # 0 for the collisionless species
    xi_end = float(np.max(gap / ref))
    a = (9 / (4 * np.sqrt(2))) ** (2 / 3)
    start = 1e-9 * min(1.0, xi_end)
    # geometric steps near the emitter, then at most 0.02 λ_r (the relaxation length is
    # λ_r / π)
    head = np.geomspace(start, max(min(1.0, xi_end), start * 1.01), 600)
    tail = np.arange(head[-1], xi_end + 0.02, 0.02)[1:] if xi_end > head[-1] else []
    grid = np.concatenate([head, tail])

    def rhs(state):
        e, u = state[1], state[2:]
        return np.concatenate([[e, np.sum(g / np.sqrt(u))], 2 * e - rate * u])

    state = np.concatenate(
        [
            [a * start ** (4 / 3), 4 / 3 * a * start ** (1 / 3)],
            np.full(len(g), 2 * a * start ** (4 / 3)),
        ]
    )
    phi = np.empty(len(grid))
    phi[0] = state[0]
    for i in range(1, len(grid)):  # classic Runge-Kutta
        h = grid[i] - grid[i - 1]
        k1 = rhs(state)
        k2 = rhs(state + 0.5 * h * k1)
        k3 = rhs(state + 0.5 * h * k2)
        k4 = rhs(state + h * k3)
        state = state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        phi[i] = state[0]
    xi = np.asarray(gap / ref, dtype=float)
    phi_d = np.exp(np.interp(np.log(xi), np.log(grid), np.log(phi)))
    return vacuum_permittivity * (voltage / phi_d) ** 1.5 / (k * ref**2)


def child_langmuir_mixture(
    voltage,
    gap,
    fractions,
    masses,
    charge_numbers=1,
    initial_velocities=0.0,
    mean_free_paths=np.inf,
):
    """Compute the space-charge-limited current density of several species together.

    Species j carries the share f_j of the current density J, with charge Z_j e and mass
    m_j. All start at the emitter with zero field there. For species starting at rest,
    Poisson's equation gives

    Σ_j J_j √(m_j / (2 Z_j e)) = (4/9) ε₀ V^{3/2} / d²,

    so each species weighs on the space charge as √(m_j / Z_j). For one species this is
    :func:`child_langmuir`. With injection speeds v_j the first integral is
    ½ (dφ/dx)² = (J/ε₀) Σ_j f_j (m_j / (Z_j e)) (v_j(φ) − v_j), with
    v_j(φ) = √(v_j² + 2 Z_j e φ / m_j), and d is integrated numerically.

    The thickness of a sheath that carries J over the drop V follows from J ∝ 1/d²:
    d = gap × √(J_mixture(V, gap) / J), for any ``gap`` (collisionless only).

    **Collisions.** With finite mean free paths λ_j (charge exchange on a background gas
    at rest: the ion is replaced by one at rest), each species loses momentum at the rate
    (π/2) m_j v_j² / λ_j per unit length:

    ½ m_j d(v_j²)/dx = Z_j e E − (π/2) m_j v_j² / λ_j,   ε₀ dE/dx = J Σ_j f_j / v_j,

    from rest with E = 0 at the emitter. The factor π/2 makes the strongly collisional
    drift √(2 Z_j e E λ_j / (π m_j)), that of ions with a constant mean free path, so
    for d ≫ λ the law becomes

    Σ_j J_j √(π m_j / (2 Z_j e λ_j)) = (2/3) (5/3)^{3/2} ε₀ V^{3/2} / d^{5/2},

    while for d ≪ λ it is the collisionless law above. In between the friction closure
    is a model. In units of the shortest λ the equations have no free parameter, so one
    integration gives φ(x) for every J, V and gap.

    Parameters
    ----------
    voltage : float or array_like
        Accelerating voltage V across the gap, in V.
    gap : float or array_like
        Gap width d, in m.
    fractions : array_like
        The share f_j of the current density each species carries (normalized here).
    masses : array_like
        Masses m_j, in kg.
    charge_numbers : int or array_like, optional
        Charge numbers Z_j. Default: ``1``.
    initial_velocities : float or array_like, optional
        Injection speeds v_j, in m/s. Default: ``0``.
    mean_free_paths : float or array_like, optional
        Charge-exchange mean free paths λ_j, in m; ``inf`` for a collisionless species.
        Default: ``inf``.

    Returns
    -------
    float or numpy.ndarray
        The total current density J, in A/m².

    Raises
    ------
    ValueError
        If the fractions are negative or all zero, a mass or charge number is not
        positive, a mean free path is not positive, or injection speeds are given with
        finite mean free paths.

    References
    ----------
    C. Costin and T. M. Minea, Sci. Rep. 13, 15883 (2023), use the one-species law for the
    cathode sheath of a magnetron and note that metal and multiply charged ions in HiPIMS
    call for revising it. The mixture law follows from Poisson's equation with
    ρ = Σ_j J_j / v_j(φ), as in :func:`child_langmuir`.

    Lieberman and Lichtenberg, section 6.3: the collisional sheath with a constant mean
    free path and the drift √(2 e E λ / (π m)).

    Examples
    --------
    A He⁺ sheath at 800 V over 1 mm, and the same with half of the current carried by Mo⁺
    (35 %) and Mo²⁺ (15 %):

    >>> u = 1.66053906660e-27
    >>> he = child_langmuir(800.0, 1e-3, mass=4.0026 * u)
    >>> mix = child_langmuir_mixture(
    ...     800.0,
    ...     1e-3,
    ...     [0.5, 0.35, 0.15],
    ...     np.array([4.0026, 95.95, 95.95]) * u,
    ...     [1, 1, 2],
    ... )
    >>> print(f"{mix / he:.4f}")
    0.3659

    The He⁺ sheath with a charge-exchange mean free path of a tenth of the gap:

    >>> collisional = child_langmuir_mixture(
    ...     800.0, 1e-3, [1.0], [4.0026 * u], mean_free_paths=1e-4
    ... )
    >>> print(f"{collisional / he:.4f}")
    0.4932
    """
    f, m, z, v0, lam = (
        np.atleast_1d(_array(a))
        for a in np.broadcast_arrays(
            fractions, masses, charge_numbers, initial_velocities, mean_free_paths
        )
    )
    if (
        np.any(f < 0)
        or not np.sum(f) > 0
        or np.any(m <= 0)
        or np.any(z <= 0)
        or np.any(~(lam > 0))
    ):
        raise ValueError(
            "fractions must be >= 0 and not all zero, masses, charges and mean free "
            "paths > 0"
        )
    f = f / np.sum(f)
    if np.any(np.isfinite(lam)):
        if np.any(v0 != 0):
            raise ValueError(
                "mean free paths: the collisional law starts the ions at rest"
            )
        return _out(
            _collisional_mixture(
                np.abs(_array(voltage)), _array(gap), f, m.astype(float), z, lam
            )
        )
    nodes, weights = np.polynomial.legendre.leggauss(64)
    t = 0.5 * (nodes + 1.0)

    def width_integral(v):
        # ∫_0^V dφ / √(2 G(φ)) with φ = V t⁴, which removes the end-point singularity
        phi = v * t**4
        speed = np.sqrt(
            v0[:, None] ** 2 + 2 * z[:, None] * _e * phi[None, :] / m[:, None]
        )
        g = (
            np.sum((f * m / (z * _e))[:, None] * (speed - v0[:, None]), axis=0)
            / vacuum_permittivity
        )
        integrand = 4 * v * t**3 / np.sqrt(2 * g)
        return 0.5 * np.sum(weights * integrand)

    volts = np.abs(_array(voltage))
    integral = np.vectorize(width_integral, otypes=[float])(volts)
    return _out(integral**2 / np.square(_array(gap)))


def jaffe_limit(
    voltage, gap, initial_velocity, mass=electron_mass, charge=elementary_charge
):
    """Compute the largest current density a planar diode passes for an injected beam.

    A mono-energetic beam injected with the speed v₀ (energy ε e V, ε = m v₀² / (2 |q| V)) carries
    at most

    J = J_CL (√(1 + ε) + √ε)³,

    with J_CL the Child–Langmuir law of :func:`child_langmuir` for particles at rest. At this
    current a potential dip of depth ε V forms in front of the emitter: the beam is just
    stopped there, and a larger current forms a virtual cathode that turns part of it back.

    Parameters
    ----------
    voltage : float or array_like
        Accelerating voltage V across the gap, in V.
    gap : float or array_like
        Gap width d, in m.
    initial_velocity : float or array_like
        Injection speed v₀ along the gap, in m/s.
    mass : float or array_like, optional
        Particle mass m, in kg. Default: the electron mass.
    charge : float or array_like, optional
        Particle charge q, in C (its sign doesn't matter). Default: e.

    Returns
    -------
    float or numpy.ndarray
        J, in A/m².

    References
    ----------
    G. Jaffé, Phys. Rev. 65, 91 (1944). The values 1.0995 J_CL at ε = 10⁻³ and 31.14 J_CL at
    ε = 2 are quoted by Y. Y. Lau, D. Li and D. P. Chernin, Phys. Plasmas 30, 093104 (2023).

    Examples
    --------
    >>> import numpy as np
    >>> from scipy import constants
    >>> v0 = np.sqrt(2 * constants.e * 0.1 / constants.m_e)  # 0.1 eV electrons
    >>> print(f"{jaffe_limit(100.0, 1e-3, v0) / child_langmuir(100.0, 1e-3):.4f}")
    1.0995
    """
    v = np.abs(_array(voltage))
    q = np.abs(_array(charge))
    eps = _array(mass) * np.square(_array(initial_velocity)) / (2 * q * v)
    factor = (np.sqrt(1 + eps) + np.sqrt(eps)) ** 3
    return _out(factor * _array(child_langmuir(voltage, gap, mass=mass, charge=charge)))


def child_langmuir_emitter(
    voltage,
    gap,
    width=None,
    radius=None,
    mass=electron_mass,
    charge=elementary_charge,
):
    """Compute the mean space-charge-limited current density of a finite planar emitter.

    Only a part of the cathode emits, particles start at rest, and the emission is uniform
    over it. The mean current density over the emitter exceeds the 1D law J_CL of
    :func:`child_langmuir`:

    - a strip of width W: J = J_CL (1 + d / (π W));
    - a disc of radius R: J = J_CL (1 + d / (4 R)).

    The law holds for W or R down to about d / 10 (Lau, Li and Chernin 2023). The current
    density peaks at the emitter's edges.

    Parameters
    ----------
    voltage : float or array_like
        Accelerating voltage V across the gap, in V.
    gap : float or array_like
        Gap width d, in m.
    width : float or array_like, optional
        Width W of an emitting strip, in m.
    radius : float or array_like, optional
        Radius R of an emitting disc, in m. Give exactly one of ``width`` and ``radius``.
    mass : float or array_like, optional
        Particle mass m, in kg. Default: the electron mass.
    charge : float or array_like, optional
        Particle charge q, in C (its sign doesn't matter). Default: e.

    Returns
    -------
    float or numpy.ndarray
        The mean J over the emitter, in A/m².

    References
    ----------
    Y. Y. Lau, Phys. Rev. Lett. 87, 278301 (2001); the strip law agrees with the PIC fit
    1 + 0.3145 d/W − 0.0004 (d/W)² of J. W. Luginsland, Y. Y. Lau and R. M. Gilgenbach,
    Phys. Rev. Lett. 77, 4668 (1996), and the disc law with W. S. Koh, L. K. Ang and
    T. J. T. Kwan, Phys. Plasmas 12, 053107 (2005).

    Examples
    --------
    >>> j1 = child_langmuir(100.0, 1e-3)
    >>> print(f"{child_langmuir_emitter(100.0, 1e-3, width=1e-3) / j1:.4f}")
    1.3183
    >>> print(f"{child_langmuir_emitter(100.0, 1e-3, radius=1e-3) / j1:.4f}")
    1.2500
    """
    if (width is None) == (radius is None):
        raise ValueError("give exactly one of width (a strip) and radius (a disc)")
    d = _array(gap)
    factor = (
        1 + d / (np.pi * _array(width))
        if radius is None
        else 1 + d / (4 * _array(radius))
    )
    return _out(factor * _array(child_langmuir(voltage, gap, mass=mass, charge=charge)))


def _lb_series(geometry, terms):
    """Coefficients a_0, a_1, ... of the Langmuir–Blodgett function f(γ) = Σ a_n γⁿ (β or α).

    Writing the potential as φ = e^{2γ/3} f^{4/3} (cylinders) or φ = f^{4/3} (spheres), Poisson's
    equation with the space-charge-limited current becomes the polynomial equation
    f² + 4 f f' + f'² + 3 f f'' = 1 (cylinders), f'² + 3 f f' + 3 f f'' = 1 (spheres), with
    f(0) = 0, f'(0) = 1. The coefficient of γ^m in it is linear in a_{m+1}, which is solved for
    order by order in exact rational arithmetic.
    """

    def product(p, q, m):
        return sum(p[i] * q[m - i] for i in range(len(p)) if 0 <= m - i < len(q))

    def residual(a, m):
        d = [k * a[k] for k in range(1, len(a))]
        dd = [k * (k - 1) * a[k] for k in range(2, len(a))]
        if geometry == "spherical":
            return product(d, d, m) + 3 * product(a, d, m) + 3 * product(a, dd, m)
        return (
            product(a, a, m)
            + 4 * product(a, d, m)
            + product(d, d, m)
            + 3 * product(a, dd, m)
        )

    a = [Fraction(0), Fraction(1)]
    for m in range(1, terms - 1):
        r0 = residual(a + [Fraction(0)], m)
        r1 = residual(a + [Fraction(1)], m)
        a.append(-r0 / (r1 - r0))
    return [float(c) for c in a[1:]]


# β = γ − 2/5 γ² + 11/120 γ³ − 47/3300 γ⁴ + ... (cylinders), α = γ − 3/10 γ² + 3/40 γ³ − ... (spheres)
_LB_TERMS = 40
_LB_CYLINDRICAL = _lb_series("cylindrical", _LB_TERMS)
_LB_SPHERICAL = _lb_series("spherical", _LB_TERMS)
_LB_MAX_GAMMA = 4.0


def _lb_function(gamma, coefficients):
    result = np.zeros_like(gamma)
    for c in reversed(coefficients):
        result = result * gamma + c
    return result * gamma


def langmuir_blodgett(
    voltage,
    anode_radius,
    cathode_radius,
    geometry="cylindrical",
    mass=electron_mass,
    charge=elementary_charge,
    total=False,
):
    """Compute the space-charge-limited current of coaxial cylinders or concentric spheres.

    With γ = ln(r_a/r_c) the current is, per unit length for cylinders and in total for spheres,

    I = (8π ε₀ / 9) √(2|q|/m) V^{3/2} / (r_a β²)  (cylinders),
    I = (16π ε₀ / 9) √(2|q|/m) V^{3/2} / α²  (spheres),

    with the Langmuir–Blodgett functions β(γ) = γ − 2/5 γ² + 11/120 γ³ − ... and
    α(γ) = γ − 3/10 γ² + 3/40 γ³ − ..., summed to γ¹⁰. For r_a/r_c → 1 both reduce to the planar
    :func:`child_langmuir` law with d = r_a − r_c. The emitter may be inside (r_a > r_c) or
    outside (r_a < r_c, γ < 0).

    Parameters
    ----------
    voltage : float or array_like
        Voltage V between emitter and collector, in V.
    anode_radius : float or array_like
        Collector radius r_a, in m.
    cathode_radius : float or array_like
        Emitter radius r_c, in m.
    geometry : {"cylindrical", "spherical"}, optional
        Default: ``"cylindrical"``.
    mass : float or array_like, optional
        Particle mass m, in kg. Default: the electron mass.
    charge : float or array_like, optional
        Particle charge q, in C (its sign doesn't matter). Default: e.
    total : bool, optional
        ``False``: the current density at the collector in A/m² (comparable to
        :func:`child_langmuir`); ``True``: the current per unit length in A/m (cylinders) or
        the total current in A (spheres). Default: ``False``.

    Returns
    -------
    float or numpy.ndarray
        The current density in A/m², or the current as selected by ``total``.

    Raises
    ------
    ValueError
        If ``geometry`` is unknown or |γ| exceeds 4 (r_a/r_c outside about 1/55 to 55), where
        the series isn't converged.

    References
    ----------
    I. Langmuir and K. B. Blodgett, Phys. Rev. 22, 347 (1923) (cylinders) and Phys. Rev. 24, 49
    (1924) (spheres). The series coefficients are re-derived from their equation
    φ'' = k r φ^{-1/2} (cylinders), φ'' + φ' = k φ^{-1/2} (spheres), in γ.

    Examples
    --------
    >>> # electrons, 1 kV, anode radius 5 mm, cathode radius 1 mm
    >>> print(f"{langmuir_blodgett(1e3, 5e-3, 1e-3, total=True):.4g} A/m")
    121 A/m
    >>> print(
    ...     f"{langmuir_blodgett(1e3, 5e-3, 1e-3, geometry='spherical', total=True):.4g} A"
    ... )
    0.8126 A
    """
    if geometry not in ("cylindrical", "spherical"):
        raise ValueError(
            f"geometry must be 'cylindrical' or 'spherical'; got {geometry!r}"
        )
    r_a = _array(anode_radius)
    gamma = np.log(r_a / _array(cathode_radius))
    if np.any(np.abs(gamma) > _LB_MAX_GAMMA):
        raise ValueError("the Langmuir–Blodgett series needs |ln(r_a / r_c)| <= 4")
    prefactor = (
        vacuum_permittivity
        * np.sqrt(2 * np.abs(_array(charge)) / _array(mass))
        * np.abs(_array(voltage)) ** 1.5
    )
    if geometry == "cylindrical":
        beta = _lb_function(gamma, _LB_CYLINDRICAL)
        current = 8 * np.pi / 9 * prefactor / (r_a * beta**2)
        return _out(current if total else current / (2 * np.pi * r_a))
    alpha = _lb_function(gamma, _LB_SPHERICAL)
    current = 16 * np.pi / 9 * prefactor / alpha**2
    return _out(current if total else current / (4 * np.pi * r_a**2))


# ---------------------------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------------------------
def oml_current(
    density,
    temperature,
    potential,
    radius,
    length=None,
    geometry="cylindrical",
    mass=electron_mass,
    charge=-elementary_charge,
):
    """Compute the orbital-motion-limited (OML) current collected by a probe.

    For a Maxwellian species with the random current I₀ = A n |q| √(T/(2π m)) and
    χ = −q V/T (positive when the probe attracts the species):

    * repelled (χ ≤ 0): I = I₀ exp(χ);
    * attracted sphere: I = I₀ (1 + χ);
    * attracted cylinder: I = I₀ [exp(χ) erfc(√χ) + (2/√π) √χ].

    The OML limit holds when the sheath is thick enough for no orbit to be blocked by the
    angular momentum barrier, for probe radii of a few Debye lengths at most.

    Parameters
    ----------
    density : float or array_like
        Density n of the collected species, in m⁻³.
    temperature : float or array_like
        Temperature T of the collected species, in eV.
    potential : float or array_like
        Probe potential V relative to the plasma, in V.
    radius : float or array_like
        Probe radius, in m.
    length : float or array_like, optional
        Probe length (cylinders only, end effects ignored), in m.
    geometry : {"cylindrical", "spherical"}, optional
        Default: ``"cylindrical"``.
    mass : float or array_like, optional
        Mass of the collected species, in kg. Default: the electron mass.
    charge : float or array_like, optional
        Charge q of the collected species, in C. Default: −e (electrons; for ions pass the ion
        mass and +e).

    Returns
    -------
    float or numpy.ndarray
        The magnitude of the collected current, in A.

    Raises
    ------
    ValueError
        If ``geometry`` is unknown, or a cylinder is given without ``length``.

    References
    ----------
    H. M. Mott-Smith and I. Langmuir, Phys. Rev. 28, 727 (1926); Chen, Introduction to Plasma
    Physics, section 8.2.5; the exact cylindrical Maxwellian result is in J. G. Laframboise,
    UTIAS Report 100 (1966).

    Examples
    --------
    >>> # a 1 mm thick, 1 cm long wire at +50 V in a 1e14 m⁻³, 2 eV plasma: electron current
    >>> print(f"{oml_current(1e14, 2.0, 50.0, 0.5e-3, length=1e-2):.4g} A")
    0.0006851 A
    >>> # the same wire at −10 V collects ions (hydrogen) in the OML limit
    >>> print(
    ...     f"{oml_current(1e14, 2.0, -10.0, 0.5e-3, 1e-2, mass=proton_mass, charge=elementary_charge):.4g} A"
    ... )
    7.658e-06 A
    """
    if geometry == "cylindrical":
        if length is None:
            raise ValueError("a cylindrical probe needs its length")
        area = 2 * np.pi * _array(radius) * _array(length)
    elif geometry == "spherical":
        area = 4 * np.pi * _array(radius) ** 2
    else:
        raise ValueError(
            f"geometry must be 'cylindrical' or 'spherical'; got {geometry!r}"
        )
    q = _array(charge)
    t = _array(temperature)
    random_current = (
        area
        * _array(density)
        * np.abs(q)
        * np.sqrt(t * ev_to_joule / (2 * np.pi * _array(mass)))
    )
    chi = -q * _array(potential) / (t * ev_to_joule)
    attracted = np.maximum(chi, 0.0)
    if geometry == "cylindrical":
        # exp(χ) erfc(√χ) = erfcx(√χ)
        gain = _erfcx(np.sqrt(attracted)) + 2 / math.sqrt(math.pi) * np.sqrt(attracted)
    else:
        gain = np.where(chi > 0, 1 + attracted, 1.0)
    return _out(random_current * np.where(chi > 0, gain, np.exp(np.minimum(chi, 0.0))))


# ---------------------------------------------------------------------------------------------
# Transport and breakdown
# ---------------------------------------------------------------------------------------------
def ambipolar_diffusion(
    ion_mobility, electron_temperature, ion_temperature=0.0, electron_mobility=None
):
    """Compute the ambipolar diffusion coefficient D_a = (μ_i D_e + μ_e D_i)/(μ_i + μ_e).

    With the Einstein relations D = μ T/e this is D_a = μ_i μ_e (T_e + T_i)/(μ_i + μ_e), which
    for μ_e ≫ μ_i is D_a = μ_i (T_e + T_i) = D_i (1 + T_e/T_i).

    Parameters
    ----------
    ion_mobility : float or array_like
        Ion mobility μ_i, in m²/(V s).
    electron_temperature : float or array_like
        Electron temperature T_e, in eV.
    ion_temperature : float or array_like, optional
        Ion temperature T_i, in eV. Default: ``0``.
    electron_mobility : float or array_like, optional
        Electron mobility μ_e, in m²/(V s). Default: ``None``, the limit μ_e ≫ μ_i.

    Returns
    -------
    float or numpy.ndarray
        D_a, in m²/s.

    References
    ----------
    Lieberman and Lichtenberg, section 5.1; Chen, chapter 5.

    Examples
    --------
    >>> # N₂⁺ ions in N₂ (μ_i ≈ 2e-4 m²/Vs at 1 Torr), T_e = 3 eV, T_i = 0.03 eV
    >>> print(f"{ambipolar_diffusion(2e-4, 3.0, 0.03):.4g} m²/s")
    0.000606 m²/s
    """
    mu_i = _array(ion_mobility)
    te = _array(electron_temperature)
    ti = _array(ion_temperature)
    if electron_mobility is None:
        return _out(mu_i * (te + ti))
    mu_e = _array(electron_mobility)
    return _out(mu_i * mu_e * (te + ti) / (mu_i + mu_e))


def bohm_diffusion(electron_temperature, field):
    """Compute the Bohm diffusion coefficient D_B = T_e / (16 e B).

    Parameters
    ----------
    electron_temperature : float or array_like
        Electron temperature T_e, in eV.
    field : float or array_like
        Magnetic field B, in T.

    Returns
    -------
    float or numpy.ndarray
        D_B, in m²/s.

    References
    ----------
    D. Bohm, in The Characteristics of Electrical Discharges in Magnetic Fields (McGraw-Hill,
    1949); Chen, Introduction to Plasma Physics, chapter 5 (Bohm diffusion): D_B = k T_e / (16 e B).

    Examples
    --------
    >>> print(f"{bohm_diffusion(10.0, 0.01):.4g} m²/s")
    62.5 m²/s
    """
    return _out(_array(electron_temperature) / (16 * np.abs(_array(field))))


def paschen_breakdown(
    pressure, gap, gas="air", secondary_emission=0.01, constants=None
):
    """Compute the breakdown voltage V_b = B p d / (ln(A p d) − ln ln(1 + 1/γ)).

    Parameters
    ----------
    pressure : float or array_like
        Gas pressure p, in Pa.
    gap : float or array_like
        Electrode gap d, in m.
    gas : str, optional
        A key of :data:`PASCHEN_GASES` (``"air"``, ``"N2"``, ``"H2"``, ``"He"``, ``"Ne"``,
        ``"Ar"``). Default: ``"air"``.
    secondary_emission : float or array_like, optional
        Secondary-emission coefficient γ of the cathode. Default: ``0.01``.
    constants : tuple of float, optional
        ``(A, B)`` in 1/(Pa m) and V/(Pa m), overriding ``gas``.

    Returns
    -------
    float or numpy.ndarray
        V_b, in V. ``nan`` where p d is too small for any voltage to break down (the
        denominator is not positive: left of the Paschen minimum's asymptote).

    Raises
    ------
    ValueError
        If ``gas`` is unknown.

    Notes
    -----
    A and B are fits of the Townsend coefficient, so the formula is only accurate when the
    breakdown field E/p = V_b/(p d) is inside the range of the gas. The minimum is
    V_min = e (B/A) ln(1 + 1/γ) at p d = e ln(1 + 1/γ)/A, which for γ = 0.01 is within about
    10 % of the measured minimum sparking potential for air and He but 20-40 % too high for
    H2, N2 and Ar, and its p d is off by 5-120 % (measured air: 327 V at 0.567 Torr cm; N2:
    251 V at 0.67; H2: 273 V at 1.15; He: 156 V at 4.0; Ar: 137 V at 0.9; Naidu, High Voltage
    Engineering, p. 27). Use ``secondary_emission`` to fit a measured minimum.

    References
    ----------
    F. Paschen, Ann. Phys. 273, 69 (1889); Raizer, Gas Discharge Physics (Springer, 1991). The constants and their
    E/p validity ranges are documented at :data:`PASCHEN_GASES`.

    Examples
    --------
    >>> # air, 1 atm, 1 mm gap
    >>> print(f"{paschen_breakdown(101325.0, 1e-3):.4g} V")
    5035 V
    >>> # too small a p d: no breakdown
    >>> print(paschen_breakdown(1.0, 1e-3))
    nan
    """
    if constants is None:
        if gas not in PASCHEN_GASES:
            raise ValueError(f"gas must be one of {list(PASCHEN_GASES)}; got {gas!r}")
        constants = PASCHEN_GASES[gas]
    a, b = constants
    pd = _array(pressure) * _array(gap)
    with np.errstate(divide="ignore", invalid="ignore"):
        denominator = np.log(a * pd) - np.log(np.log1p(1 / _array(secondary_emission)))
        return _out(np.where(denominator > 0, b * pd / denominator, np.nan))


def mean_free_path(cross_section, density=None, pressure=None, temperature=300.0):
    """Compute the mean free path λ = 1/(n σ) of a particle in a gas.

    Give either the gas density or its pressure.

    Parameters
    ----------
    cross_section : float or array_like
        Collision cross section σ, in m².
    density : float or array_like, optional
        Gas number density n, in m⁻³.
    pressure : float or array_like, optional
        Gas pressure p, in Pa; then n = p/(k_B T).
    temperature : float or array_like, optional
        Gas temperature T, in **K** (not eV; the gas is cold), used with ``pressure``.
        Default: ``300``.

    Returns
    -------
    float or numpy.ndarray
        λ, in m.

    Raises
    ------
    ValueError
        If not exactly one of ``density`` and ``pressure`` is given.

    References
    ----------
    Lieberman and Lichtenberg, section 3.1: λ = 1/(n σ).

    Examples
    --------
    >>> # an electron in argon at 1 Pa, 300 K, with σ = 1e-19 m² (about 1 eV)
    >>> print(f"{mean_free_path(1e-19, pressure=1.0):.4g} m")
    0.04142 m
    """
    if (density is None) == (pressure is None):
        raise ValueError("give exactly one of density and pressure")
    if density is None:
        density = _array(pressure) / (boltzmann_constant * _array(temperature))
    return _out(1 / (_array(density) * _array(cross_section)))
