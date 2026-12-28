"""The gyrokinetic modes of a slab against closed forms and the drift-kinetic limit."""

import numpy as np
import pytest
from scipy.optimize import root
from scipy.special import ive, wofz

from plasma_plots.theory import slab_gyrokinetic
from plasma_plots.theory.slab import slab_modes
from plasma_plots.theory.slab_gyrokinetic import gyrokinetic_slab_modes

KY, K_PARALLEL, LENGTH = 0.5, 0.01, 20.0


def cosine(amplitude, length=LENGTH):
    return lambda x: 1 + amplitude * np.cos(2 * np.pi * x / length)


def problem(ky=KY, points=16, density=1.0, temperature=1.0, velocities=None, debye=0.0):
    return slab_gyrokinetic._Gyrokinetic(
        ky, K_PARALLEL, density, temperature, 1.0, LENGTH, points, debye, velocities
    )


@pytest.mark.parametrize("ky", [0.0, 0.5, 1.5])
@pytest.mark.parametrize("temperature", [1.0, 1.6])
def test_the_polarization_of_a_uniform_plasma_is_that_of_gamma_0(ky, temperature):
    """n (1 − Γ0(b))/T with b = k⊥² T, for each Fourier mode along x."""
    static = problem(ky, density=0.7, temperature=temperature).static
    x = np.arange(16) / 16
    for m in range(5):
        wave = np.cos(2 * np.pi * m * x)
        b = ((2 * np.pi * m / LENGTH) ** 2 + ky**2) * temperature
        expected = 0.7 * (1 + (1 - ive(0, b)) / temperature)
        np.testing.assert_allclose(static @ wave, expected * wave, atol=1e-6)


def test_the_local_dispersion_relation_with_gradients():
    """The matrix at uniform gradients against the closed form in Γ0 and Γ1."""
    slab = problem(points=8)
    dn, dt, b = 0.05, 0.4, KY**2
    slab.density_gradient, slab.temperature_gradient = np.full(8, dn), np.full(8, dt)

    def closed(omega):
        z = omega / (np.sqrt(2) * K_PARALLEL)
        zz = 1j * np.sqrt(np.pi) * wofz(z) * z
        g0, g1 = ive(0, b), ive(1, b)
        drive = zz * (g0 * (dn - 1.5 * dt) + dt * (g0 - b * (g0 - g1)))
        drive += g0 * dt * z**2 * (1 + zz)
        return 1 + 1 + g0 * zz - KY / omega * drive

    for omega in (0.02 + 0.013j, -0.01 + 0.02j, 0.05 - 0.001j):
        rows = slab.matrix(omega) @ np.ones(8)
        np.testing.assert_allclose(rows, closed(omega), rtol=1e-6)
    solution = root(
        lambda v: [closed(complex(*v)).real, closed(complex(*v)).imag], [0.02, 0.013]
    )
    omega, phi = slab.polish(complex(0.022, 0.012))
    assert omega == pytest.approx(complex(*solution.x), rel=1e-6)
    assert np.ptp(np.abs(phi)) < 1e-6


def test_a_cold_region_is_resolved():
    """T_i from 0.05 to 1.95: twice the velocities do not move the matrix."""
    case = {"density": cosine(0.3), "temperature": cosine(0.95)}
    coarse, fine = problem(**case), problem(**case, velocities=400)
    assert coarse.energies.size < 200
    np.testing.assert_allclose(coarse.static, fine.static, atol=1e-6)
    omega = 0.02 + 0.01j
    np.testing.assert_allclose(coarse.matrix(omega), fine.matrix(omega), atol=1e-6)


def test_a_uniform_potential_polarizes_nothing():
    static = problem(0.0, density=cosine(0.3), temperature=cosine(0.6)).static
    x = np.arange(16) * LENGTH / 16
    np.testing.assert_allclose(static @ np.ones(16), cosine(0.3)(x), atol=1e-12)


def test_long_waves_are_drift_kinetic():
    """The difference falls as (k ρ)²: slabs twice and four times as large, ω∗/k∥ kept."""
    differences = []
    for q in (2, 4):
        case = (KY / q, K_PARALLEL / q)
        profiles = cosine(0.1, LENGTH * q), cosine(0.7, LENGTH * q)
        first = slab_modes(*case, *profiles, LENGTH * q, points=256)[0].omega
        mode = gyrokinetic_slab_modes(*case, *profiles, LENGTH * q, guesses=first)[0]
        differences.append(abs(mode.omega / first - 1))
    assert differences[1] < 0.05
    assert differences[0] / differences[1] == pytest.approx(4, rel=0.15)


@pytest.mark.slow
def test_the_modes_of_the_reference_slab():
    modes = gyrokinetic_slab_modes(KY, K_PARALLEL, cosine(0.1), cosine(0.7), LENGTH)
    first, second = modes[:2]
    assert first.omega == pytest.approx(-0.01752 + 0.00702j, rel=2e-3)
    assert second.omega == pytest.approx(-np.conj(first.omega), rel=1e-6)
    growth = [mode.growth_rate for mode in modes]
    np.testing.assert_allclose(growth, sorted(growth, reverse=True), atol=1e-8)
    # each is a mode, and more points and velocities do not move it
    fine = gyrokinetic_slab_modes(
        KY,
        K_PARALLEL,
        cosine(0.1),
        cosine(0.7),
        LENGTH,
        points=64,
        guesses=first.omega,
        velocities=120,
    )[0]
    assert fine.omega == pytest.approx(first.omega, rel=1e-6)
    slab = problem(points=48, density=cosine(0.1), temperature=cosine(0.7))
    rest = slab.matrix(first.omega) @ first.potential
    assert np.abs(rest).max() < 1e-7


def test_the_vacuum_and_arrays_as_profiles():
    x = np.arange(24) * LENGTH / 24
    given = [f(x) for f in (cosine(0.1), cosine(0.7))]
    case = {"guesses": -0.0175 + 0.007j, "points": 24}
    plain = gyrokinetic_slab_modes(KY, K_PARALLEL, *given, LENGTH, **case)[0]
    called = gyrokinetic_slab_modes(
        KY, K_PARALLEL, cosine(0.1), cosine(0.7), LENGTH, **case
    )[0]
    assert plain.omega == pytest.approx(called.omega, rel=1e-12)
    vacuum = gyrokinetic_slab_modes(
        KY, K_PARALLEL, *given, LENGTH, debye_length=1.0, **case
    )[0]
    assert abs(vacuum.omega / plain.omega - 1) > 0.05
    static = problem(debye=0.5).static - problem().static
    wave = np.cos(2 * np.pi * np.arange(16) / 16)
    k2 = (2 * np.pi / LENGTH) ** 2 + KY**2 + K_PARALLEL**2
    np.testing.assert_allclose(static @ wave, 0.25 * k2 * wave, atol=1e-12)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"k_parallel": 0.0}, "k_parallel"),
        ({"points": 3}, "points"),
        ({"guesses": []}, "guesses"),
        ({"guesses": np.nan}, "guesses"),
        ({"density": -1.0}, "density"),
        ({"ion_temperature": np.ones(5)}, "ion_temperature"),
    ],
)
def test_bad_arguments_are_refused(change, message):
    case = {
        "ky": KY,
        "k_parallel": K_PARALLEL,
        "density": 1.0,
        "ion_temperature": 1.0,
        "length": LENGTH,
        "guesses": 0.01 + 0.01j,
        **change,
    }
    with pytest.raises(ValueError, match=message):
        gyrokinetic_slab_modes(**case)
