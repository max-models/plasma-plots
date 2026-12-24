"""The slab ITG and drift-wave theory of plasma_plots.theory.slab: published roots, limits, and
independent checks (a velocity integral, scipy's Faddeeva function, the argument principle)."""

import numpy as np
import pytest

from plasma_plots.theory import slab, waves
from plasma_plots.theory.slab import ion_response, slab_modes

LENGTH, KY, K_PARALLEL = 20.0, 0.5, 0.01


def cosine(amplitude, length=LENGTH):
    return lambda x: 1 + amplitude * np.cos(2 * np.pi * x / length)


def reference(points=128, **kwargs):
    """The periodic slab with a mode on the falling and one on the rising side."""
    arguments = {
        "density": cosine(0.1),
        "ion_temperature": cosine(0.7),
        "length": LENGTH,
        "points": points,
        **kwargs,
    }
    return slab_modes(KY, K_PARALLEL, **arguments)


def scipy_response(omega, ky, k_parallel, dn, dt, temperature):
    """The response from scipy's Faddeeva function."""
    special = pytest.importorskip("scipy.special")
    z = omega / (np.sqrt(2 * temperature) * abs(k_parallel))
    zz = z * 1j * np.sqrt(np.pi) * special.wofz(z)
    drive = zz * (dn - dt / 2) + dt * z**2 * (1 + zz)
    return -(1 + zz - ky * temperature / omega * drive) / temperature


# ---------------------------------------------------------------------------------------------
# The local response
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "omega", [0.01 + 0.004j, -0.02 + 0.01j, 0.05j, 0.1 + 0.005j, -0.004 + 0.003j]
)
def test_the_response_is_the_velocity_integral(omega):
    """f₁ = −φ (k_y ∂ₓf₀ + k∥ ∂f₀/∂v∥)/(ω − k∥v∥), integrated over v∥ and μ."""
    ky, k, dn, dt, temperature = 0.4, 0.012, -0.15, 0.3, 1.3
    speed = np.sqrt(temperature)
    v = np.linspace(-12, 12, 40001) * speed
    # Gauss–Laguerre in μB/T: exact for the linear dependence of ∂ₓf₀ on it
    mu, mu_weights = np.polynomial.laguerre.laggauss(8)
    maxwellian = np.exp(-(v**2) / (2 * temperature)) / np.sqrt(2 * np.pi * temperature)
    energy = v[:, None] ** 2 / (2 * temperature) + mu
    slope_x = maxwellian[:, None] * (dn + dt * (energy - 1.5))
    slope_v = -(v / temperature * maxwellian)[:, None]
    f1 = -(ky * slope_x + k * slope_v) / (omega - k * v)[:, None]
    integral = np.sum(f1 @ mu_weights) * (v[1] - v[0])
    assert ion_response(omega, ky, k, dn, dt, temperature) == pytest.approx(
        integral, rel=1e-8
    )


def test_the_response_agrees_with_scipy_on_both_sides_of_the_real_axis():
    rng = np.random.default_rng(3)
    omega = rng.uniform(-0.1, 0.1, 300) + 1j * rng.uniform(-0.02, 0.04, 300)
    arguments = (0.4, 0.012, rng.uniform(-1, 1, 300), rng.uniform(-1, 1, 300), 1.3)
    np.testing.assert_allclose(
        ion_response(omega, *arguments),
        scipy_response(omega, *arguments),
        rtol=1e-8,
    )
    # the sign of k∥ does not matter
    np.testing.assert_array_equal(
        ion_response(omega, 0.4, -0.012), ion_response(omega, 0.4, 0.012)
    )


def test_the_derivative_of_the_response():
    omega = np.array([0.01 + 0.004j, -0.02 - 0.002j, 0.3 + 0.01j, 1e-5j])
    arguments = (0.4, 0.012, -0.15, 0.3, 1.3)
    h = 1e-6
    expected = (
        ion_response(omega + h, *arguments) - ion_response(omega - h, *arguments)
    ) / (2 * h)
    np.testing.assert_allclose(
        ion_response(omega, *arguments, derivative=1), expected, rtol=1e-6
    )


def test_the_response_at_zero_and_large_frequency():
    # static: Boltzmann ions, where the gradients still give the resonant current
    assert ion_response(0.0, 0.0, 0.01, temperature=2.0) == pytest.approx(-0.5)
    assert np.isfinite(ion_response(0.0, 0.5, 0.01, 0.1, 0.3))
    # cold ions: the E×B drift down the density gradient, and the motion along B
    omega = 0.5 + 0.01j
    cold = -(0.5 * 0.2) / omega + 1e-4 / omega**2
    assert ion_response(omega, 0.5, 0.01, 0.2, 0.0, 1e-6) == pytest.approx(
        cold, rel=1e-6
    )


def test_bad_arguments_of_the_response():
    with pytest.raises(ValueError, match="no parallel motion"):
        ion_response(0.1, 0.5, 0.0)
    with pytest.raises(ValueError, match="temperature must be positive"):
        ion_response(0.1, 0.5, 0.01, temperature=0.0)
    with pytest.raises(ValueError, match="derivative"):
        ion_response(0.1, 0.5, 0.01, derivative=2)


# ---------------------------------------------------------------------------------------------
# The eigenvalue problem
# ---------------------------------------------------------------------------------------------
def test_the_reference_case_has_a_pair_of_equally_growing_modes():
    falling, rising, *others = reference()
    assert falling.omega == pytest.approx(-0.00915 + 0.00750j, rel=0.01)
    assert rising.omega == pytest.approx(-np.conj(falling.omega), rel=1e-9)
    # the temperature falls on 0 < x < L/2; the mode there moves in the ion direction (ω < 0)
    assert falling.x[np.argmax(np.abs(falling.potential))] < LENGTH / 2
    assert rising.x[np.argmax(np.abs(rising.potential))] > LENGTH / 2
    np.testing.assert_allclose(
        np.abs(rising.potential[1:]), np.abs(falling.potential[:0:-1]), atol=1e-8
    )
    # the next radial harmonic
    assert others[0].growth_rate == pytest.approx(0.0049, rel=0.02)
    growth = [mode.growth_rate for mode in (falling, rising, *others)]
    assert all(b <= a + 1e-9 for a, b in zip(growth, growth[1:], strict=False))


def test_the_root_converges_at_second_order():
    guess = -0.00915 + 0.0075j
    omega = np.array(
        [reference(n, guesses=guess)[0].omega for n in (32, 64, 128, 1024)]
    )
    error = np.abs(omega[:-1] - omega[-1])
    np.testing.assert_allclose(np.log2(error[:-1] / error[1:]), 2.0, atol=0.1)
    assert error[2] < 0.01 * abs(omega[-1])


@pytest.mark.parametrize("boundary", ["periodic", "zero"])
def test_the_modes_solve_an_independent_discretization(boundary):
    """A dense matrix with the exact gradients and scipy's Z function is singular at ω."""
    points = 400
    mode = reference(points, boundary=boundary, debye_length=0.3)[0]
    x, h, wave = mode.x, LENGTH / points, 2 * np.pi / LENGTH
    n, temperature = cosine(0.1)(x), cosine(0.7)(x)
    response = scipy_response(
        mode.omega,
        KY,
        K_PARALLEL,
        -0.1 * wave * np.sin(wave * x) / n,
        -0.7 * wave * np.sin(wave * x) / temperature,
        temperature,
    )
    phi = mode.potential
    # φ is smooth: spectral-like fourth-order differences of the flux form
    d1 = lambda f: (
        (8 * (np.roll(f, -1) - np.roll(f, 1)) - (np.roll(f, -2) - np.roll(f, 2)))
        / (12 * h)
    )
    residual = (
        -d1((n + 0.09) * d1(phi))
        + (n * KY**2 + 0.09 * (KY**2 + K_PARALLEL**2) + n - n * response) * phi
    )
    inner = slice(5, -5)
    assert np.abs(residual[inner]).max() < 2e-3
    if boundary == "zero":
        assert phi[0] == phi[-1] == 0


def test_no_faster_mode_is_missed():
    """The argument principle: det A(ω) has no zero above the first mode, and the two of the
    pair (no more) between it and the next harmonic."""
    problem = slab._Slab(
        KY, K_PARALLEL, cosine(0.1), cosine(0.7), 1.0, LENGTH, 64, True, 0.0
    )

    def zeros_above(growth, width=0.4, height=0.4, samples=1500):
        t = np.linspace(-1, 1, samples) ** 3  # dense near the imaginary axis
        side = np.linspace(growth, height, samples)
        path = np.concatenate(
            [width * t + 1j * growth, width + 1j * side]
            + [-width * t + 1j * height, -width + 1j * side[::-1]]
        )
        diagonal = problem.diagonal(path)
        i = np.arange(diagonal.shape[0])
        determinants = []
        for column in diagonal.T:
            matrix = np.diag(column)
            matrix[i, (i + 1) % i.size] -= problem.right
            matrix[i, (i - 1) % i.size] -= problem.left
            determinants.append(np.linalg.slogdet(matrix)[0])
        turns = np.angle(np.divide(determinants[1:], determinants[:-1]))
        assert np.abs(turns).max() < 2.0  # the path resolves the phase
        return round(turns.sum() / (2 * np.pi))

    first, _, third, *_ = reference(64)
    assert zeros_above(1.01 * first.growth_rate) == 0
    assert zeros_above(0.5 * (first.growth_rate + third.growth_rate)) == 2


def test_without_gradients_every_mode_is_damped():
    modes = slab_modes(1e-3, K_PARALLEL, 1.0, 1.0, LENGTH)
    assert modes and all(mode.growth_rate < 0 for mode in modes)
    # the ion-acoustic wave at T_e = T_i: ω = √2 k v_ti (1.4467 − 0.6020i), the least damped
    # zero of 1 + W(z) (Fried and Gould 1961)
    omega = modes[0].omega / (np.sqrt(2) * K_PARALLEL)
    assert abs(omega.real) == pytest.approx(1.4467, abs=2e-3)
    assert omega.imag == pytest.approx(-0.6020, abs=2e-3)


@pytest.mark.parametrize("electron_temperature", [1.0, 1.7])
def test_cold_ions_give_the_drift_wave(electron_temperature):
    scale, kx = 50.0, np.pi / 10.0
    modes = slab_modes(
        KY,
        1e-5,
        density=lambda x: np.exp(-x / scale),
        ion_temperature=1e-5,
        electron_temperature=electron_temperature,
        length=10.0,
        points=256,
        boundary="zero",
    )
    # φ = exp(x/2L_n) sin(k_x x), which adds 1/(2L_n)² to k⊥²
    expected = waves.drift_wave(
        KY,
        np.hypot(kx, 0.5 / scale),
        diamagnetic_speed=electron_temperature / scale,
        rho_s=np.sqrt(electron_temperature),
    )
    nearest = min(modes, key=lambda mode: abs(mode.omega - expected))
    assert nearest.omega == pytest.approx(expected, rel=1e-3)
    # further from the limit, further from the drift wave
    warm = slab_modes(
        KY,
        1e-5,
        density=lambda x: np.exp(-x / scale),
        ion_temperature=0.1,
        electron_temperature=electron_temperature,
        length=10.0,
        points=256,
        boundary="zero",
        guesses=expected,
    )
    distance = min(abs(mode.omega - expected) for mode in warm)
    assert distance > 0 and abs(nearest.omega - expected) < 0.1 * abs(expected)


def test_guesses_lead_to_the_mode_near_them():
    modes = slab_modes(
        KY, K_PARALLEL, cosine(0.3, 30.0), cosine(0.6, 30.0), 30.0, guesses=0.035
    )
    nearest = min(modes, key=lambda mode: abs(mode.omega - 0.035))
    assert nearest.omega == pytest.approx(0.0354 - 0.0013j, abs=1e-4)


def test_profiles_as_arrays_and_functions():
    for boundary, x in (
        ("periodic", np.arange(64) * LENGTH / 64),
        ("zero", np.arange(65) * LENGTH / 64),
    ):
        values = reference(
            64,
            boundary=boundary,
            density=cosine(0.1)(x),
            ion_temperature=cosine(0.7)(x),
            electron_temperature=np.ones(x.size),
        )
        assert values[0].omega == reference(64, boundary=boundary)[0].omega
        np.testing.assert_array_equal(values[0].x, x)


def test_the_electron_temperature_profile_enters():
    colder = reference(electron_temperature=0.5)[0]
    profile = reference(electron_temperature=lambda x: 1 - 0.5 * np.ones_like(x))[0]
    assert colder.omega == profile.omega
    assert colder.growth_rate < 0.95 * reference()[0].growth_rate


@pytest.mark.parametrize(
    "change, message",
    [
        ({"density": cosine(1.2)}, "density must be positive"),
        ({"ion_temperature": cosine(1.0)}, "ion_temperature must be positive"),
        ({"ion_temperature": np.nan}, "ion_temperature must be positive"),
        ({"electron_temperature": 0.0}, "electron_temperature must be positive"),
        ({"density": np.ones(5)}, "one value per grid point"),
        ({"boundary": "open"}, "boundary"),
        ({"points": 3}, "points"),
        ({"length": 0.0}, "length must be positive"),
        ({"debye_length": -1.0}, "debye_length must not be negative"),
    ],
)
def test_bad_arguments_are_refused(change, message):
    with pytest.raises(ValueError, match=message):
        reference(**change)


def test_no_parallel_motion_is_refused():
    with pytest.raises(ValueError, match="no parallel motion"):
        slab_modes(KY, 0.0, 1.0, 1.0, LENGTH)
    with pytest.raises(ValueError, match="ky must be finite"):
        slab_modes(np.nan, K_PARALLEL, 1.0, 1.0, LENGTH)
