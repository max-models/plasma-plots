"""Energy distributions, energy and load balances, and power spectra in Hz with reference bands."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import xarray as xr

import plasma_plots  # noqa: F401  (registers .plasma)
from plasma_plots.balance import (
    energy_balance,
    load_imbalance,
    plot_energy_balance,
    plot_load_balance,
)
from plasma_plots.distributions import (
    energy_moments,
    fit_energy_distribution,
    plot_energy_distribution,
)

ENERGY = np.linspace(0.05, 40.0, 300)


def eedf(scale=3.0, exponent=1.0):
    return xr.DataArray(
        np.sqrt(ENERGY) * np.exp(-((ENERGY / scale) ** exponent)),
        dims="energy",
        coords={"energy": ("energy", ENERGY, {"units": "eV"})},
        attrs={"label": "EEDF"},
    )


@pytest.mark.parametrize(
    "model, scale, exponent", [("maxwellian", 3.0, 1.0), ("druyvesteyn", 5.0, 2.0)]
)
def test_the_fits_recover_maxwellian_and_druyvesteyn_distributions(
    model, scale, exponent
):
    data = eedf(scale, exponent)
    fit = fit_energy_distribution(data, model=model)
    assert fit.energy_scale == pytest.approx(scale, rel=1e-6)
    assert fit.residual < 1e-8
    generalized = fit_energy_distribution(data, model="generalized")
    assert generalized.exponent == pytest.approx(exponent, abs=1e-4)
    assert generalized.temperature == pytest.approx(fit.temperature, rel=1e-3)
    # the model's temperature is that of the moments
    moments = energy_moments(data)
    assert float(moments.temperature) == pytest.approx(fit.temperature, rel=1e-2)
    assert np.allclose(fit.fitted.values, data.values, rtol=1e-6)


def test_a_maxwellian_has_the_temperature_of_its_scale():
    fit = fit_energy_distribution(eedf(3.0), window=(1.0, 20.0))
    assert fit.temperature == pytest.approx(3.0) and fit.mean_energy == pytest.approx(
        4.5
    )
    assert fit.window[0] >= 1.0 and fit.window[1] <= 20.0
    # an EEPF gives the same fit
    eepf = eedf(3.0) / np.sqrt(ENERGY)
    assert fit_energy_distribution(eepf, kind="eepf").temperature == pytest.approx(3.0)
    assert float(energy_moments(eepf, kind="eepf").mean_energy) == pytest.approx(
        4.5, rel=1e-2
    )


def test_fit_energy_distribution_rejects_bad_input():
    data = eedf()
    with pytest.raises(ValueError, match="model must be"):
        fit_energy_distribution(data, model="kappa")
    with pytest.raises(ValueError, match="positive samples"):
        fit_energy_distribution(data, window=(100.0, None))
    with pytest.raises(ValueError, match="does not fall off"):
        fit_energy_distribution(data.copy(data=np.sqrt(ENERGY) * np.exp(ENERGY / 9)))
    two = xr.concat([data, data], dim="leaf")
    with pytest.raises(ValueError, match="select every dimension"):
        fit_energy_distribution(two)
    with pytest.raises(ValueError, match="name the energy dimension"):
        energy_moments(two.rename(energy="w"))
    with pytest.raises(ValueError, match="no dimension"):
        energy_moments(data, dim="v")
    with pytest.raises(ValueError, match="kind must be"):
        energy_moments(data, kind="vdf")


def test_plot_energy_distribution_draws_lines_and_fits():
    result = plot_energy_distribution(
        eedf(), fit=("maxwellian", "generalized"), window=(0.5, 20.0)
    )
    assert len(result.fit_results) == 2
    labels = [a.get_label() for a in result.artists if hasattr(a, "get_label")]
    assert any(label.startswith("maxwellian: $T = 3") for label in labels)
    assert result.ax.get_yscale() == "log"
    assert "eV$^{-3/2}$" in result.ax.get_ylabel()
    regions = xr.concat([eedf(2.0), eedf(4.0)], dim="region")
    per_region = regions.plasma.plot.energy_distribution(show="eedf", fit="maxwellian")
    temperatures = [fit.temperature for fit in per_region.fit_results]
    assert temperatures == pytest.approx([2.0, 4.0])
    assert per_region.data["moments"].temperature.shape == (2,)
    plain = plot_energy_distribution(eedf(), fit=None, normalize=False, logy=False)
    assert plain.fit_results == []
    with pytest.raises(ValueError, match="show must be"):
        plot_energy_distribution(eedf(), show="vdf")
    with pytest.raises(ValueError, match="unknown models"):
        plot_energy_distribution(eedf(), fit="kappa")
    with pytest.raises(ValueError, match="select all but one"):
        plot_energy_distribution(
            xr.concat([regions, regions], dim="t").transpose("t", "region", "energy")
        )


def test_the_accessors_of_energy_distributions():
    data = eedf()
    fit = data.plasma.analysis.fit_energy_distribution(model="maxwellian")
    assert fit.temperature == pytest.approx(3.0)
    assert float(data.plasma.analysis.energy_moments().density) > 0
    pytest.importorskip("plotly")
    figure = data.plasma.plot.energy_distribution(backend="plotly")
    assert len(figure.fig.data) >= 2


def scalars(cumulative=False, error=0.0):
    t = np.linspace(0.0, 1.0, 11)
    source = np.full(t.size, 0.2)
    sink = np.full(t.size, 0.1)
    energy = 1.0 + 0.1 * np.arange(t.size)
    energy[5:] += error  # a jump at step 5
    if cumulative:
        source = np.concatenate([[0.0], np.cumsum(source[1:])]) + 7.0
        sink = np.concatenate([[0.0], np.cumsum(sink[1:])])
    return xr.Dataset(
        {
            "energy": ("t", energy, {"units": "J"}),
            "source": ("t", source),
            "wall": ("t", sink),
            "wall_heat": ("t", np.zeros(t.size)),
        },
        coords={"t": t},
    )


def test_energy_balance_finds_the_error_of_each_step():
    balance = energy_balance(
        scalars(error=1e-3),
        energy="energy",
        sources="source",
        sinks=["wall", "wall_heat"],
    )
    assert np.isnan(balance.step_error[0])
    errors = balance.step_error.values[1:]
    assert np.allclose(np.delete(errors, 4), 0.0) and errors[4] == pytest.approx(1e-3)
    assert float(balance.input[-1]) == pytest.approx(2.0)
    assert float(balance.drift[-1]) == pytest.approx(1e-3)
    assert balance.energy.attrs["units"] == "J"
    cumulative = energy_balance(
        scalars(cumulative=True),
        energy="energy",
        sources="source",
        sinks="wall",
        cumulative=True,
    )
    assert np.allclose(cumulative.step_error[1:], 0.0)
    closed = energy_balance(scalars(), energy=["energy"])
    assert float(closed.drift[-1]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="no source"):
        energy_balance(scalars(), energy="energy", sources="heater")
    with pytest.raises(ValueError, match="time series"):
        energy_balance({"energy": xr.DataArray([1.0], dims="x")}, energy="energy")


def test_plot_energy_balance_has_two_panels():
    result = plot_energy_balance(
        scalars(error=1e-6),
        energy="energy",
        sources="source",
        sinks="wall",
        tolerance=1e-8,
    )
    assert len(result.ax) == 2 and result.ax[1].get_yscale() == "log"
    assert "balance" in result.data
    via_accessor = scalars().plasma.plot.energy_balance(
        energy="energy", sources="source", show_terms=False, title="run"
    )
    assert via_accessor.ax[0].get_title() == "run"
    numbers = scalars().plasma.analysis.energy_balance(energy="energy", sinks="wall")
    assert float(numbers.output[-1]) == pytest.approx(1.0)
    pytest.importorskip("plotly")
    figure = scalars().plasma.plot.energy_balance(
        energy="energy", sources="source", sinks="wall", backend="plotly"
    )
    assert len(figure.fig.data) >= 4


def per_rank():
    values = np.ones((5, 4))
    values[:, 2] = np.linspace(1.0, 3.0, 5)
    return xr.DataArray(
        values,
        dims=("t", "rank"),
        coords={"t": np.arange(5.0)},
        attrs={"label": "particles"},
    )


def test_load_imbalance_and_its_plots():
    spread = load_imbalance(per_rank())
    assert float(spread.imbalance[0]) == pytest.approx(1.0)
    assert float(spread.imbalance[-1]) == pytest.approx(3.0 / 1.5)
    assert float(spread.efficiency[-1]) == pytest.approx(0.5)
    assert float(spread.total[-1]) == 6.0
    over_t = plot_load_balance(per_rank())
    assert len(over_t.ax) == 2 and "max / mean up to 2" in over_t.ax[0].get_title()
    plot_load_balance(per_rank(), show_ranks=False, title="load")
    bars = per_rank().plasma.plot.load_balance(t=-1)
    assert bars.ax.get_xlabel() == "rank"
    assert per_rank().plasma.analysis.load_imbalance().imbalance.size == 5
    with pytest.raises(ValueError, match="no dimension"):
        load_imbalance(per_rank(), rank="cpu")
    with pytest.raises(ValueError, match="no dimension"):
        plot_load_balance(per_rank(), rank="cpu")
    with pytest.raises(ValueError, match="select"):
        plot_load_balance(per_rank().expand_dims(leaf=2))
    pytest.importorskip("plotly")
    figure = per_rank().plasma.plot.load_balance(backend="plotly")
    assert any(trace.fill == "toself" for trace in figure.fig.data)


def test_power_spectrum_in_hz_with_a_reference_band():
    t = np.arange(0.0, 400e-6, 0.25e-6)
    probe = xr.DataArray(np.sin(2 * np.pi * 43.6e3 * t), dims="t", coords={"t": t})
    result = probe.plasma.plot.power_spectrum(
        peaks=1,
        window="hann",
        ordinary=True,
        omega_max=200e3,
        frequencies={"benchmark": (41.1e3, 46.1e3), "mean": 43.2e3},
    )
    assert float(result.data["peaks"].f[0]) == pytest.approx(43.6e3, rel=2e-3)
    assert result.ax.get_xlabel() == "$f$"
    assert result.ax.get_xlim()[1] < 250e3
    (label,) = result.ax.texts
    assert label.xy[0] == pytest.approx(43.6e3, rel=1e-2)
    labels = [a.get_label() for a in result.artists]
    assert "benchmark" in labels and "mean" in labels
    # a filter band is in omega and is shown in f
    band = probe.plasma.analysis.filter_time()
    banded = probe.plasma.plot.power_spectrum(band=band, ordinary=True)
    span = [a for a in banded.artists if a.get_label() == "filter band"][0]
    assert span.get_x() < 43.6e3 < span.get_x() + span.get_width()
