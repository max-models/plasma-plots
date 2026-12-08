"""Energy distributions of particles: moments, Maxwellian and Druyvesteyn fits, and their plot.

A PIC code with collisions bins the kinetic energies of its electrons (per leaf, region or
time) into an electron energy distribution function (EEDF) ``f(ε)``, the density per unit
energy. Divided by ``√ε`` it is the energy probability function (EEPF) ``g(ε) = f(ε) / √ε``,
whose logarithm is a straight line of slope ``-1 / T`` for a Maxwellian, so that a depleted
tail, a second temperature or a beam stand out on a log scale. The models here are the
generalized distribution ``g ∝ exp(-(ε / ε₀)^x)``: a Maxwellian for ``x = 1``, a Druyvesteyn
distribution (elastic collisions in a field) for ``x = 2``, and ``x`` fitted in between.

:func:`energy_moments` gives the density, the mean energy and the effective temperature
``T_eff = 2⟨ε⟩ / 3`` of a distribution; :func:`fit_energy_distribution` fits one model in an
energy window (the least squares of ``ln g``, with no SciPy); :func:`plot_energy_distribution`
draws the EEPF (or EEDF) with the fits over it.

Examples
--------
>>> fit = fit_energy_distribution(eedf, model="maxwellian", window=(0.5, 15.0))
>>> fit.temperature
>>> eedf.plasma.plot.energy_distribution(fit=("maxwellian", "druyvesteyn"))
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import xarray as xr

from .mpi import rank_zero

MODELS = {"maxwellian": 1.0, "druyvesteyn": 2.0, "generalized": None}
ENERGY_DIMS = ("energy", "E", "epsilon", "eps", "W")


@dataclass(frozen=True)
class EnergyDistributionFit:
    """A fit ``f(ε) = A √ε exp(-(ε / ε₀)^x)`` to an energy distribution.

    Attributes
    ----------
    model : str
        ``"maxwellian"`` (``x = 1``), ``"druyvesteyn"`` (``x = 2``) or ``"generalized"``
        (``x`` fitted).
    exponent : float
        The exponent ``x``.
    energy_scale : float
        ``ε₀``, in the units of the energy coordinate (the temperature of a Maxwellian).
    mean_energy : float
        The model's mean energy ``⟨ε⟩ = ε₀ Γ(5 / 2x) / Γ(3 / 2x)``.
    temperature : float
        The model's effective temperature ``2⟨ε⟩ / 3`` (``ε₀`` for a Maxwellian).
    window : tuple of float
        The energies ``(lo, hi)`` of the fitted samples.
    residual : float
        The root-mean-square deviation of ``ln g`` over the fitted samples.
    fitted : xarray.DataArray
        The fitted EEDF ``f(ε)`` on the energies of the data, in its units, ready to plot over
        it.
    """

    model: str
    exponent: float
    energy_scale: float
    mean_energy: float
    temperature: float
    window: tuple[float, float]
    residual: float
    fitted: xr.DataArray


def _energy_dim(data: xr.DataArray, dim: str | None) -> str:
    if dim is not None:
        if dim not in data.dims:
            raise ValueError(f"no dimension {dim!r} among {data.dims}")
        return dim
    if data.ndim == 1:
        return data.dims[0]
    for name in ENERGY_DIMS:
        if name in data.dims:
            return name
    raise ValueError(f"name the energy dimension among {data.dims} with dim=")


def _eedf(data: xr.DataArray, dim: str, kind: str) -> xr.DataArray:
    """The EEDF ``f(ε)`` of an EEDF or EEPF."""
    if kind not in ("eedf", "eepf"):
        raise ValueError(f"kind must be 'eedf' or 'eepf', not {kind!r}")
    if kind == "eedf":
        return data
    return data * np.sqrt(np.clip(data[dim], 0.0, None))


def _integral(data: xr.DataArray, dim: str) -> xr.DataArray:
    return data.integrate(dim) if data.sizes[dim] > 1 else data.sum(dim)


def energy_moments(
    data: xr.DataArray, *, dim: str | None = None, kind: str = "eedf"
) -> xr.Dataset:
    """Return the density, mean energy and effective temperature of an energy distribution.

    Parameters
    ----------
    data : xarray.DataArray
        The EEDF ``f(ε)`` over an energy dimension (or the EEPF, with ``kind="eepf"``); other
        dimensions (leaves, times) are kept.
    dim : str, optional
        The energy dimension. Default: the only dimension, else the first of ``energy``,
        ``E``, ``epsilon``, ``eps``, ``W``.
    kind : {"eedf", "eepf"}, optional
        Whether ``data`` is ``f(ε)`` or ``g(ε) = f(ε) / √ε``. Default: ``"eedf"``.

    Returns
    -------
    xarray.Dataset
        ``density`` (``∫ f dε``), ``mean_energy`` (``∫ ε f dε / ∫ f dε``) and ``temperature``
        (``2⟨ε⟩ / 3``), over the other dimensions of ``data``.

    Raises
    ------
    ValueError
        If the energy dimension is not found or ``kind`` is unknown.

    Examples
    --------
    >>> energy_moments(eedf).temperature
    """
    dim = _energy_dim(data, dim)
    f = _eedf(data, dim, kind)
    density = _integral(f, dim)
    mean = _integral(f * f[dim], dim) / density
    units = f[dim].attrs.get("units", "")
    return xr.Dataset(
        {
            "density": density.assign_attrs(label="density"),
            "mean_energy": mean.assign_attrs(
                label=r"$\langle\epsilon\rangle$", units=units
            ),
            "temperature": (2.0 / 3.0 * mean).assign_attrs(
                label=r"$T_\mathrm{eff}$", units=units
            ),
        }
    )


def _linear_fit(energy, log_g, exponent):
    """``ln A`` and ``1 / ε₀^x`` of ``ln g = ln A - ε^x / ε₀^x`` and the rms residual."""
    design = np.column_stack([np.ones_like(energy), -(energy**exponent)])
    (log_a, slope), *_ = np.linalg.lstsq(design, log_g, rcond=None)
    residual = float(np.sqrt(np.mean((design @ [log_a, slope] - log_g) ** 2)))
    return float(log_a), float(slope), residual


def _model_mean(scale: float, exponent: float) -> float:
    return scale * math.gamma(2.5 / exponent) / math.gamma(1.5 / exponent)


def fit_energy_distribution(
    data: xr.DataArray,
    *,
    model: str = "maxwellian",
    window: tuple[float | None, float | None] = (None, None),
    dim: str | None = None,
    kind: str = "eedf",
) -> EnergyDistributionFit:
    """Fit a Maxwellian, Druyvesteyn or generalized distribution to an energy distribution.

    The fit is the least squares of ``ln g = ln A - (ε / ε₀)^x`` over the samples in
    ``window`` with ``f > 0``: linear in ``ln A`` and ``ε₀^-x`` for a fixed ``x``, and for the
    generalized model ``x`` is searched in ``[0.5, 4]`` (golden section).

    Parameters
    ----------
    data : xarray.DataArray
        A one-dimensional EEDF ``f(ε)`` (or EEPF, with ``kind="eepf"``).
    model : {"maxwellian", "druyvesteyn", "generalized"}, optional
        The model: ``x = 1``, ``x = 2`` or ``x`` fitted. Default: ``"maxwellian"``.
    window : (float or None, float or None), optional
        The energies fitted, e.g. ``(1.0, 20.0)`` to leave out the noisy tail or a beam;
        ``None`` for an open end. Default: every sample.
    dim : str, optional
        The energy dimension. Default: the only dimension.
    kind : {"eedf", "eepf"}, optional
        Whether ``data`` is ``f(ε)`` or ``g(ε) = f(ε) / √ε``. Default: ``"eedf"``.

    Returns
    -------
    EnergyDistributionFit
        The exponent, ``ε₀``, the model's mean energy and temperature, the residual and the
        fitted curve.

    Raises
    ------
    ValueError
        If ``model`` is unknown, ``data`` has other dimensions, fewer than three positive
        samples lie in the window, or the fitted distribution does not fall off.

    Examples
    --------
    >>> fit_energy_distribution(eedf, window=(0.5, 15.0)).temperature
    >>> fit_energy_distribution(eedf, model="generalized").exponent
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {sorted(MODELS)}, not {model!r}")
    dim = _energy_dim(data, dim)
    if data.ndim != 1:
        raise ValueError(f"select every dimension but {dim!r} first: {data.dims}")
    f = _eedf(data, dim, kind)
    energy = np.asarray(f[dim].values, dtype=float)
    values = np.asarray(f.values, dtype=float)
    lo, hi = window
    keep = (energy > 0) & (values > 0) & np.isfinite(values)
    if lo is not None:
        keep &= energy >= lo
    if hi is not None:
        keep &= energy <= hi
    if keep.sum() < 3:
        raise ValueError(f"{int(keep.sum())} positive samples in the window; need 3")
    eps = energy[keep]
    log_g = np.log(values[keep] / np.sqrt(eps))
    if MODELS[model] is not None:
        exponent = MODELS[model]
        log_a, slope, residual = _linear_fit(eps, log_g, exponent)
    else:
        golden = (math.sqrt(5.0) - 1.0) / 2.0
        a, b = 0.5, 4.0
        cost = lambda x: _linear_fit(eps, log_g, x)[2]  # noqa: E731
        c, d = b - golden * (b - a), a + golden * (b - a)
        fc, fd = cost(c), cost(d)
        for _ in range(60):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - golden * (b - a)
                fc = cost(c)
            else:
                a, c, fc = c, d, fd
                d = a + golden * (b - a)
                fd = cost(d)
        exponent = 0.5 * (a + b)
        log_a, slope, residual = _linear_fit(eps, log_g, exponent)
    if slope <= 0:
        raise ValueError("the fitted distribution does not fall off with energy")
    scale = slope ** (-1.0 / exponent)
    mean = _model_mean(scale, exponent)
    curve = (
        np.exp(log_a)
        * np.sqrt(np.clip(energy, 0.0, None))
        * np.exp(-((np.clip(energy, 0.0, None) / scale) ** exponent))
    )
    fitted = xr.DataArray(
        curve,
        dims=dim,
        coords={dim: f[dim]},
        attrs={**data.attrs, "label": f"{model} fit"},
    )
    return EnergyDistributionFit(
        model=model,
        exponent=float(exponent),
        energy_scale=float(scale),
        mean_energy=float(mean),
        temperature=float(2.0 / 3.0 * mean),
        window=(float(eps.min()), float(eps.max())),
        residual=residual,
        fitted=fitted,
    )


@rank_zero
def plot_energy_distribution(
    data: xr.DataArray,
    *,
    dim: str | None = None,
    kind: str = "eedf",
    show: str = "eepf",
    fit=("maxwellian",),
    window: tuple[float | None, float | None] = (None, None),
    normalize: bool = True,
    logy: bool = True,
    xlabel: str | None = None,
    ax=None,
    title: str | None = None,
):
    """Plot an energy distribution as EEPF or EEDF, with Maxwellian or Druyvesteyn fits over it.

    Parameters
    ----------
    data : xarray.DataArray
        The EEDF ``f(ε)`` (or EEPF, with ``kind="eepf"``) over an energy dimension, and at most
        one other dimension, e.g. leaves, regions or times, drawn as one line each.
    dim : str, optional
        The energy dimension. Default: the only dimension, else the first of ``energy``,
        ``E``, ``epsilon``, ``eps``, ``W``.
    kind : {"eedf", "eepf"}, optional
        Whether ``data`` is ``f(ε)`` or ``g(ε) = f(ε) / √ε``. Default: ``"eedf"``.
    show : {"eepf", "eedf"}, optional
        Draw ``g(ε)``, a straight line on a log scale for a Maxwellian, or ``f(ε)``. Default:
        ``"eepf"``.
    fit : str or sequence of str or None, optional
        Models fitted to each line and drawn dashed (see :func:`fit_energy_distribution`),
        labeled with their temperature; ``None`` for none. Default: ``("maxwellian",)``.
    window : (float or None, float or None), optional
        The energies fitted, shaded when given. Default: every sample.
    normalize : bool, optional
        Divide every line by its density ``∫ f dε``, so that leaves or times of different
        density can be compared. Default: ``True``.
    logy : bool, optional
        A logarithmic value axis. Default: ``True``.
    xlabel : str, optional
        The energy axis label. Default: the coordinate's label and units.
    ax : matplotlib.axes.Axes, optional
        The axes to draw into. Default: a new figure.
    title : str, optional
        The title. Default: the data's label, or "Energy distribution".

    Returns
    -------
    PlotResult
        The figure, the axes, the drawn lines and the fits in ``fit_results`` (one
        :class:`EnergyDistributionFit` per line and model); ``data["moments"]`` holds
        :func:`energy_moments` of the data.

    Raises
    ------
    ValueError
        If ``show`` or a model is unknown, or more than one dimension besides the energy
        remains.

    See Also
    --------
    fit_energy_distribution : One fit, without plotting it.
    energy_moments : Density, mean energy and effective temperature.

    Examples
    --------
    >>> plot_energy_distribution(
    ...     eedf, fit=("maxwellian", "druyvesteyn"), window=(1, 20)
    ... )
    >>> plot_energy_distribution(eedf_per_region, fit=None)
    """
    import matplotlib.pyplot as plt

    from .arrays import axis_label
    from .plotting import PlotResult, _finish, _label, _plot_style

    if show not in ("eepf", "eedf"):
        raise ValueError(f"show must be 'eepf' or 'eedf', not {show!r}")
    models = [] if fit is None else [fit] if isinstance(fit, str) else list(fit)
    unknown = set(models) - set(MODELS)
    if unknown:
        raise ValueError(f"unknown models {sorted(unknown)}; expected {sorted(MODELS)}")
    dim = _energy_dim(data, dim)
    others = [d for d in data.dims if d != dim]
    if len(others) > 1:
        raise ValueError(f"select all but one of {others} first")
    f = _eedf(data, dim, kind)
    moments = energy_moments(f, dim=dim)
    if normalize:
        f = f / moments.density
    units = f[dim].attrs.get("units", "")
    lines = (
        [(None, f)]
        if not others
        else [
            (f"{others[0]} = {v}", f.isel({others[0]: i}))
            for i, v in enumerate(f[others[0]].values)
        ]
    )
    with _plot_style():
        own = ax is None
        if own:
            fig, ax = plt.subplots(figsize=(6.4, 4.6))
        else:
            fig = ax.figure
        artists, fits = [], []
        for i, (label, line) in enumerate(lines):
            energy = np.asarray(line[dim].values, dtype=float)
            values = np.asarray(line.values, dtype=float)
            if show == "eepf":
                with np.errstate(divide="ignore", invalid="ignore"):
                    values = np.where(energy > 0, values / np.sqrt(energy), np.nan)
            if logy:
                values = np.where(values > 0, values, np.nan)
            color = f"C{i % 10}"
            (drawn,) = ax.plot(energy, values, ".-", ms=3, color=color, label=label)
            artists.append(drawn)
            for k, model in enumerate(models):
                result = fit_energy_distribution(
                    line, model=model, window=window, dim=dim
                )
                fits.append(result)
                curve = np.asarray(result.fitted.values, dtype=float)
                if show == "eepf":
                    with np.errstate(divide="ignore", invalid="ignore"):
                        curve = np.where(energy > 0, curve / np.sqrt(energy), np.nan)
                shape = (
                    "" if model != "generalized" else rf", $x = {result.exponent:.2f}$"
                )
                (drawn,) = ax.plot(
                    energy,
                    curve,
                    ls=("--", ":", "-.")[k % 3],
                    color=color if label is not None else ("k", "C3", "C2")[k % 3],
                    lw=1.2,
                    label=f"{model}{shape}: $T = {result.temperature:.3g}$ {units}".strip(),
                )
                artists.append(drawn)
        if window != (None, None) and models:
            lo = window[0] if window[0] is not None else ax.get_xlim()[0]
            hi = window[1] if window[1] is not None else ax.get_xlim()[1]
            artists.append(ax.axvspan(lo, hi, color="0.5", alpha=0.12, lw=0))
        if logy:
            ax.set_yscale("log")
        quantity = r"$g(\epsilon)$" if show == "eepf" else r"$f(\epsilon)$"
        if normalize and units:
            power = "^{-3/2}" if show == "eepf" else "^{-1}"
            quantity += f" [{units}$" + power + "$]"
        heading = _label(data) or "Energy distribution"
        ax.set(
            xlabel=axis_label(f, dim) if xlabel is None else xlabel,
            ylabel=quantity,
            title=heading if title is None else title,
        )
        if any(a.get_label() and not a.get_label().startswith("_") for a in artists):
            ax.legend(fontsize="small")
        _finish(fig, tight=own)
    return PlotResult(fig, ax, artists, fit_results=fits, data={"moments": moments})
