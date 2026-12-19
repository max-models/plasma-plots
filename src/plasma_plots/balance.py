"""Balances: the energy of an open system against its sources and losses, and the load of MPI ranks.

An energy-conserving PIC scheme with particle sources and absorbing walls conserves energy only
up to what enters and leaves: between two diagnostic steps the energy changes by the source's
input minus what the lost particles took with them, to the tolerance of the nonlinear iteration.
:func:`energy_balance` checks that step by step and :func:`plot_energy_balance` draws it: the
energy against ``E(0) + input - output``, and the error of every step on a log scale.

A parallel code spreads particles, leaves and work over ranks. :func:`load_imbalance` gives the
spread over the ranks (``max / mean``, 1 for a perfect balance) and :func:`plot_load_balance`
draws it over time, or per rank for one snapshot.

Examples
--------
>>> balance = energy_balance(
...     log, energy="energy", sources="source", sinks="wall_loss"
... )
>>> plot_energy_balance(
...     log, energy="energy", sources="source", sinks="wall_loss"
... )
>>> plot_load_balance(particles_per_rank)  # an array over t and rank
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from .mpi import rank_zero


def _names(names) -> list[str]:
    if names is None:
        return []
    return [names] if isinstance(names, str) else list(names)


def _summed(scalars, names: list[str], what: str) -> xr.DataArray:
    parts = []
    for name in names:
        if name not in scalars:
            raise ValueError(f"no {what} {name!r} among the scalars")
        series = scalars[name]
        if not isinstance(series, xr.DataArray) or series.dims != ("t",):
            raise ValueError(f"{name!r} must be a time series with dims ('t',)")
        parts.append(series)
    return sum(parts[1:], parts[0])


def energy_balance(
    scalars,
    *,
    energy,
    sources=None,
    sinks=None,
    cumulative: bool = False,
) -> xr.Dataset:
    """Return the energy balance of an open system, step by step.

    With ``E`` the energy, ``S`` what the sources put in and ``L`` what left (through walls,
    absorbed particles, ...) between two samples, the error of the step to sample ``n`` is
    ``r_n = E_n - E_{n-1} - S_n + L_n``; it should stay at the tolerance of the scheme, and
    ``E - (E_0 + ΣS - ΣL)`` is its accumulated drift.

    Parameters
    ----------
    scalars : xarray.Dataset or mapping of str to xarray.DataArray
        The time series, each with the only dimension ``t``.
    energy : str or sequence of str
        The energy, or the names of its parts (summed).
    sources : str or sequence of str, optional
        What entered between two samples (summed), e.g. the energy a particle source added.
        Default: none.
    sinks : str or sequence of str, optional
        What left between two samples (summed), e.g. the kinetic energy of the particles that
        hit the walls and the energy they gave to the walls. Default: none.
    cumulative : bool, optional
        Whether ``sources`` and ``sinks`` are running totals since the start instead of the
        amounts of each step. Default: ``False``.

    Returns
    -------
    xarray.Dataset
        Over ``t``: ``energy``, ``input`` and ``output`` (the totals since the first sample),
        ``expected`` (``E_0 + input - output``), ``step_error`` (``r_n``, NaN at the first
        sample), ``relative_step_error`` (``r_n / |E_n|``) and ``drift``
        (``(E - expected) / |E_0|``).

    Raises
    ------
    ValueError
        If a name is missing or a series is not over ``t`` alone.

    Examples
    --------
    >>> b = energy_balance(
    ...     log, energy="energy", sources="source", sinks=["wall_kinetic"]
    ... )
    >>> float(abs(b.relative_step_error).max())
    """
    energy_series = _summed(scalars, _names(energy), "energy")
    t = energy_series.t
    zero = xr.zeros_like(energy_series)
    source = _summed(scalars, _names(sources), "source") if sources else zero
    sink = _summed(scalars, _names(sinks), "sink") if sinks else zero
    if cumulative:
        total_in = source - source.isel(t=0)
        total_out = sink - sink.isel(t=0)
    else:
        # the amount of a step belongs to the sample at its end: nothing before the first
        total_in = source.copy(
            data=np.concatenate([[0.0], np.cumsum(source.values[1:])])
        )
        total_out = sink.copy(data=np.concatenate([[0.0], np.cumsum(sink.values[1:])]))
    e0 = float(energy_series.isel(t=0))
    expected = e0 + total_in - total_out
    step = energy_series.diff("t") - total_in.diff("t") + total_out.diff("t")
    step = step.reindex(t=t)
    units = energy_series.attrs.get("units", "")
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = step / abs(energy_series)
        drift = (energy_series - expected) / abs(e0)
    variables = {
        "energy": (energy_series, "$E$", units),
        "input": (total_in, "input", units),
        "output": (total_out, "output", units),
        "expected": (expected, r"$E_0 + \mathrm{input} - \mathrm{output}$", units),
        "step_error": (step, "error per step", units),
        "relative_step_error": (relative, r"$r_n / |E_n|$", ""),
        "drift": (drift, r"$(E - E_\mathrm{expected}) / |E_0|$", ""),
    }
    out = {}
    for name, (series, label, u) in variables.items():
        series = series.copy()
        series.attrs = {"label": label, **({"units": u} if u else {})}
        out[name] = series
    return xr.Dataset(out)


@rank_zero
def plot_energy_balance(
    scalars,
    *,
    energy,
    sources=None,
    sinks=None,
    cumulative: bool = False,
    tolerance: float | None = None,
    show_terms: bool = True,
    title: str | None = None,
):
    """Plot the energy balance of an open system: the energy, its sources and losses, the error.

    The upper panel shows the energy, ``E_0 + input - output`` (dashed; the two overlap for a
    balanced scheme) and, with ``show_terms``, the input and output since the start. The lower
    panel shows ``|r_n| / |E_n|``, the relative error of every step (see
    :func:`energy_balance`), and the accumulated drift on a log scale, with the tolerance of
    the scheme as a line.

    Parameters
    ----------
    scalars : xarray.Dataset or mapping of str to xarray.DataArray
        The time series, each with the only dimension ``t``.
    energy : str or sequence of str
        The energy, or the names of its parts (summed).
    sources : str or sequence of str, optional
        What entered between two samples (summed). Default: none.
    sinks : str or sequence of str, optional
        What left between two samples (summed). Default: none.
    cumulative : bool, optional
        Whether ``sources`` and ``sinks`` are running totals. Default: ``False``.
    tolerance : float, optional
        The tolerance of the nonlinear iteration, drawn as a line in the lower panel. Default:
        none.
    show_terms : bool, optional
        Draw the input and output in the upper panel. Default: ``True``.
    title : str, optional
        The figure's title. Default: "Energy balance".

    Returns
    -------
    PlotResult
        The figure, the two axes and the drawn lines; ``data["balance"]`` holds
        :func:`energy_balance`.

    Raises
    ------
    ValueError
        If a name is missing or a series is not over ``t`` alone.

    See Also
    --------
    energy_balance : The numbers.
    plasma_plots.plotting.plot_energy_budget : The parts of a closed system's energy.

    Examples
    --------
    >>> plot_energy_balance(
    ...     log,
    ...     energy="energy",
    ...     sources="source",
    ...     sinks="wall_loss",
    ...     tolerance=1e-10,
    ... )
    """
    import matplotlib.pyplot as plt

    from .arrays import axis_label
    from .plotting import PlotResult, _plot_style

    balance = energy_balance(
        scalars, energy=energy, sources=sources, sinks=sinks, cumulative=cumulative
    )
    t = balance.t.values
    units = balance.energy.attrs.get("units", "")
    with _plot_style():
        fig, axes = plt.subplots(
            2, 1, figsize=(6.4, 6.4), sharex=True, layout="constrained"
        )
    top, bottom = axes
    artists = []
    with _plot_style():
        artists += top.plot(t, balance.energy, color="k", lw=2, label="$E$")
        artists += top.plot(
            t,
            balance.expected,
            color="C3",
            ls="--",
            label=r"$E_0 + \mathrm{input} - \mathrm{output}$",
        )
        if show_terms and sources:
            artists += top.plot(t, balance.input, color="C2", label="input")
        if show_terms and sinks:
            artists += top.plot(t, balance.output, color="C1", label="output")
        top.set(
            ylabel=f"energy [{units}]" if units else "energy",
            title="Energy balance" if title is None else title,
        )
        top.legend(fontsize="small")
        step = np.abs(balance.relative_step_error.values)
        drift = np.abs(balance.drift.values)
        artists += bottom.plot(
            t, np.where(step > 0, step, np.nan), ".-", ms=3, label="error per step"
        )
        artists += bottom.plot(
            t, np.where(drift > 0, drift, np.nan), color="C3", label="accumulated drift"
        )
        if tolerance is not None:
            artists.append(
                bottom.axhline(tolerance, color="k", ls=":", lw=1, label="tolerance")
            )
        bottom.set_yscale("log")
        bottom.set(
            xlabel=axis_label(balance.energy, "t"),
            ylabel=r"$|\Delta E| / |E|$",
        )
        bottom.legend(fontsize="small")
    return PlotResult(fig, list(axes), artists, data={"balance": balance})


def load_imbalance(data: xr.DataArray, *, rank: str = "rank") -> xr.Dataset:
    """Return the spread of a quantity over MPI ranks: its extremes, mean and imbalance.

    Parameters
    ----------
    data : xarray.DataArray
        A quantity per rank, e.g. particles, leaves or time per step, over ``rank`` and
        optionally ``t``.
    rank : str, optional
        The rank dimension. Default: ``"rank"``.

    Returns
    -------
    xarray.Dataset
        ``min``, ``mean``, ``max``, ``total`` over the ranks, ``imbalance`` (``max / mean``, 1
        for a perfect balance) and ``efficiency`` (``mean / max``, the fraction of the slowest
        rank's work the others do), over the other dimensions.

    Raises
    ------
    ValueError
        If ``data`` has no dimension ``rank``.

    Examples
    --------
    >>> load_imbalance(particles).imbalance.max()
    """
    if rank not in data.dims:
        raise ValueError(f"no dimension {rank!r} among {data.dims}")
    low, mean, high = data.min(rank), data.mean(rank), data.max(rank)
    with np.errstate(divide="ignore", invalid="ignore"):
        imbalance = high / mean
    return xr.Dataset(
        {
            "min": low,
            "mean": mean,
            "max": high,
            "total": data.sum(rank),
            "imbalance": imbalance.assign_attrs(label="max / mean"),
            "efficiency": (1.0 / imbalance).assign_attrs(label="mean / max"),
        }
    )


@rank_zero
def plot_load_balance(
    data: xr.DataArray,
    *,
    rank: str = "rank",
    show_ranks: bool | None = None,
    title: str | None = None,
):
    """Plot how a quantity is spread over MPI ranks: over time, or per rank for one snapshot.

    Over ``t``, the upper panel shows the range over the ranks (shaded), their mean and, for
    up to 16 ranks (or with ``show_ranks``), every rank as a thin line; the lower panel shows
    the imbalance ``max / mean``. Without ``t`` it draws one bar per rank with the mean.

    Parameters
    ----------
    data : xarray.DataArray
        A quantity per rank (particles, leaves, time per step), over ``rank`` and optionally
        ``t``; its ``label`` and ``units`` name the axis.
    rank : str, optional
        The rank dimension. Default: ``"rank"``.
    show_ranks : bool, optional
        Draw every rank's line over time. Default: for up to 16 ranks.
    title : str, optional
        The title. Default: the data's label, with the largest imbalance.

    Returns
    -------
    PlotResult
        The figure, the axes (two over time) and the drawn artists; ``data["imbalance"]``
        holds :func:`load_imbalance`.

    Raises
    ------
    ValueError
        If ``data`` has no dimension ``rank``, or dimensions besides ``rank`` and ``t``.

    See Also
    --------
    load_imbalance : The numbers.

    Examples
    --------
    >>> plot_load_balance(particles_per_rank)
    >>> plot_load_balance(time_per_step.isel(t=-1))  # bars for one step
    """
    import matplotlib.pyplot as plt

    from .arrays import axis_label, value_label
    from .plotting import PlotResult, _label, _plot_style

    if rank not in data.dims:
        raise ValueError(f"no dimension {rank!r} among {data.dims}")
    extra = set(data.dims) - {rank, "t"}
    if extra:
        raise ValueError(f"select {sorted(extra)} first")
    spread = load_imbalance(data, rank=rank)
    worst = float(spread.imbalance.max())
    heading = (
        f"{_label(data) or 'load'}: max / mean up to {worst:.3g}"
        if title is None
        else title
    )
    ranks = data[rank].values if rank in data.coords else np.arange(data.sizes[rank])
    ylabel = value_label(data) or "load"
    artists = []
    if "t" not in data.dims:
        with _plot_style():
            fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
            artists.append(ax.bar(ranks, data.values, color="C0", width=0.8))
            artists.append(
                ax.axhline(float(spread["mean"]), color="k", ls="--", label="mean")
            )
            ax.set(xlabel=rank, ylabel=ylabel, title=heading)
            ax.legend(fontsize="small")
        return PlotResult(fig, ax, artists, data={"imbalance": spread})
    data = data.transpose("t", rank)
    t = data.t.values
    show_ranks = data.sizes[rank] <= 16 if show_ranks is None else show_ranks
    with _plot_style():
        fig, axes = plt.subplots(
            2, 1, figsize=(6.4, 6.0), sharex=True, layout="constrained"
        )
        top, bottom = axes
        # a polygon, not fill_between, so that the Plotly version shows it too
        artists += top.fill(
            np.concatenate([t, t[::-1]]),
            np.concatenate([spread["min"].values, spread["max"].values[::-1]]),
            color="C0",
            alpha=0.2,
            lw=0,
        )
        if show_ranks:
            for i in range(data.sizes[rank]):
                artists += top.plot(
                    t, data.isel({rank: i}), color="0.55", lw=0.6, alpha=0.8
                )
        artists += top.plot(t, spread["mean"], color="k", lw=1.8, label="mean")
        artists += top.plot(t, spread["max"], color="C3", lw=1.2, label="max")
        top.set(ylabel=ylabel, title=heading)
        top.legend(fontsize="small")
        artists += bottom.plot(t, spread.imbalance, color="C3")
        artists.append(bottom.axhline(1.0, color="k", ls=":", lw=1))
        bottom.set(xlabel=axis_label(data, "t"), ylabel="max / mean")
    return PlotResult(fig, list(axes), artists, data={"imbalance": spread})
