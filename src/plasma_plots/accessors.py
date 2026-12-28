"""The ``.plasma`` accessor: plots, diagnostics and plot data of a single labeled array or dataset.

Every product of an :class:`~struphy.Output` carries this accessor after importing
``plasma_plots``, and so does every array derived from one:

- ``array.plasma.plot`` (:class:`ArrayPlots`), ``array.plasma.analysis`` (:class:`ArrayAnalysis`)
  and ``array.plasma.data`` (:class:`ArrayData`) for an ``xarray.DataArray``;
- ``dataset.plasma.plot`` (:class:`DatasetPlots`), ``dataset.plasma.analysis``
  (:class:`DatasetAnalysis`) and ``dataset.plasma.data`` (:class:`DatasetData`) for an
  ``xarray.Dataset``, e.g. an orbits product.

Dimensions that are neither displayed nor swept are selected by naming them: an integer is a
position (``t=0`` the first, ``t=-1`` the last), and a float is the nearest coordinate value
(``t=0.35``).

Examples
--------
>>> import plasma_plots
>>> phi.plasma.plot.slice(x="eta1", y="eta2", t=-1)
>>> energy.plasma.analysis.growth_rate(window=(0.0, 5.0))
>>> orbits.plasma.plot.trajectories()
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import xarray as xr

from .arrays import logical_dims
from .plotly_backend import with_backend

Coordinates = Literal["logical", "physical"]
Plane = Literal["XY", "XZ", "YZ", "RZ", "X1X2"]
Backend = Literal["matplotlib", "plotly", "tikz"]


class _ArrayAccessor:
    def __init__(self, array: xr.DataArray):
        self._array = array

    def _view(self, x, y, sweep, coords, plane, selection):
        from .plotting import View

        select, index = {}, {}
        for dim, value in selection.items():
            if dim not in self._array.dims:
                raise TypeError(
                    f"{dim!r} is not a dimension of {self._array.name!r}; its dimensions are {self._array.dims}"
                )
            if value in (
                "first",
                "last",
            ):  # accepted, but integer positions are the documented form
                index[dim] = 0 if value == "first" else -1
            elif isinstance(value, (bool, str)):
                raise TypeError(
                    f"cannot select {dim}={value!r}; use an integer position (e.g. {dim}=-1) or a float value"
                )
            elif isinstance(value, (int, np.integer)):
                index[dim] = int(value)
            else:
                select[dim] = float(value)
        return View(
            x=x,
            y=y,
            sweep=sweep,
            select=select,
            isel=index,
            coordinates=coords,
            plane=plane,
        )


class ArrayPlots(_ArrayAccessor):
    """Plots of one array, as ``array.plasma.plot.<kind>(...)``.

    Dimensions that are neither displayed nor swept are selected by naming them: an integer is a
    position (``t=0`` the first, ``t=-1`` the last), and a float is the nearest coordinate value
    (``t=0.35``). Selecting a name that is not a dimension of the array, or a string or bool
    value, raises ``TypeError``.

    See Also
    --------
    ArrayData : The data behind each of these plots, without rendering it.
    ArrayAnalysis : Quantitative diagnostics of the same array.

    Examples
    --------
    >>> phi.plasma.plot.slice(x="eta1", y="eta2", t=-1)
    >>> phi.plasma.plot.lineout(x="eta1", t=-1, eta2=0.5, eta3=0)
    """

    @with_backend
    def timeseries(
        self,
        *others,
        logy: bool = True,
        fit=None,
        fit_amplitude: bool = False,
        title: str | None = None,
        ax=None,
        reference=None,
        label=None,
        backend: Backend | None = None,
    ):
        """Plot this time series, and any others given, in one axes.

        Parameters
        ----------
        *others
            Further arrays with the single dimension ``t``; they may come from other runs and
            need not share this array's time grid.
        fit : (float or None, float or None) or bool, optional
            Time window ``(t0, t1)`` of an exponential fit per series (``None`` for an open end),
            or ``True`` for the whole series. Rates are in ``result.fit_results``. Default: no fit.
        fit_amplitude : bool, optional
            The series is quadratic in an amplitude (e.g. an energy); fit the amplitude's rate.
            Default: ``False``.
        reference : callable, array, (t, values) pair or dict, optional
            Exact or expected curves, drawn dashed: a function of ``t``, an array, a
            ``(t, values)`` pair, or a mapping of labels to these.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes, the drawn lines, and in ``fit_results`` one
            :class:`~plasma_plots.analysis.FitResult` (or ``None``) per series.

        See Also
        --------
        plasma_plots.plotting.plot_timeseries : The function behind this method.
        ArrayData.timeseries : The validated series, without plotting them.
        ArrayAnalysis.growth_rate : The same fit, without plotting it.

        Examples
        --------
        >>> energy.plasma.plot.timeseries(
        ...     logy=True, fit=(0.0, 2.0), fit_amplitude=True
        ... )
        >>> energy.plasma.plot.timeseries(other_run_energy)
        """
        from .analysis import GrowthFit
        from .plotting import plot_timeseries

        growth = None
        if fit is not None and fit is not False:
            window = (None, None) if fit is True else tuple(fit)
            growth = GrowthFit(window=window, amplitude_from_quadratic=fit_amplitude)
        return plot_timeseries(
            [self._array, *others],
            ax=ax,
            logy=logy,
            fit=growth,
            title=title,
            reference=reference,
            label=label,
        )

    @with_backend
    def lineout(
        self,
        *,
        x: str | None = None,
        ax=None,
        title: str | None = None,
        reference=None,
        x_of=None,
        xlabel: str | None = None,
        rationals: int | None = None,
        nfp: int | None = None,
        rank_boundaries=None,
        rank_boundary_color="red",
        label: str | None = None,
        color=None,
        step: Literal["pre", "mid", "post"] | None = None,
        logx: bool = False,
        logy: bool = False,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot a one-dimensional profile after selecting every other dimension.

        Parameters
        ----------
        x : str, optional
            The dimension to keep. Default: the only one left after ``selection``.
        rank_boundaries : sequence of float or mpiarray Layout, optional
            Coordinate values to mark with dashed vertical lines, e.g. the boundaries
            between MPI ranks: an explicit sequence of values, already in the kept
            dimension's own coordinate, or (duck-typed, so no mpiarray import is needed
            here) a ``Layout`` whose axis for the kept dimension is found by name among
            this array's own dimensions and passed to its ``boundary_values``. Default:
            none drawn.
        rank_boundary_color : optional
            Their color. Default: red.
        **selection
            The other dimensions: an integer is a position (``t=-1`` the last), a float the
            nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn lines.

        See Also
        --------
        plasma_plots.plotting.plot_lineout : The function behind this method.
        ArrayData.lineout : The selected profile, without plotting it.

        Examples
        --------
        >>> phi.plasma.plot.lineout(x="eta1", t=-1, eta2=0.5, eta3=0)
        >>> T.plasma.plot.lineout(
        ...     x="eta1", t=-1, reference=exact, x_of=lambda eta1: L * eta1
        ... )
        >>> # GVEC's ι(ρ) and its rational surfaces
        >>> ev.iota.plasma.plot.lineout(rationals=4)
        """
        from .plotting import _select, plot_lineout

        view = self._view(None, None, "t", "logical", "XY", selection)
        selected = _select(self._array, view)
        if (
            rank_boundaries is not None
            and not isinstance(rank_boundaries, dict)
            and hasattr(rank_boundaries, "boundary_values")
            and selected.ndim == 1
        ):
            kept = selected.dims[0]
            axis = self._array.dims.index(kept)
            rank_boundaries = rank_boundaries.boundary_values(
                axis, self._array.coords[kept].to_numpy()
            )
        return plot_lineout(
            selected,
            x=x,
            ax=ax,
            title=title,
            reference=reference,
            x_of=x_of,
            rank_boundaries=rank_boundaries,
            rank_boundary_color=rank_boundary_color,
            xlabel=xlabel,
            rationals=rationals,
            nfp=nfp,
            label=label,
            color=color,
            step=step,
            logx=logx,
            logy=logy,
        )

    @with_backend
    def line_animation(
        self,
        *,
        x: str | None = None,
        sweep: str = "t",
        reference=None,
        x_of=None,
        xlabel: str | None = None,
        ylim=None,
        step: int = 1,
        max_frames: int | None = None,
        interval: int = 100,
        title: str | None = None,
        alongside=None,
        alongside_logy: bool = False,
        backend: Backend | None = None,
        **selection,
    ):
        """Animate a one-dimensional profile over ``sweep``.

        Optionally with the exact profile of each frame (``reference=lambda x, t: ...``). Keep a
        reference to the returned animation, or it stops.

        Parameters
        ----------
        **selection
            Every dimension but ``x`` and ``sweep``: an integer is a position (``eta2=0``), a
            float the nearest coordinate value.
        backend : {"matplotlib", "plotly"}, optional
            Draw with Matplotlib, or as an interactive Plotly figure with a slider (in
            ``result.fig``; needs plotly, see :mod:`plasma_plots.plotly_backend`). Default: the
            one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        matplotlib.animation.FuncAnimation or PlotResult
            The animation, one frame per step along ``sweep``; with ``backend="plotly"`` a result
            whose Plotly figure has a slider and Play/Pause buttons.

        See Also
        --------
        plasma_plots.plotting.animate_lines : The function behind this method.
        ArrayPlots.lineout : One frame, as a static plot.

        Examples
        --------
        >>> T.plasma.plot.line_animation(reference={"exact": exact}, step=2)
        >>> u.plasma.plot.line_animation(
        ...     x="eta1",
        ...     alongside=[n, [en_U, en_B]],
        ...     alongside_logy=True,
        ...     eta2=0,
        ...     eta3=0,
        ... )
        """
        from .plotting import _select, animate_lines

        view = self._view(None, None, sweep, "logical", "XY", selection)
        return animate_lines(
            _select(self._array, view),
            x=x,
            sweep=sweep,
            reference=reference,
            x_of=x_of,
            xlabel=xlabel,
            ylim=ylim,
            step=step,
            max_frames=max_frames,
            interval=interval,
            title=title,
            alongside=alongside,
            alongside_logy=alongside_logy,
        )

    @with_backend
    def against_theory(
        self,
        theory=None,
        *,
        show_error: bool = True,
        xlabel=None,
        ylabel=None,
        title=None,
        logx: bool = False,
        logy: bool = False,
        backend: Backend | None = None,
    ):
        """Plot these measured values as points against a ``theory`` function.

        The array is 1-D, over a parameter (e.g. the wavenumber); the relative error is shown
        too.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes (with ``show_error``, the upper one) and the drawn artists.

        See Also
        --------
        plasma_plots.plotting.plot_measured_vs_theory : The function behind this method.
        ArrayAnalysis.trace_branch : Measured frequencies of a dispersion branch, to plot here.

        Examples
        --------
        >>> traced = spectrum.plasma.analysis.trace_branch(
        ...     bohm_gross, k_range=(1.5, 5.5)
        ... )
        >>> traced.omega.plasma.plot.against_theory(bohm_gross)
        """
        from .plotting import plot_measured_vs_theory

        return plot_measured_vs_theory(
            self._array,
            theory,
            show_error=show_error,
            xlabel=xlabel,
            ylabel=ylabel,
            title=title,
            logx=logx,
            logy=logy,
        )

    @with_backend
    def convergence(
        self,
        *others,
        order: float | None = None,
        last: int | None = None,
        xlabel: str | None = None,
        title: str = "Convergence",
        ax=None,
        backend: Backend | None = None,
    ):
        """Plot these errors against their resolution (or step size) on log-log axes, with the order.

        The array is 1-D over the resolution, e.g. an error norm per number of cells; each series
        gets its fitted convergence order (or, with ``order``, a reference slope).

        Parameters
        ----------
        *others
            Further 1-D error arrays, e.g. of other methods or norms, drawn in the same axes.
        last : int, optional
            Fit the order to (or draw the reference slope through) the last ``last`` samples of
            each series only, e.g. the finest resolutions once the coarse ones are not yet
            asymptotic. Default: all samples.
        xlabel : str, optional
            The horizontal axis label. Default: the coordinate's label.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and, per series, the error line and its fitted or reference line.

        Raises
        ------
        ValueError
            If an array is not one-dimensional.

        See Also
        --------
        plasma_plots.plotting.plot_convergence : The function behind this method.
        plasma_plots.analysis.convergence_order : The fitted order, without plotting it.

        Examples
        --------
        >>> errors = xr.DataArray(
        ...     l2_errors, dims="n", coords={"n": [16, 32, 64, 128]}, name="L2 error"
        ... )
        >>> errors.plasma.plot.convergence(max_errors, backend="plotly")
        """
        from .arrays import axis_label
        from .plotting import _label, plot_convergence

        result = None
        for series in (self._array, *others):
            if series.ndim != 1:
                raise ValueError(
                    f"convergence needs one-dimensional errors; got {series.dims}"
                )
            (dim,) = series.dims
            drawn = plot_convergence(
                np.asarray(series[dim], dtype=float),
                np.asarray(series, dtype=float),
                ax=ax if result is None else result.ax,
                order=order,
                last=last,
                label=_label(series) or None,
                xlabel=xlabel or axis_label(series, dim),
                title=title,
            )
            if result is None:
                result = drawn
            else:
                result.artists.extend(drawn.artists)
        return result

    @with_backend
    def vector(
        self,
        *,
        x: str,
        y: str,
        components: tuple[int, int] = (0, 1),
        stride: int = 1,
        coordinates: Coordinates = "logical",
        ax=None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot two vector components after selecting time and remaining dimensions.

        Parameters
        ----------
        **selection
            Every dimension but ``x``, ``y`` and the component dimension, e.g. ``t=-1, eta3=0``:
            an integer is a position, a float the nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the quiver.

        See Also
        --------
        plasma_plots.plotting.plot_vector : The function behind this method.
        ArrayData.vector : The selected, strided components, without plotting them.

        Examples
        --------
        >>> E.plasma.plot.vector(x="eta1", y="eta2", t=-1, eta3=0)
        """
        from .plotting import _select, plot_vector

        view = self._view(None, None, "t", coordinates, "XY", selection)
        return plot_vector(
            _select(self._array, view),
            x=x,
            y=y,
            components=components,
            stride=stride,
            coordinates=coordinates,
            ax=ax,
        )

    @with_backend
    def volume_slices(
        self,
        *,
        indices: dict[str, int] | None = None,
        cmap=None,
        backend: Backend | None = None,
        **selection,
    ):
        """Render three orthogonal slices of a selected scalar volume.

        Parameters
        ----------
        **selection
            Every dimension but the three of the volume, e.g. ``t=-1``: an integer is a
            position, a float the nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the three axes and the drawn meshes.

        See Also
        --------
        plasma_plots.plotting.plot_volume_slices : The function behind this method.
        ArrayData.volume_slices : The three planes, without plotting them.

        Examples
        --------
        >>> density.plasma.plot.volume_slices(t=-1)
        """
        from .plotting import _select, plot_volume_slices

        view = self._view(None, None, "t", "logical", "XY", selection)
        return plot_volume_slices(
            _select(self._array, view), indices=indices, cmap=cmap
        )

    def volume(
        self, *, name: str | None = None, cmap="viridis", opacity="linear", **selection
    ):
        """Create a PyVista volume plotter for a selected scalar field.

        Parameters
        ----------
        **selection
            Every dimension but ``eta1``, ``eta2``, ``eta3``, e.g. ``t=-1``: an integer is a
            position, a float the nearest coordinate value.

        Returns
        -------
        pyvista.Plotter
            The plotter, not yet shown; call ``plotter.show()``.

        See Also
        --------
        plasma_plots.plotting.pyvista_volume : The function behind this method.
        ArrayPlots.isosurface : Contour surfaces instead of a volume rendering.

        Examples
        --------
        >>> density.plasma.plot.volume(cmap="viridis", opacity="linear", t=-1).show()
        """
        from .plotting import _select, pyvista_volume

        view = self._view(None, None, "t", "logical", "XY", selection)
        return pyvista_volume(
            _select(self._array, view), name=name, cmap=cmap, opacity=opacity
        )

    def _spatial_selection(self, selection):
        from .plotting import _select

        return _select(
            self._array, self._view(None, None, "t", "logical", "XY", selection)
        )

    def isosurface(
        self,
        *,
        values=5,
        cmap="viridis",
        opacity: float | list[float] = 1.0,
        colors=None,
        labels: list[str] | None = None,
        clim=None,
        show_domain: bool = True,
        title: str | None = None,
        symmetric: bool = False,
        robust: bool = False,
        plotter=None,
        **selection,
    ):
        """Draw PyVista contour surfaces of this scalar field in physical space.

        For a 2-D field, contour lines over the colored plane instead. ``opacity`` and
        ``colors`` take one value for all levels or one per level; explicit ``colors`` replace
        the colormap's scalar bar with a legend of the levels (or of ``labels``). The other
        options are those of :func:`~plasma_plots.pyvista_plots.pyvista_isosurface`.

        Parameters
        ----------
        **selection
            Every dimension but ``eta1``, ``eta2``, ``eta3``, e.g. ``t=-1``: an integer is a
            position, a float the nearest coordinate value.

        Returns
        -------
        pyvista.Plotter
            The plotter with the surfaces, not yet shown.

        See Also
        --------
        plasma_plots.pyvista_plots.pyvista_isosurface : The function behind this method.
        ArrayPlots.slices_3d : Surfaces of constant logical coordinate instead.

        Examples
        --------
        >>> phi.plasma.plot.isosurface(values=[-0.5, 0.5], cmap="RdBu_r", t=0).show()
        >>> phi.plasma.plot.isosurface(
        ...     values=[0, 0.2],
        ...     colors=["tab:blue", "lightgrey"],
        ...     opacity=[1, 0.3],
        ...     t=0,
        ... ).show()
        """
        from .pyvista_plots import pyvista_isosurface

        return pyvista_isosurface(
            self._spatial_selection(selection),
            values=values,
            cmap=cmap,
            opacity=opacity,
            colors=colors,
            labels=labels,
            clim=clim,
            show_domain=show_domain,
            title=title,
            plotter=plotter,
            symmetric=symmetric,
            robust=robust,
        )

    def slices_3d(
        self,
        *,
        cuts: dict | None = None,
        cmap="viridis",
        clim=None,
        show_domain: bool = True,
        title: str | None = None,
        symmetric: bool = False,
        robust: bool = False,
        opacity: float = 1.0,
        plotter=None,
        **selection,
    ):
        """Draw PyVista surfaces of constant logical coordinate in physical space.

        E.g. ``cuts={"eta3": [0, 0.25]}`` for poloidal cross-sections, ``cuts={"eta1": 0.8}`` for
        one flux surface. A 2-D field is shown as its whole plane by default.

        Parameters
        ----------
        opacity : float, optional
            Opacity of the cuts, from 0 to 1. Default: ``1.0``.
        **selection
            Every dimension but ``eta1``, ``eta2``, ``eta3``, e.g. ``t=0``: an integer is a
            position, a float the nearest coordinate value.

        Returns
        -------
        pyvista.Plotter
            The plotter with the cuts, not yet shown.

        See Also
        --------
        plasma_plots.pyvista_plots.pyvista_slices : The function behind this method.
        ArrayData.slices_3d : The cuts, without drawing them.

        Examples
        --------
        >>> phi.plasma.plot.slices_3d(
        ...     cuts={"eta3": [0, 0.25, 0.5, 0.75]}, cmap="RdBu_r", t=0
        ... ).show()
        """
        from .pyvista_plots import pyvista_slices

        return pyvista_slices(
            self._spatial_selection(selection),
            cuts=cuts,
            cmap=cmap,
            clim=clim,
            show_domain=show_domain,
            title=title,
            plotter=plotter,
            symmetric=symmetric,
            robust=robust,
            opacity=opacity,
        )

    def glyphs(
        self,
        *,
        components: Literal["cartesian", "contravariant"] = "cartesian",
        stride: int = 2,
        scale: float | None = None,
        cmap="viridis",
        show_domain: bool = True,
        title: str | None = None,
        plotter=None,
        **selection,
    ):
        """Draw PyVista arrows of this ``(component, eta1, eta2, eta3)`` vector field.

        The arrows are colored by magnitude.

        Parameters
        ----------
        **selection
            Every dimension but ``component``, ``eta1``, ``eta2``, ``eta3``, e.g. ``t=-1``: an
            integer is a position, a float the nearest coordinate value.

        Returns
        -------
        pyvista.Plotter
            The plotter with the arrows, not yet shown.

        See Also
        --------
        plasma_plots.pyvista_plots.pyvista_glyphs : The function behind this method.
        ArrayPlots.streamlines : Field lines of the same field.

        Examples
        --------
        >>> B.plasma.plot.glyphs(stride=3, t=-1).show()
        """
        from .pyvista_plots import pyvista_glyphs

        return pyvista_glyphs(
            self._spatial_selection(selection),
            components=components,
            stride=stride,
            scale=scale,
            cmap=cmap,
            show_domain=show_domain,
            title=title,
            plotter=plotter,
        )

    def streamlines(
        self,
        *,
        components: Literal["cartesian", "contravariant"] = "cartesian",
        n_points: int = 100,
        source_radius: float | None = None,
        source_center=None,
        max_length: float | None = None,
        tube_radius: float | None = None,
        cmap="viridis",
        show_domain: bool = True,
        title: str | None = None,
        plotter=None,
        **selection,
    ):
        """Draw PyVista field lines of this vector field, e.g. magnetic field lines.

        Parameters
        ----------
        **selection
            Every dimension but ``component``, ``eta1``, ``eta2``, ``eta3``, e.g. ``t=-1``: an
            integer is a position, a float the nearest coordinate value.

        Returns
        -------
        pyvista.Plotter
            The plotter with the field lines, not yet shown.

        See Also
        --------
        plasma_plots.pyvista_plots.pyvista_streamlines : The function behind this method.
        ArrayPlots.glyphs : Arrows of the same field.

        Examples
        --------
        >>> B.plasma.plot.streamlines(
        ...     n_points=60, source_center=(3.5, 0, 0), t=-1
        ... ).show()
        """
        from .pyvista_plots import pyvista_streamlines

        return pyvista_streamlines(
            self._spatial_selection(selection),
            components=components,
            n_points=n_points,
            source_radius=source_radius,
            source_center=source_center,
            max_length=max_length,
            tube_radius=tube_radius,
            cmap=cmap,
            show_domain=show_domain,
            title=title,
            plotter=plotter,
        )

    def movie(
        self,
        path,
        *,
        kind: Literal["isosurface", "slices", "glyphs", "streamlines"] = "slices",
        step: int = 1,
        framerate: int = 10,
        clim=None,
        **options,
    ):
        """Render one PyVista 3-D view per time step into a GIF or video.

        Every dimension but ``t`` and the spatial (and ``component``) dimensions must already be
        selected.

        Parameters
        ----------
        **options
            Options of the chosen view, e.g. ``cuts=`` for ``kind="slices"`` (see
            :meth:`slices_3d`, :meth:`isosurface`, :meth:`glyphs`, :meth:`streamlines`).

        Returns
        -------
        str
            The path of the written file.

        See Also
        --------
        plasma_plots.pyvista_plots.save_movie : The function behind this method.

        Examples
        --------
        >>> phi.plasma.plot.movie(
        ...     "mode.gif",
        ...     kind="slices",
        ...     cuts={"eta3": [0, 0.25, 0.5, 0.75]},
        ...     cmap="RdBu_r",
        ... )
        """
        from .pyvista_plots import save_movie

        return save_movie(
            self._array,
            path,
            kind=kind,
            step=step,
            framerate=framerate,
            clim=clim,
            **options,
        )

    @with_backend
    def compare(
        self,
        other: xr.DataArray,
        *,
        mode: Literal["difference", "ratio"] = "difference",
        ax=None,
        backend: Backend | None = None,
    ):
        """Plot a one-dimensional aligned difference or ratio against another array.

        Parameters
        ----------
        other : xarray.DataArray
            The array to compare with, e.g. a reference run; aligned with this one first.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn line.

        See Also
        --------
        plasma_plots.plotting.plot_compare : The function behind this method.
        ArrayData.compare : The difference or ratio, without plotting it.

        Examples
        --------
        >>> field.plasma.plot.compare(reference_field, mode="ratio")
        """
        from .plotting import plot_compare

        return plot_compare(self._array, other, mode=mode, ax=ax)

    @with_backend
    def overlay_orbits(
        self,
        orbits: xr.Dataset,
        *,
        x: str,
        y: str,
        max_markers: int = 200,
        ax=None,
        cmap=None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot this field's slice with marker orbit paths from ``orbits`` overlaid.

        A Poincare-style diagnostic for checking particle confinement or orbit topology against a
        background field.

        Parameters
        ----------
        x : str
            The horizontal dimension of the slice. ``orbits`` must have a position variable of
            the same name (e.g. logical ``eta1``, to overlay directly on a logical-coordinates
            slice of this field).
        y : str
            The vertical dimension of the slice; ``orbits`` needs a variable of this name too.
        **selection
            Every other dimension of this field, e.g. ``t=-1``: an integer is a position, a
            float the nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes, the slice's mesh and one line per orbit.

        See Also
        --------
        plasma_plots.plotting.plot_field_with_orbits : The function behind this method.
        ArrayData.overlay_orbits : The slice and orbits, without plotting them.

        Examples
        --------
        >>> phi.plasma.plot.overlay_orbits(orbits, x="eta1", y="eta2", t=-1, eta3=0)
        """
        from .plotting import plot_field_with_orbits

        view = self._view(x, y, "t", "logical", "XY", selection)
        return plot_field_with_orbits(
            self._array, view, orbits, max_markers=max_markers, ax=ax, cmap=cmap
        )

    @with_backend
    def dispersion(
        self,
        *,
        dim: str | None = None,
        detrend: bool = True,
        branches: dict | None = None,
        log: bool = True,
        dynamic_range: float = 6.0,
        kmin: float | None = None,
        kmax: float | None = None,
        omega_max: float | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        cmap=None,
        ax=None,
        title: str | None = None,
        frequencies: dict | None = None,
        points: dict | None = None,
        fits=(),
        backend: Backend | None = None,
    ):
        """Plot the space-time power spectrum of this ``(t, dim)`` field as a dispersion relation.

        ``branches`` optionally overlays named theoretical curves (a mapping of label to a
        callable ``omega(k)``, or an explicit ``(k, omega)`` pair), to compare against, e.g.
        ``{"Bohm-Gross": lambda k: np.sqrt(1 + 3 * k**2)}``. ``frequencies`` draws labeled
        horizontal lines (cutoffs), ``points`` measured points (``(k, omega)`` pairs or
        :func:`plasma_plots.spectral.trace_branch` results).

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn artists.

        See Also
        --------
        plasma_plots.plotting.plot_dispersion : The function behind this method.
        ArrayAnalysis.dispersion : Just the spectrum, without plotting it.

        Examples
        --------
        >>> E.plasma.plot.dispersion(
        ...     dim="eta1", branches={"Bohm-Gross": lambda k: np.sqrt(1 + 3 * k**2)}
        ... )
        >>> # or pass the spectrum itself
        >>> spectrum = E.plasma.analysis.dispersion(dim="eta1")
        >>> fits = spectrum.plasma.analysis.fit_branches(n_branches=1)
        >>> spectrum.plasma.plot.dispersion(
        ...     kmin=0, fits=fits, dynamic_range=15, backend="plotly"
        ... )
        """
        from .plotting import plot_dispersion

        return plot_dispersion(
            self._array,
            dim=dim,
            detrend=detrend,
            branches=branches,
            log=log,
            dynamic_range=dynamic_range,
            kmin=kmin,
            kmax=kmax,
            omega_max=omega_max,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            ax=ax,
            title=title,
            frequencies=frequencies,
            points=points,
            fits=fits,
        )

    # Spectral plots: every dimension but t (and those a plot keeps) can be selected by keyword.

    def _time_selection(self, selection):
        from .plotting import _select

        return _select(
            self._array, self._view(None, None, "t", "logical", "XY", selection)
        )

    @with_backend
    def power_spectrum(
        self,
        *,
        dims=None,
        detrend: bool = True,
        window: str | None = None,
        peaks: int | None = None,
        band=None,
        frequencies: dict | None = None,
        logy: bool = True,
        omega_max: float | None = None,
        ordinary: bool = False,
        ax=None,
        title: str | None = None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot the power per frequency bin, averaged over ``dims``.

        ``dims`` defaults to all but ``component``; optional peak labels, a shaded filter
        ``band`` and reference ``frequencies`` (lines, or bands for ``(lo, hi)`` pairs), over
        ``ω`` or, with ``ordinary=True``, over ``f = ω / 2π``.

        Parameters
        ----------
        **selection
            Dimensions other than ``t`` to select first (e.g. a probe point ``eta1=0.4``): an
            integer is a position, a float the nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn artists; ``data`` holds the averaged ``"power"``
            and the found ``"peaks"``.

        See Also
        --------
        plasma_plots.spectral_plots.plot_power_spectrum : The function behind this method.
        ArrayAnalysis.time_fft : The spectrum, without plotting it.
        ArrayAnalysis.spectral_peaks : The peaks, without plotting them.

        Examples
        --------
        >>> band = phi.plasma.analysis.filter_time(dims=("eta1", "eta2", "eta3"))
        >>> phi.plasma.plot.power_spectrum(
        ...     peaks=2, band=band, frequencies={"TAE gap": omega_tae}
        ... )
        """
        from .spectral_plots import plot_power_spectrum

        return plot_power_spectrum(
            self._time_selection(selection),
            dims=dims,
            detrend=detrend,
            window=window,
            peaks=peaks,
            band=band,
            frequencies=frequencies,
            logy=logy,
            omega_max=omega_max,
            ordinary=ordinary,
            ax=ax,
            title=title,
        )

    @with_backend
    def filtered(self, result, *, ax=None, backend: Backend | None = None, **selection):
        """Plot a probe of this signal against a filtered reconstruction.

        ``result`` is a :meth:`ArrayAnalysis.filter_time` result or a filtered array; the probe
        is selected by keyword.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes, and the raw and the filtered line.

        See Also
        --------
        plasma_plots.spectral_plots.plot_filtered : The function behind this method.
        ArrayAnalysis.filter_time : The dominant band, reconstructed.
        ArrayAnalysis.band_filter : A chosen band, reconstructed.

        Examples
        --------
        >>> band = phi.plasma.analysis.filter_time(dims=("eta1", "eta2", "eta3"))
        >>> phi.plasma.plot.filtered(band, eta1=0.4, eta2=0.0, eta3=0.0)
        """
        from .spectral_plots import plot_filtered

        return plot_filtered(self._array, result, ax=ax, **selection)

    @with_backend
    def spectrogram(
        self,
        *,
        length,
        step=None,
        detrend: bool = True,
        window: str | None = "hann",
        log: bool = True,
        dynamic_range: float = 4.0,
        omega_max: float | None = None,
        frequencies: dict | None = None,
        ax=None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot short-time power spectra over ``(t, omega)``.

        Any dimensions that remain after ``selection`` are averaged.

        Parameters
        ----------
        length : int or float
            The window length: a number of samples (integer) or a time span (float).
        step : int or float, optional
            The shift between windows, in the same forms. Default: a quarter of ``length``.
        detrend : bool, optional
            Subtract each window's mean first. Default: ``True``.
        window : {"hann", None}, optional
            The taper of each window. Default: ``"hann"``.
        **selection
            Dimensions other than ``t`` to select first: an integer is a position, a float the
            nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn artists; ``data["spectrogram"]`` is the power.

        See Also
        --------
        plasma_plots.spectral_plots.plot_spectrogram : The function behind this method.
        plasma_plots.spectral.spectrogram : The spectra it plots.
        ArrayAnalysis.spectrogram : The spectra, without plotting them.

        Examples
        --------
        >>> signal.plasma.plot.spectrogram(length=200.0, step=10.0, omega_max=0.45)
        """
        from .spectral import spectrogram
        from .spectral_plots import plot_spectrogram

        power = spectrogram(
            self._time_selection(selection),
            length=length,
            step=step,
            detrend=detrend,
            window=window,
        )
        others = [d for d in power.dims if d not in ("t", "omega")]
        power = power.mean(others, keep_attrs=True) if others else power
        return plot_spectrogram(
            power,
            log=log,
            dynamic_range=dynamic_range,
            omega_max=omega_max,
            frequencies=frequencies,
            ax=ax,
        )

    @with_backend
    def mode_amplitudes(
        self,
        *,
        dims=None,
        names=("m", "n"),
        top: int = 6,
        fit=None,
        reduce: str = "max",
        scale=None,
        relative: bool = False,
        logy: bool = True,
        ax=None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot the amplitude of the strongest ``(m, n)`` modes of this field over time.

        Each mode is reduced over the remaining dimensions (e.g. radius) by ``reduce``, with
        optional growth fits (``fit=(t0, t1)`` or ``True``).

        Parameters
        ----------
        dims : sequence of str, optional
            The periodic dimensions to decompose. Default: the two logical angles,
            ``("eta2", "eta3")`` or GVEC's (see :func:`plasma_plots.spectral.mode_spectrum`).
        names : sequence of str, optional
            The names of the mode numbers along ``dims``. Default: ``("m", "n")``.
        reduce : {"max", "mean"}, optional
            How each mode is reduced over the remaining dimensions. Default: ``"max"``.
        scale : int or sequence of int, optional
            Multiplies the mode numbers, e.g. ``(1, 6)`` for full-torus ``n`` of a sixth of a
            torus. Default: 1, or nfp along GVEC's toroidal angle (see
            :func:`plasma_plots.spectral.mode_spectrum`).
        relative : bool, optional
            Show each mode relative to the mean (the zero mode). Default: ``False``.
        **selection
            Dimensions other than ``t`` to select first: an integer is a position, a float the
            nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes, the drawn lines, the fits in ``fit_results`` and the plotted
            ``data["amplitudes"]``.

        See Also
        --------
        plasma_plots.spectral_plots.plot_mode_amplitudes : The function behind this method.
        plasma_plots.spectral.mode_spectrum : The decomposition into modes.
        plasma_plots.spectral.mode_amplitudes : Real amplitudes of the modes.

        Examples
        --------
        >>> phi.plasma.plot.mode_amplitudes(top=2, fit=(100, 500))
        """
        from .spectral import mode_amplitudes, mode_spectrum
        from .spectral_plots import plot_mode_amplitudes

        amplitudes = mode_amplitudes(
            mode_spectrum(
                self._time_selection(selection), dims=dims, names=names, scale=scale
            ),
            relative=relative,
        )
        others = [d for d in amplitudes.dims if d not in ("t", "mode")]
        if others:
            amplitudes = getattr(amplitudes, reduce)(others, keep_attrs=True)
        return plot_mode_amplitudes(amplitudes, top=top, fit=fit, logy=logy, ax=ax)

    @with_backend
    def mode_map(
        self,
        *,
        dims=None,
        m_range=None,
        n_range=None,
        reduce: str = "max",
        scale=None,
        log: bool = True,
        ax=None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot ``|amplitude|`` over the ``(m, n)`` plane at one time.

        The time is selected by keyword (e.g. ``t=-1``); the amplitude is reduced over the
        remaining dimensions by ``reduce``.

        Parameters
        ----------
        dims : sequence of str, optional
            The two periodic dimensions to decompose. Default: the two logical angles,
            ``("eta2", "eta3")`` or GVEC's (see :func:`plasma_plots.spectral.mode_spectrum`).
        reduce : {"max", "mean"}, optional
            How the amplitude is reduced over the remaining dimensions. Default: ``"max"``.
        scale : int or sequence of int, optional
            Multiplies the mode numbers, e.g. ``(1, 6)`` for full-torus ``n`` of a sixth of a
            torus. Default: 1, or nfp along GVEC's toroidal angle (see
            :func:`plasma_plots.spectral.mode_spectrum`).
        **selection
            The time and any other dimensions to select first, e.g. ``t=-1``: an integer is a
            position, a float the nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes, the mesh and the plotted ``data["amplitude"]``.

        See Also
        --------
        plasma_plots.spectral_plots.plot_mode_map : The function behind this method.
        plasma_plots.spectral.mode_spectrum : The decomposition into modes.

        Examples
        --------
        >>> phi.plasma.plot.mode_map(t=-1, m_range=(0, 16))
        """
        from .spectral import mode_spectrum
        from .spectral_plots import plot_mode_map

        modes = abs(
            mode_spectrum(self._time_selection(selection), dims=dims, scale=scale)
        )
        others = [d for d in modes.dims if d not in ("m", "n")]
        if others:
            modes = getattr(modes, reduce)(others, keep_attrs=True)
        return plot_mode_map(modes, m_range=m_range, n_range=n_range, log=log, ax=ax)

    @with_backend
    def radial_power(
        self,
        *,
        x: str | None = None,
        x_of=None,
        xlabel: str | None = None,
        continuum=None,
        detrend: bool = True,
        window: str | None = None,
        log: bool = True,
        dynamic_range: float = 3.0,
        omega_max: float | None = None,
        ax=None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot the time-power over ``(omega, x)``, averaged over the other dimensions.

        The other dimensions are e.g. the angles; optional continuous spectra are drawn on top.

        Parameters
        ----------
        detrend : bool, optional
            Subtract the temporal mean first. Default: ``True``.
        window : {None, "hann"}, optional
            The taper of the time FFT. Default: ``None`` (boxcar).
        **selection
            Dimensions to select first: an integer is a position, a float the nearest
            coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes, the drawn artists and the plotted ``data["power"]``.

        See Also
        --------
        plasma_plots.spectral_plots.plot_radial_power : The function behind this method.
        plasma_plots.spectral.time_fft : The transform it plots the power of.

        Examples
        --------
        >>> phi.plasma.plot.radial_power(
        ...     x_of=lambda eta1: 0.1 + 0.9 * eta1, omega_max=0.5
        ... )
        """
        from .spectral import time_fft
        from .spectral_plots import plot_radial_power

        x = logical_dims(self._array)[0] if x is None else x
        power = time_fft(
            self._time_selection(selection), detrend=detrend, window=window
        ).power
        others = [d for d in power.dims if d not in ("omega", x)]
        power = power.mean(others, keep_attrs=True) if others else power
        return plot_radial_power(
            power,
            x=x,
            x_of=x_of,
            xlabel=xlabel,
            continuum=continuum,
            log=log,
            dynamic_range=dynamic_range,
            omega_max=omega_max,
            ax=ax,
        )

    @with_backend
    def mode_profiles(
        self,
        omega: float | None = None,
        *,
        x: str | None = None,
        dims=None,
        x_of=None,
        xlabel: str | None = None,
        top: int = 4,
        phase: bool = True,
        scale=None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot the radial profile of each ``(m, n)`` harmonic of this field.

        Parameters
        ----------
        omega : float, optional
            A frequency: the eigenfunction at that frequency (amplitude and phase),
            ``mode_spectrum(mode_structure(field, omega))``. Default: the harmonics' amplitudes
            at one time, which is then selected by keyword (e.g. ``t=-1``).
        dims : sequence of str, optional
            The periodic dimensions to decompose. Default: the two logical angles,
            ``("eta2", "eta3")`` or GVEC's (see :func:`plasma_plots.spectral.mode_spectrum`).
        scale : int or sequence of int, optional
            Multiplies the mode numbers, e.g. ``(1, 6)`` for full-torus ``n`` of a sixth of a
            torus. Default: 1, or nfp along GVEC's toroidal angle (see
            :func:`plasma_plots.spectral.mode_spectrum`).
        **selection
            Dimensions to select first (without ``omega``, the time): an integer is a position,
            a float the nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes, the drawn lines and the plotted ``data["profiles"]``.

        Raises
        ------
        ValueError
            Without ``omega``, if ``t`` is not selected.

        See Also
        --------
        plasma_plots.spectral_plots.plot_mode_profiles : The function behind this method.
        ArrayAnalysis.mode_structure : The complex amplitude at one frequency.
        ArrayAnalysis.mode_spectrum : The decomposition into modes.

        Examples
        --------
        >>> phi.plasma.plot.mode_profiles(
        ...     omega, x_of=lambda eta1: 0.1 + 0.9 * eta1, top=2
        ... )
        >>> phi.plasma.plot.mode_profiles(t=-1, scale=(1, 6))
        """
        from .spectral import mode_amplitudes, mode_spectrum, mode_structure
        from .spectral_plots import plot_mode_profiles

        field = self._time_selection(selection)
        name = self._array.name or "the field"
        if omega is None:
            if "t" in field.dims:
                raise ValueError(
                    "select a time (e.g. t=-1), or pass omega for an eigenfunction"
                )
            structure = mode_amplitudes(mode_spectrum(field, dims=dims, scale=scale))
            title = f"Harmonics of {name}" + (
                f" at t = {float(field.t):.4g}" if "t" in field.coords else ""
            )
        else:
            structure = mode_spectrum(
                mode_structure(field, omega), dims=dims, scale=scale
            )
            title = f"Harmonics of {name} at omega = {omega:.4g}"
        return plot_mode_profiles(
            structure, x=x, x_of=x_of, xlabel=xlabel, top=top, phase=phase, title=title
        )

    @with_backend
    def profiles(
        self,
        *,
        x: str | None = None,
        over: str = "t",
        at=None,
        x_of=None,
        xlabel: str | None = None,
        ax=None,
        title: str | None = None,
        reference=None,
        logx: bool = False,
        logy: bool = False,
        cmap: str | None = None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot profiles along ``x`` at several values of ``over`` in one axes.

        By default four times; along a categorical ``over`` (species, cases) every value, in
        distinct colors. ``x_of`` maps ``x`` to the plotted axis (e.g. the minor radius);
        ``reference`` overlays the exact profiles (``lambda x, t: ...``); ``logx`` and
        ``logy`` make the axes logarithmic; ``cmap`` chooses the colors.

        Parameters
        ----------
        x : str, optional
            The dimension along the horizontal axis. Default: the radial logical one (``eta1``,
            or GVEC's ``rho``).
        **selection
            Every other dimension, e.g. ``eta2=0.125, eta3=0``: an integer is a position, a
            float the nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn lines.

        See Also
        --------
        plasma_plots.plotting.plot_profiles : The function behind this method.
        ArrayPlots.lineout : A single profile.

        Examples
        --------
        >>> T.plasma.plot.profiles(
        ...     x="eta1", at=[0, 10, 20, 40], reference={"exact": exact}
        ... )
        >>> density.plasma.plot.profiles(x="x", over="species", logy=True)
        """
        from .plotting import _select, plot_profiles

        x = logical_dims(self._array)[0] if x is None else x
        view = self._view(None, None, over, "logical", "XY", selection)
        return plot_profiles(
            _select(self._array, view),
            x=x,
            over=over,
            at=at,
            x_of=x_of,
            xlabel=xlabel,
            ax=ax,
            title=title,
            reference=reference,
            logx=logx,
            logy=logy,
            cmap=cmap,
        )

    @with_backend
    def cross_spectrum(
        self,
        other: xr.DataArray,
        *,
        dims=None,
        detrend: bool = True,
        window=None,
        omega_max=None,
        backend: Backend | None = None,
    ):
        """Plot the magnitude, coherence and phase of ``other`` relative to this signal.

        The coherence is shown only with ``dims``.

        Parameters
        ----------
        other : xarray.DataArray
            The second signal, on the same time grid; its phase is relative to this one.
        omega_max : float, optional
            The largest angular frequency shown. Default: all.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn artists; ``data`` holds ``"peak_omega"`` and
            ``"peak_phase_deg"``.

        See Also
        --------
        plasma_plots.spectral.cross_spectrum : The function behind this method.
        plasma_plots.spectral_plots.plot_cross_spectrum : The plot of its result.
        ArrayAnalysis.cross_spectrum : The spectrum, without plotting it.

        Examples
        --------
        >>> u.plasma.plot.cross_spectrum(b, dims="eta3", omega_max=1.5)
        """
        from .spectral import cross_spectrum
        from .spectral_plots import plot_cross_spectrum

        return plot_cross_spectrum(
            cross_spectrum(
                self._array, other, dims=dims, detrend=detrend, window=window
            ),
            omega_max=omega_max,
        )

    @with_backend
    def pencil_fit(
        self,
        *,
        n_modes: int = 1,
        pencil: int | None = None,
        detrend: bool = False,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot a matrix-pencil fit of this ``(t,)`` series.

        The samples against the fit, and the modes in the complex-frequency plane.

        Parameters
        ----------
        **selection
            Every dimension but ``t``, e.g. a probe point: an integer is a position, a float the
            nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn artists; ``data`` holds the ``"fit"`` and the
            reconstructed ``"model"``.

        See Also
        --------
        plasma_plots.spectral.matrix_pencil : The function behind this method.
        plasma_plots.spectral_plots.plot_pencil_fit : The plot of its result.
        ArrayAnalysis.matrix_pencil : The fit, without plotting it.

        Examples
        --------
        >>> probe.plasma.plot.pencil_fit(n_modes=1)
        """
        from .spectral import matrix_pencil
        from .spectral_plots import plot_pencil_fit

        signal = self._time_selection(selection)
        return plot_pencil_fit(
            signal,
            matrix_pencil(signal, n_modes=n_modes, pencil=pencil, detrend=detrend),
        )

    def view(
        self,
        *,
        x: str | None = None,
        y: str | None = None,
        sweep: str = "t",
        coords: Coordinates = "logical",
        plane: Plane = "XY",
        vmin=None,
        vmax=None,
        shared_clim: bool = True,
        cmap: str | None = None,
        equal_aspect: bool | None = None,
        title: str | None = None,
        symmetric: bool = False,
        robust: bool = False,
        levels=None,
        fill: bool = True,
        overlays: dict | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        colorbar_label: str | None = None,
        **selection,
    ) -> "SliceView":
        """Configure a reusable slice view without rendering a figure.

        Use xarray's ``.sel()``/``.isel()`` for general selection, or pass remaining dimensions
        here. The options apply to every presentation of the view: :meth:`slice`,
        :meth:`panels`, :meth:`viewer`, :meth:`animation` and :meth:`frames` take the same ones.

        Parameters
        ----------
        x : str, optional
            The dimension along the horizontal axis (logical coordinates). Default: the first
            of the two remaining dimensions.
        y : str, optional
            The dimension along the vertical axis. Default: the second remaining dimension.
        sweep : str, optional
            The dimension stepped through by panels, the viewer's slider, animations and
            exported frames. Default: ``"t"``.
        coords : {"logical", "physical"}, optional
            Draw over the logical coordinates, or over the mapped physical coordinates
            (``X``, ``Y``, ``Z``). Default: ``"logical"``.
        plane : {"XY", "XZ", "YZ", "RZ", "X1X2"}, optional
            The physical plane, with ``coords="physical"``: ``"RZ"`` uses ``R = √(X² + Y²)``,
            ``"X1X2"`` GVEC's reference coordinates. Default: ``"XY"``.
        vmin, vmax : float, optional
            Explicit color limits; each overrides its limit with or without ``shared_clim``.
        shared_clim : bool, optional
            Fix the color limits over all selected data, including frames omitted by a panel
            layout or export step; ``False`` rescales each frame. Default: ``True``.
        cmap : str, optional
            The colormap. Default: the Struphy style's.
        equal_aspect : bool, optional
            Equal axis scales. Default: ``True`` for physical coordinates, else ``False``.
        title : str, optional
            The title. Default: the array's label.
        symmetric : bool, optional
            Center the color limits on zero, for perturbations with a diverging ``cmap``.
            Default: ``False``.
        robust : bool, optional
            Take the color limits from the 1st/99th percentiles, so a few outliers do not wash
            out the rest. Default: ``False``.
        levels : int or sequence of float, optional
            Contour lines of the field on top, e.g. an interface or flux surfaces: a number of
            evenly spaced levels, or explicit values. Default: none.
        fill : bool, optional
            Draw the colored field; with ``False`` only the ``levels`` lines are drawn, colored
            by ``cmap``. Default: ``True``.
        overlays : dict, optional
            Further elements on top: ``contours_of`` (a second field whose contour lines are
            drawn, e.g. the flux function over the current; with ``contour_levels``,
            ``contour_color``), ``boundary=True`` (the grid's outline), ``grid_lines=n`` (every
            n-th grid line), ``lines`` (label to ``(x, y)`` or a function ``y(x)``, e.g.
            characteristics on a space-time map) and ``points`` (label to ``(x, y)``), in
            ``line_color`` and ``point_color`` (white by default, for dark colormaps);
            ``contour_labels=True`` writes the values on the contour lines, and ``geometry``
            draws shapes such as electrodes or walls on top (in ``geometry_color``, see
            :mod:`plasma_plots.geometry`); ``cells`` outlines the leaves of a refined mesh
            (anything :func:`~plasma_plots.amr.amr_cells` takes; for a sweep one mesh per value,
            or a dict of sweep values to meshes) in ``cell_color`` (a color, or ``"level"``,
            ``"rank"`` or ``"count"``) and ``cell_linewidth``, with ``cell_label`` in the legend;
            ``layers`` draws further fields over the slice in their own colors (a ``DataArray``,
            or a list of them or of dicts with ``data``, ``cmap``, ``vmin``, ``vmax``, ``label``
            and ``colorbar=True``), e.g. flames over a forest: NaN shows what lies below.
        xlabel : str, optional
            The horizontal axis label. Default: the coordinate's name and units.
        ylabel : str, optional
            The vertical axis label. Default: the coordinate's name and units.
        colorbar_label : str, optional
            The color bar label. Default: the array's label and units.
        **selection
            Every dimension but ``x``, ``y`` and ``sweep``: an integer is a position (``-1`` the
            last), a float the nearest coordinate value. Checked now; a name that is not a
            dimension raises ``TypeError``.

        Returns
        -------
        SliceView
            The configured view; it creates no figure and does not copy the array.

        See Also
        --------
        SliceView : What the configured view can draw.
        plasma_plots.plotting.plot_slice : The function that draws one slice.
        ArrayData.view : The selected data, sweep included, without plotting it.

        Examples
        --------
        >>> view = f.plasma.plot.view(x="eta1", y="v1", cmap="RdBu_r")
        >>> view.slice(t=-1)
        >>> view.panels(nrows=2, ncols=3)
        >>> view.save_frames("frames")
        """
        self._view(x, y, sweep, coords, plane, selection)  # validate selections now
        return SliceView(
            self._array,
            dict(x=x, y=y, sweep=sweep, coords=coords, plane=plane),
            selection,
            dict(
                vmin=vmin,
                vmax=vmax,
                shared_clim=shared_clim,
                cmap=cmap,
                equal_aspect=equal_aspect,
                title=title,
                symmetric=symmetric,
                robust=robust,
                levels=levels,
                fill=fill,
                overlays=overlays,
                xlabel=xlabel,
                ylabel=ylabel,
                colorbar_label=colorbar_label,
            ),
        )

    @with_backend
    def slice(
        self,
        *,
        x: str | None = None,
        y: str | None = None,
        sweep: str = "t",
        coords: Coordinates = "logical",
        plane: Plane = "XY",
        vmin=None,
        vmax=None,
        shared_clim: bool = True,
        cmap: str | None = None,
        equal_aspect: bool | None = None,
        title: str | None = None,
        symmetric: bool = False,
        robust: bool = False,
        levels=None,
        fill: bool = True,
        overlays: dict | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        colorbar_label: str | None = None,
        ax=None,
        backend: Backend | None = None,
        **selection,
    ):
        """Render one 2-D slice.

        The same as ``plot.view(...).slice(ax=ax)``; see :meth:`view` for the shared options.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            The axes to draw into. Default: a new figure.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn mesh.

        See Also
        --------
        ArrayPlots.view : The configured view this method draws, and its options.
        plasma_plots.plotting.plot_slice : The function that draws the slice.
        ArrayData.slice : The selected slice, without plotting it.

        Examples
        --------
        >>> phi.plasma.plot.slice(x="eta1", y="eta2", t=-1)
        >>> n.plasma.plot.slice(
        ...     coords="physical", plane="XY", t=-1, eta3=0, levels=[0.2]
        ... )
        """
        return self.view(
            x=x,
            y=y,
            sweep=sweep,
            coords=coords,
            plane=plane,
            vmin=vmin,
            vmax=vmax,
            shared_clim=shared_clim,
            cmap=cmap,
            equal_aspect=equal_aspect,
            title=title,
            symmetric=symmetric,
            robust=robust,
            levels=levels,
            fill=fill,
            overlays=overlays,
            xlabel=xlabel,
            ylabel=ylabel,
            colorbar_label=colorbar_label,
            **selection,
        ).slice(ax=ax)

    @with_backend
    def ring(
        self,
        *,
        radial: str | None = None,
        azimuthal: str | None = None,
        inner: float = 0.4,
        period: float | None = None,
        vmin=None,
        vmax=None,
        cmap=None,
        title: str | None = None,
        symmetric: bool = False,
        robust: bool = False,
        levels=None,
        fill: bool = True,
        colorbar_label: str | None = None,
        ax=None,
        backend: Backend | None = None,
        **selection,
    ):
        """Draw a 2-D polar field as an annulus (ring plot).

        The radial dimension maps linearly from ``inner`` to 1; the azimuthal coordinate wraps
        to 2*pi over its period. Select every other dimension first (e.g. ``t=-1``).

        Parameters
        ----------
        radial : str, optional
            The radial dimension. Default: the first remaining dimension.
        azimuthal : str, optional
            The azimuthal dimension. Default: the second remaining dimension.
        inner : float, optional
            Inner radius as a fraction of the outer radius, between 0 and 1. Default: ``0.4``
            (as in the picnic GUI); ``0`` fills the disk to the centre.
        period : float, optional
            Angular period of the azimuthal coordinate (default: its ``period`` attribute, else
            ``2*pi``).
        vmin : float, optional
            Lower color limit. Default: from the data.
        vmax : float, optional
            Upper color limit. Default: from the data.
        cmap : str or matplotlib.colors.Colormap, optional
            Colormap. Default: the plot style's colormap.
        title : str, optional
            Axes title. Default: the array's label.
        symmetric : bool, optional
            Center the color limits on zero. Default: ``False``.
        robust : bool, optional
            Take color limits from the 1st and 99th percentiles. Default: ``False``.
        levels : int or sequence of float, optional
            Contour lines over the colors. Default: none.
        fill : bool, optional
            Fill the annulus with colors; ``False`` for contour lines only. Default: ``True``.
        colorbar_label : str, optional
            Color bar label. Default: the array's label and units.
        ax : matplotlib.axes.Axes, optional
            Axes to draw into. Default: a new figure.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code.
        **selection
            Dimensions to select first: an integer is a position (``t=-1`` the last), a float
            the nearest coordinate value.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn mesh.

        See Also
        --------
        plasma_plots.plotting.plot_ring : The function behind this method.
        ArrayPlots.slice : A rectangular slice in logical or physical coordinates.

        Examples
        --------
        >>> field.plasma.plot.ring(t=-1, inner=0.4)
        """
        from .plotting import _select, plot_ring

        view = self._view(radial, azimuthal, "t", "logical", "XY", selection)
        return plot_ring(
            _select(self._array, view),
            radial=radial,
            azimuthal=azimuthal,
            inner=inner,
            period=period,
            ax=ax,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            title=title,
            symmetric=symmetric,
            robust=robust,
            levels=levels,
            fill=fill,
            colorbar_label=colorbar_label,
        )

    @with_backend
    def ring_animation(
        self,
        *,
        radial: str | None = None,
        azimuthal: str | None = None,
        sweep: str = "t",
        inner: float = 0.4,
        period: float | None = None,
        interval: int = 100,
        step: int = 1,
        max_frames: int | None = None,
        vmin=None,
        vmax=None,
        shared_clim: bool = True,
        cmap=None,
        title: str | None = None,
        symmetric: bool = False,
        robust: bool = False,
        colorbar_label: str | None = None,
        backend: Backend | None = None,
        **selection,
    ):
        """Animate a 2-D polar field as an annulus over a sweep dimension.

        The radial dimension maps linearly from ``inner`` to 1 and the azimuthal coordinate
        wraps to 2*pi over its period. Select every other dimension first.

        Parameters
        ----------
        radial : str, optional
            Radial dimension. Default: the first remaining dimension.
        azimuthal : str, optional
            Azimuthal dimension. Default: the second remaining dimension.
        sweep : str, optional
            Dimension to animate over. Default: ``"t"``.
        inner : float, optional
            Inner radius as a fraction of the outer radius, between 0 and 1. Default: ``0.4``;
            ``0`` fills the disk to the centre.
        period : float, optional
            Angular period of the azimuthal coordinate (default: its ``period`` attribute, else
            ``2*pi``).
        interval : int, optional
            Delay between frames in milliseconds. Default: ``100``.
        step : int, optional
            Show every ``step``-th value of the sweep. Default: ``1``.
        max_frames : int, optional
            Keep at most this many frames, evenly spaced. Default: all.
        vmin : float, optional
            Lower color limit. Default: from the data.
        vmax : float, optional
            Upper color limit. Default: from the data.
        shared_clim : bool, optional
            Take the color limits once over the whole sweep. Default: ``True``.
        cmap : str or matplotlib.colors.Colormap, optional
            Colormap. Default: the plot style's colormap.
        title : str, optional
            Title; each frame adds the sweep value. Default: the array's label.
        symmetric : bool, optional
            Center the color limits on zero. Default: ``False``.
        robust : bool, optional
            Take color limits from the 1st and 99th percentiles. Default: ``False``.
        colorbar_label : str, optional
            Color bar label. Default: the array's label and units.
        backend : {"matplotlib", "plotly"}, optional
            Draw with Matplotlib, or as an interactive Plotly figure with a slider.
        **selection
            Dimensions to select first: an integer is a position (``eta3=0``), a float the nearest
            coordinate value.

        Returns
        -------
        matplotlib.animation.FuncAnimation or PlotResult
            The animation; with ``backend="plotly"`` a result with a slider.

        See Also
        --------
        plasma_plots.plotting.animate_ring : The function behind this method.
        ArrayPlots.ring : One frame as a ring plot.

        Examples
        --------
        >>> density.plasma.plot.ring_animation(inner=0.0, step=2)
        """
        from .plotting import _select, animate_ring

        view = self._view(radial, azimuthal, sweep, "logical", "XY", selection)
        return animate_ring(
            _select(self._array, view),
            radial=radial,
            azimuthal=azimuthal,
            sweep=sweep,
            inner=inner,
            period=period,
            interval=interval,
            step=step,
            max_frames=max_frames,
            vmin=vmin,
            vmax=vmax,
            shared_clim=shared_clim,
            cmap=cmap,
            title=title,
            symmetric=symmetric,
            robust=robust,
            colorbar_label=colorbar_label,
        )

    @with_backend
    def panels(
        self,
        *,
        x: str | None = None,
        y: str | None = None,
        sweep: str = "t",
        coords: Coordinates = "logical",
        plane: Plane = "XY",
        vmin=None,
        vmax=None,
        shared_clim: bool = True,
        cmap: str | None = None,
        equal_aspect: bool | None = None,
        title: str | None = None,
        symmetric: bool = False,
        robust: bool = False,
        levels=None,
        fill: bool = True,
        overlays: dict | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        colorbar_label: str | None = None,
        nrows: int = 3,
        ncols: int = 4,
        backend: Backend | None = None,
        **selection,
    ):
        """Render evenly spaced snapshots along the sweep.

        The same as ``plot.view(...).panels(nrows=nrows, ncols=ncols)``; see :meth:`view` for the
        shared options.

        Parameters
        ----------
        nrows : int, optional
            The number of panel rows. Default: 3.
        ncols : int, optional
            The number of panel columns. Default: 4.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the array of axes and the drawn meshes.

        See Also
        --------
        ArrayPlots.view : The configured view this method draws, and its options.
        plasma_plots.plotting.plot_panels : The function that draws the panels.

        Examples
        --------
        >>> phi.plasma.plot.panels(x="eta1", y="eta2", nrows=2, ncols=3, eta3=0)
        """
        return self.view(
            x=x,
            y=y,
            sweep=sweep,
            coords=coords,
            plane=plane,
            vmin=vmin,
            vmax=vmax,
            shared_clim=shared_clim,
            cmap=cmap,
            equal_aspect=equal_aspect,
            title=title,
            symmetric=symmetric,
            robust=robust,
            levels=levels,
            fill=fill,
            overlays=overlays,
            xlabel=xlabel,
            ylabel=ylabel,
            colorbar_label=colorbar_label,
            **selection,
        ).panels(nrows=nrows, ncols=ncols)

    @with_backend
    def viewer(
        self,
        *,
        x: str | None = None,
        y: str | None = None,
        sweep: str = "t",
        coords: Coordinates = "logical",
        plane: Plane = "XY",
        vmin=None,
        vmax=None,
        shared_clim: bool = True,
        cmap: str | None = None,
        equal_aspect: bool | None = None,
        title: str | None = None,
        symmetric: bool = False,
        robust: bool = False,
        levels=None,
        fill: bool = True,
        overlays: dict | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        colorbar_label: str | None = None,
        backend: Backend | None = None,
        **selection,
    ):
        """Create an interactive slider view; keep a reference to the returned viewer.

        The same as ``plot.view(...).viewer()``; see :meth:`view` for the shared options.

        Parameters
        ----------
        backend : {"matplotlib", "plotly"}, optional
            Draw with Matplotlib, or as an interactive Plotly figure with a slider (in
            ``result.fig``; needs plotly, see :mod:`plasma_plots.plotly_backend`). Default: the
            one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        plasma_plots.plotting.InteractiveSliceViewer or PlotResult
            The viewer, with sliders for the unselected dimensions; with ``backend="plotly"`` a
            result whose Plotly figure has one slider (one unselected dimension at most).

        See Also
        --------
        ArrayPlots.view : The configured view this method draws, and its options.
        plasma_plots.plotting.InteractiveSliceViewer : The viewer class.

        Examples
        --------
        >>> viewer = phi.plasma.plot.viewer(x="eta1", y="eta2")
        """
        return self.view(
            x=x,
            y=y,
            sweep=sweep,
            coords=coords,
            plane=plane,
            vmin=vmin,
            vmax=vmax,
            shared_clim=shared_clim,
            cmap=cmap,
            equal_aspect=equal_aspect,
            title=title,
            symmetric=symmetric,
            robust=robust,
            levels=levels,
            fill=fill,
            overlays=overlays,
            xlabel=xlabel,
            ylabel=ylabel,
            colorbar_label=colorbar_label,
            **selection,
        ).viewer()

    @with_backend
    def animation(
        self,
        *,
        x: str | None = None,
        y: str | None = None,
        sweep: str = "t",
        coords: Coordinates = "logical",
        plane: Plane = "XY",
        vmin=None,
        vmax=None,
        shared_clim: bool = True,
        cmap: str | None = None,
        equal_aspect: bool | None = None,
        title: str | None = None,
        symmetric: bool = False,
        robust: bool = False,
        levels=None,
        fill: bool = True,
        overlays: dict | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        colorbar_label: str | None = None,
        interval: int = 100,
        step: int = 1,
        max_frames: int | None = None,
        alongside=None,
        backend: Backend | None = None,
        **selection,
    ):
        """Animate the sweep; keep a reference to the returned Matplotlib animation.

        The same as ``plot.view(...).animation(...)``; see :meth:`view` for the shared options.

        Parameters
        ----------
        interval : int, optional
            The delay between frames, in milliseconds. Default: 100.
        step : int, optional
            Show every ``step``-th element of the sweep. Default: 1.
        max_frames : int, optional
            Keep at most this many frames, evenly spaced over those ``step`` leaves (the first and
            last included), e.g. to keep a Plotly animation small. Default: all.
        alongside : list of xarray.DataArray, optional
            Further arrays with the same dimensions (e.g. the density next to the vorticity),
            animated side by side in sync, each with its own color limits and the same selection
            and options.
        backend : {"matplotlib", "plotly"}, optional
            Draw with Matplotlib, or as an interactive Plotly figure with a slider (in
            ``result.fig``; needs plotly, see :mod:`plasma_plots.plotly_backend`). Default: the
            one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        matplotlib.animation.FuncAnimation or PlotResult
            The animation; with ``backend="plotly"`` a result whose Plotly figure has a slider
            and Play/Pause buttons.

        See Also
        --------
        ArrayPlots.view : The configured view this method draws, and its options.
        plasma_plots.plotting.animate_slices : The function that animates one array.
        plasma_plots.plotting.animate_fields : The function that animates several side by side.

        Examples
        --------
        >>> n.plasma.plot.animation(
        ...     coords="physical", plane="XY", eta3=0, levels=[0.2]
        ... )
        >>> vorticity.plasma.plot.animation(alongside=[density], eta3=0)
        """
        return self.view(
            x=x,
            y=y,
            sweep=sweep,
            coords=coords,
            plane=plane,
            vmin=vmin,
            vmax=vmax,
            shared_clim=shared_clim,
            cmap=cmap,
            equal_aspect=equal_aspect,
            title=title,
            symmetric=symmetric,
            robust=robust,
            levels=levels,
            fill=fill,
            overlays=overlays,
            xlabel=xlabel,
            ylabel=ylabel,
            colorbar_label=colorbar_label,
            **selection,
        ).animation(
            interval=interval, step=step, max_frames=max_frames, alongside=alongside
        )

    @with_backend
    def zoom(
        self,
        point,
        factor: float,
        *,
        frames: int = 60,
        interval: int = 100,
        x: str | None = None,
        y: str | None = None,
        coords: Coordinates = "logical",
        plane: Plane = "XY",
        vmin=None,
        vmax=None,
        cmap: str | None = None,
        equal_aspect: bool | None = None,
        title: str | None = None,
        symmetric: bool = False,
        robust: bool = False,
        levels=None,
        fill: bool = True,
        overlays: dict | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        colorbar_label: str | None = None,
        backend: Backend | None = None,
        **selection,
    ):
        """Zoom into a point of one slice, by the same factor from each frame to the next.

        See :meth:`view` for the options that are not listed here.

        Parameters
        ----------
        x, y : str, optional
            The dimensions along the axes (logical coordinates). Default: the two remaining
            dimensions.
        coords : {"logical", "physical"}, optional
            Draw over the logical coordinates, or over the mapped physical coordinates.
            Default: ``"logical"``.
        plane : {"XY", "XZ", "YZ", "RZ", "X1X2"}, optional
            The physical plane, with ``coords="physical"``. Default: ``"XY"``.
        point : tuple of float
            The point ``(x, y)`` to zoom into, in the coordinates drawn. It keeps its place in
            the picture.
        factor : float
            The magnification of the last frame.
        frames : int, optional
            The number of frames. Default: 60.
        interval : int, optional
            The delay between frames, in milliseconds. Default: 100.
        **selection
            Every other dimension: an integer is a position, a float the nearest coordinate
            value.
        backend : {"matplotlib", "plotly"}, optional
            Draw with Matplotlib, or as an interactive Plotly figure with a slider (in
            ``result.fig``; needs plotly, see :mod:`plasma_plots.plotly_backend`). Default: the
            one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        matplotlib.animation.FuncAnimation or PlotResult
            The animation; with ``backend="plotly"`` a result whose Plotly figure has a slider
            and Play/Pause buttons and holds the fields once, not once per frame.

        See Also
        --------
        plasma_plots.plotting.animate_zoom : The function behind this method.
        ArrayPlots.animation : The slice over a sweep.

        Examples
        --------
        >>> phi.plasma.plot.zoom((0.3, 0.5), 100, x="x", y="y", t=-1)
        >>> coarse.plasma.plot.zoom((0.3, 0.5), 100, overlays={"layers": [fine]})
        """
        from .plotting import _select, animate_zoom

        view = self._view(x, y, "t", coords, plane, selection)
        return animate_zoom(
            _select(self._array, view),
            point,
            factor,
            frames=frames,
            interval=interval,
            view=self._view(x, y, "t", coords, plane, {}),
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            equal_aspect=equal_aspect,
            title=title,
            symmetric=symmetric,
            robust=robust,
            levels=levels,
            fill=fill,
            overlays=overlays,
            xlabel=xlabel,
            ylabel=ylabel,
            colorbar_label=colorbar_label,
        )

    def frames(
        self,
        directory,
        *,
        x: str | None = None,
        y: str | None = None,
        sweep: str = "t",
        coords: Coordinates = "logical",
        plane: Plane = "XY",
        vmin=None,
        vmax=None,
        shared_clim: bool = True,
        cmap: str | None = None,
        equal_aspect: bool | None = None,
        title: str | None = None,
        symmetric: bool = False,
        robust: bool = False,
        levels=None,
        fill: bool = True,
        overlays: dict | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        colorbar_label: str | None = None,
        step: int = 1,
        prefix: str = "frame",
        dpi: int = 110,
        **selection,
    ):
        """Export the sweep as PNG frames.

        Equivalent to ``plot.view(...).save_frames(directory)``; see :meth:`view` for the shared
        options.

        Parameters
        ----------
        directory : str or pathlib.Path
            The directory to write into; created if needed.
        step : int, optional
            Export every ``step``-th element of the sweep. Default: 1.
        prefix : str, optional
            The file names are ``<prefix>_0000.png``, ``<prefix>_0001.png``, ... Default:
            ``"frame"``.
        dpi : int, optional
            The resolution of the images. Default: 110.

        Returns
        -------
        list of str
            The paths of the written files.

        See Also
        --------
        ArrayPlots.view : The configured view this method draws, and its options.
        plasma_plots.plotting.save_frames : The function that writes the frames.

        Examples
        --------
        >>> phi.plasma.plot.frames("frames", x="eta1", y="eta2", eta3=0, step=5)
        """
        return self.view(
            x=x,
            y=y,
            sweep=sweep,
            coords=coords,
            plane=plane,
            vmin=vmin,
            vmax=vmax,
            shared_clim=shared_clim,
            cmap=cmap,
            equal_aspect=equal_aspect,
            title=title,
            symmetric=symmetric,
            robust=robust,
            levels=levels,
            fill=fill,
            overlays=overlays,
            xlabel=xlabel,
            ylabel=ylabel,
            colorbar_label=colorbar_label,
            **selection,
        ).save_frames(directory, step=step, prefix=prefix, dpi=dpi)

    @with_backend
    def trajectories(
        self,
        *,
        max_markers: int = 200,
        show_paths: bool | None = None,
        simplify: float | None = None,
        ax=None,
        backend: Backend | None = None,
    ):
        """Plot the three-dimensional paths of saved markers, for an orbit product.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the 3-D axes and the drawn artists.

        See Also
        --------
        plasma_plots.plotting.plot_marker_trajectories : The function behind this method.
        ArrayData.trajectories : The plotted markers, without plotting them.
        DatasetPlots.trajectories : The same for an orbits Dataset.
        """
        from .plotting import plot_marker_trajectories

        return plot_marker_trajectories(
            self._array,
            ax=ax,
            max_markers=max_markers,
            show_paths=show_paths,
            simplify=simplify,
        )

    @with_backend
    def poincare(
        self,
        *,
        seeds=8,
        turns: float | None = None,
        section: float | None = None,
        coords: str = "physical",
        color_by: str | None = "line",
        islands: bool = False,
        boundary: xr.DataArray | None = None,
        ax=None,
        backend: Backend | None = None,
        **selection,
    ):
        """Trace field lines of this vector field and plot their Poincaré section.

        A convenience for :meth:`ArrayAnalysis.field_lines` followed by
        :meth:`DatasetPlots.poincare`; keep the traced lines (``result.data["lines"]``) to
        plot them again, cut another plane or sample a field along them.

        Parameters
        ----------
        seeds : int, dict, array_like or xarray.Dataset, optional
            Where the lines start; see
            :func:`plasma_plots.fieldlines.trace_field_lines`. Default: 8 along the radius.
        turns : float, optional
            How many toroidal transits to trace. Default: 20.
        section : float, optional
            The toroidal logical coordinate of the plane. Default: the first grid value.
        islands : bool, optional
            Label the island chains with their ``n/m`` and widths. Default: False.
        **selection
            The other dimensions, e.g. ``t=-1``: an integer is a position, a float the nearest
            coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the scatters; ``data["lines"]`` holds the traced lines,
            ``data["section"]`` the punctures.

        See Also
        --------
        plasma_plots.fieldline_plots.plot_poincare : The function behind this method.
        ArrayAnalysis.field_lines : The traced lines, to keep.
        ArrayData.poincare : The punctures, without plotting them.

        Examples
        --------
        >>> B.plasma.plot.poincare(seeds=12, turns=100, t=-1)
        >>> B.plasma.plot.poincare(color_by="classification", islands=True, t=-1)
        """
        from .fieldline_plots import plot_poincare
        from .fieldlines import trace_field_lines
        from .plotting import _select

        view = self._view(None, None, "t", "logical", "XY", selection)
        lines = trace_field_lines(
            _select(self._array, view), seeds=seeds, turns=turns, section=section
        )
        result = plot_poincare(
            lines,
            coords=coords,
            color_by=color_by,
            islands_=islands,
            boundary=boundary,
            ax=ax,
        )
        result.data["lines"] = lines
        return result

    @with_backend
    def surface_map(
        self,
        *,
        x: str | None = None,
        y: str | None = None,
        iota=None,
        lines: xr.Dataset | None = None,
        count: int = 6,
        start: float = 0.0,
        turns: float | None = 2.0,
        line_color: str = "w",
        ax=None,
        backend: Backend | None = None,
        **options,
    ):
        """Plot this quantity on one flux surface, unfolded over the angles, with field lines.

        Select the surface and the time by keyword, e.g. ``rho=0.5`` or ``eta1=0.5, t=-1``.
        Field lines are straight lines of slope ι in straight-field-line angles (Boozer, PEST),
        or traced lines (:meth:`ArrayAnalysis.field_lines`) on any grid.

        Parameters
        ----------
        **options
            The remaining dimensions to select (an integer is a position, a float the nearest
            value), and the options of :func:`plasma_plots.plotting.plot_slice` (``cmap``,
            ``levels``, ``overlays``, ...).
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes, the mesh and the lines; ``data["iota"]`` holds the ι drawn.

        See Also
        --------
        plasma_plots.fieldline_plots.plot_surface_map : The function behind this method.
        ArrayPlots.slice : The surface without field lines.

        Examples
        --------
        >>> boozer.mod_B.plasma.plot.surface_map(rho=0.5, iota=boozer.iota, count=8)
        >>> phi.plasma.plot.surface_map(eta1=0.5, t=-1, lines=lines)
        """
        from .fieldline_plots import plot_surface_map
        from .plotting import _select

        selection = {k: options.pop(k) for k in list(options) if k in self._array.dims}
        view = self._view(None, None, "t", "logical", "XY", selection)
        return plot_surface_map(
            _select(self._array, view),
            x=x,
            y=y,
            iota=iota,
            lines=lines,
            count=count,
            start=start,
            turns=turns,
            line_color=line_color,
            ax=ax,
            **options,
        )

    @with_backend
    def along_field_lines(
        self,
        lines: xr.Dataset,
        *,
        k_parallel: bool = False,
        method: str = "fft",
        max_lines: int = 12,
        ax=None,
        title: str | None = None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot this scalar field along traced field lines, one curve per line.

        Parameters
        ----------
        lines : xarray.Dataset
            The lines of :meth:`ArrayAnalysis.field_lines`.
        **selection
            The other dimensions, e.g. ``t=-1``: an integer is a position, a float the nearest
            coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the lines; with ``k_parallel``, ``data["k_parallel"]``.

        See Also
        --------
        plasma_plots.fieldline_plots.plot_along_field_lines : The function behind this method.
        ArrayAnalysis.sample_along : The samples, without plotting them.
        ArrayAnalysis.parallel_wavenumber : The parallel wavenumber alone.

        Examples
        --------
        >>> phi.plasma.plot.along_field_lines(lines, k_parallel=True, t=-1)
        """
        from .fieldline_plots import plot_along_field_lines
        from .fieldlines import sample_along
        from .plotting import _select

        view = self._view(None, None, "t", "logical", "XY", selection)
        samples = sample_along(_select(self._array, view), lines)
        return plot_along_field_lines(
            samples,
            k_parallel=k_parallel,
            method=method,
            max_lines=max_lines,
            ax=ax,
            title=title,
        )

    @with_backend
    def critical_points(
        self,
        *,
        x: str | None = None,
        y: str | None = None,
        coords: Coordinates = "logical",
        plane: Plane = "XY",
        levels=14,
        cmap=None,
        label_values: bool = False,
        ax=None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot the contours of this flux function with its O-points and X-points.

        Parameters
        ----------
        x : str, optional
            The dimension along the horizontal axis. Default: the first of the plane.
        y : str, optional
            The dimension along the vertical axis. Default: the second of the plane.
        coords : {"logical", "physical"}, optional
            Logical coordinates, or the physical ``plane``. Default: ``"logical"``.
        plane : {"XY", "XZ", "YZ", "RZ"}, optional
            The physical plane. Default: ``"XY"``.
        **selection
            The other dimensions, e.g. ``t=-1``: an integer is a position, a float the nearest
            coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes, the mesh, the contours and the scatters; ``data["points"]``
            holds the points.

        See Also
        --------
        plasma_plots.plotting.plot_critical_points : The function behind this method.
        ArrayAnalysis.critical_points : The points alone.
        ArrayAnalysis.reconnected_flux : The flux between them over time.

        Examples
        --------
        >>> A = B.plasma.analysis.flux_function()
        >>> A.plasma.plot.critical_points(t=-1, eta3=0)
        >>> A.plasma.plot.critical_points(coords="physical", t=-1, eta3=0)
        """
        from .plotting import plot_critical_points

        view = self._view(x, y, "t", coords, plane, selection)
        return plot_critical_points(
            self._array,
            view=view,
            ax=ax,
            levels=levels,
            cmap=cmap,
            label_values=label_values,
        )

    @with_backend
    def boozer_spectrum(
        self,
        *,
        top: int = 8,
        helicity=None,
        log: bool = True,
        angles: str = "boozer",
        x_of=None,
        xlabel: str | None = None,
        title: str | None = None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot the strongest Boozer harmonics of this ``|B|`` over the radius, and the quasi-symmetry error.

        Parameters
        ----------
        **selection
            Other dimensions to select first: an integer is a position, a float the nearest
            coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the lines; ``data`` holds the ``amplitudes`` and the
            ``error``.

        See Also
        --------
        plasma_plots.spectral_plots.plot_boozer_spectrum : The function behind this method.
        ArrayAnalysis.boozer_spectrum : The harmonics alone.
        ArrayAnalysis.quasisymmetry_error : The error alone.

        Examples
        --------
        >>> boozer.mod_B.plasma.plot.boozer_spectrum(top=8, helicity="QA")
        """
        from .plotting import _select
        from .spectral_plots import plot_boozer_spectrum

        view = self._view(None, None, "t", "logical", "XY", selection)
        return plot_boozer_spectrum(
            _select(self._array, view),
            top=top,
            helicity=helicity,
            log=log,
            angles=angles,
            x_of=x_of,
            xlabel=xlabel,
            title=title,
        )

    @with_backend
    def scan(
        self,
        *,
        x: str | None = None,
        error=None,
        samples: str | None = None,
        band: bool = False,
        ax=None,
        label: str | None = None,
        color=None,
        reference=None,
        logx: bool = False,
        logy: bool = False,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot this quantity over a scanned parameter, with error bars or a shaded band.

        Parameters
        ----------
        **selection
            The dimensions other than ``x`` and ``samples``: an integer is a position, a float
            the nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes, the drawn artists and ``data["scan"]``.

        See Also
        --------
        plasma_plots.charts.plot_scan : The function behind this method.
        ArrayData.scan : The values and errors, without plotting them.

        Examples
        --------
        >>> divergence.plasma.plot.scan(samples="seed", band=True)
        >>> rate.plasma.plot.scan(error=rate_error, reference=theory, logx=True)
        """
        from .charts import plot_scan
        from .plotting import _select

        view = self._view(None, None, "t", "logical", "XY", selection)
        return plot_scan(
            _select(self._array, view),
            x=x,
            error=error,
            samples=samples,
            band=band,
            ax=ax,
            label=label,
            color=color,
            reference=reference,
            logx=logx,
            logy=logy,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
        )

    @with_backend
    def breakdown(
        self,
        *,
        dim: str | None = None,
        ax=None,
        sort: bool = False,
        total: bool = False,
        annotate: bool = True,
        scale: float = 1.0,
        color=None,
        title: str | None = None,
        xlabel: str | None = None,
        backend: Backend | None = None,
        **selection,
    ):
        """Draw this array's values over a category dimension as horizontal bars.

        Parameters
        ----------
        **selection
            The dimensions other than the categories: an integer is a position, a float the
            nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes, the bars and ``data["values"]``.

        See Also
        --------
        plasma_plots.charts.plot_breakdown : The function behind this method.
        ArrayData.breakdown : The parts, without plotting them.

        Examples
        --------
        >>> power.plasma.plot.breakdown(
        ...     sort=True, total=True, scale=1e-6, xlabel="P (MW)"
        ... )
        """
        from .charts import plot_breakdown
        from .plotting import _select

        view = self._view(None, None, "t", "logical", "XY", selection)
        return plot_breakdown(
            _select(self._array, view),
            dim=dim,
            ax=ax,
            sort=sort,
            total=total,
            annotate=annotate,
            scale=scale,
            color=color,
            title=title,
            xlabel=xlabel,
        )

    @with_backend
    def twin(
        self,
        right: xr.DataArray,
        *,
        ax=None,
        step: Literal["pre", "mid", "post"] | None = None,
        logy=(False, False),
        colors=("C0", "C3"),
        title: str | None = None,
        xlabel: str | None = None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot this profile and another over the same coordinate, with a value axis each.

        Parameters
        ----------
        right : xarray.DataArray
            The profile on the right axis; ``selection`` applies to it too, for the dimensions
            it has.
        **selection
            The dimensions other than the profiles' coordinate: an integer is a position, a
            float the nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the two axes and the two lines.

        See Also
        --------
        plasma_plots.charts.plot_twin : The function behind this method.

        Examples
        --------
        >>> n.plasma.plot.twin(T, t=-1)
        """
        from .charts import plot_twin
        from .plotting import _select

        view = self._view(None, None, "t", "logical", "XY", selection)
        other = right.plasma.plot._view(
            None,
            None,
            "t",
            "logical",
            "XY",
            {k: v for k, v in selection.items() if k in right.dims},
        )
        return plot_twin(
            _select(self._array, view),
            _select(right, other),
            ax=ax,
            step=step,
            logy=logy,
            colors=colors,
            title=title,
            xlabel=xlabel,
        )

    @with_backend
    def stacked(
        self,
        *others,
        sharex: bool = True,
        height_ratios=None,
        step: Literal["pre", "mid", "post"] | None = None,
        logy: bool = False,
        title: str | None = None,
        figsize=None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot this profile and others in panels stacked over a shared horizontal axis.

        Parameters
        ----------
        *others
            Further rows: 1-D arrays, or lists or dicts of them drawn together in a row;
            ``selection`` applies to every array for the dimensions it has.
        **selection
            The dimensions other than the profiles' coordinate: an integer is a position, a
            float the nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the array of axes and the drawn lines.

        See Also
        --------
        plasma_plots.charts.plot_stacked : The function behind this method.

        Examples
        --------
        >>> n.plasma.plot.stacked({"T_e": Te, "T_i": Ti}, phi, t=-1)
        """
        from .charts import plot_stacked
        from .plotting import _select

        def selected(array):
            view = array.plasma.plot._view(
                None,
                None,
                "t",
                "logical",
                "XY",
                {k: v for k, v in selection.items() if k in array.dims},
            )
            return _select(array, view)

        def row(item):
            if isinstance(item, dict):
                return {label: selected(array) for label, array in item.items()}
            if isinstance(item, (list, tuple)):
                return [selected(array) for array in item]
            return selected(item)

        return plot_stacked(
            [row(self._array), *(row(item) for item in others)],
            sharex=sharex,
            height_ratios=height_ratios,
            step=step,
            logy=logy,
            title=title,
            figsize=figsize,
        )

    @with_backend
    def cross_sections(
        self,
        *,
        ax=None,
        reference=None,
        markers: bool = True,
        logx: bool = True,
        logy: bool = True,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot these cross sections (or rate coefficients) over energy on log-log axes.

        Parameters
        ----------
        **selection
            Dimensions to select first, leaving the energy (and optionally a process dimension):
            an integer is a position, a float the nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn lines.

        See Also
        --------
        plasma_plots.charts.plot_cross_sections : The function behind this method.

        Examples
        --------
        >>> sigma.plasma.plot.cross_sections(reference={"fit": fit})
        """
        from .charts import plot_cross_sections
        from .plotting import _select

        view = self._view(None, None, "t", "logical", "XY", selection)
        return plot_cross_sections(
            _select(self._array, view),
            ax=ax,
            reference=reference,
            markers=markers,
            logx=logx,
            logy=logy,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
        )

    @with_backend
    def matrix(
        self,
        *,
        kind: Literal["pattern", "values"] = "pattern",
        ax=None,
        markersize: float | None = None,
        cmap=None,
        rank_boundaries=None,
        title: str | None = None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot this two-dimensional array as a matrix: its non-zero pattern or its values.

        Parameters
        ----------
        **selection
            Dimensions to select first, leaving two: an integer is a position, a float the
            nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes, the drawn artists, ``data["shape"]`` and ``data["nnz"]``.

        See Also
        --------
        plasma_plots.charts.plot_matrix : The function behind this method.

        Examples
        --------
        >>> jacobian.plasma.plot.matrix(kind="values")
        """
        from .charts import plot_matrix
        from .plotting import _select

        view = self._view(None, None, "t", "logical", "XY", selection)
        return plot_matrix(
            _select(self._array, view).values,
            kind=kind,
            ax=ax,
            markersize=markersize,
            cmap=cmap,
            rank_boundaries=rank_boundaries,
            title=title,
        )

    @with_backend
    def child_langmuir(
        self,
        *others,
        gap=None,
        voltage=None,
        mass=None,
        charge=None,
        initial_velocity: float = 0.0,
        show_error: bool = True,
        logx: bool = False,
        logy: bool = False,
        title: str | None = None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot this current density against the Child–Langmuir law of a planar diode.

        Parameters
        ----------
        *others
            Further measured current densities over the same parameter, e.g. of other codes,
            labeled by their ``name`` or ``label``.
        **selection
            Dimensions to select first, leaving the voltage or the gap: an integer is a
            position, a float the nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            As :func:`plasma_plots.plotting.plot_measured_vs_theory`.

        See Also
        --------
        plasma_plots.charts.plot_child_langmuir : The function behind this method.

        Examples
        --------
        >>> J.plasma.plot.child_langmuir(J_other_code, gap=0.01, mass=1.67e-27)
        """
        from .charts import _label, plot_child_langmuir
        from .plotting import _select

        view = self._view(None, None, "t", "logical", "XY", selection)
        arrays = [_select(self._array, view), *others]
        measured = (
            arrays[0]
            if len(arrays) == 1
            else {
                _label(array) or f"run {i + 1}": array for i, array in enumerate(arrays)
            }
        )
        return plot_child_langmuir(
            measured,
            gap=gap,
            voltage=voltage,
            mass=mass,
            charge=charge,
            initial_velocity=initial_velocity,
            show_error=show_error,
            logx=logx,
            logy=logy,
            title=title,
        )

    @with_backend
    def energy_distribution(
        self,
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
        backend: Backend | None = None,
        **selection,
    ):
        """Plot this energy distribution as EEPF or EEDF, with Maxwellian or Druyvesteyn fits.

        Parameters
        ----------
        **selection
            Dimensions to select first, leaving the energy and at most one other (drawn as one
            line each): an integer is a position, a float the nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            As :func:`plasma_plots.distributions.plot_energy_distribution`: the fits in
            ``fit_results``.

        See Also
        --------
        plasma_plots.distributions.plot_energy_distribution : The function behind this method.
        ArrayAnalysis.fit_energy_distribution : One fit, without plotting it.
        ArrayAnalysis.energy_moments : Density, mean energy and effective temperature.

        Examples
        --------
        >>> eedf.plasma.plot.energy_distribution(fit=("maxwellian", "druyvesteyn"))
        >>> eedf.plasma.plot.energy_distribution(window=(1.0, 20.0), t=-1)
        """
        from .distributions import plot_energy_distribution

        return plot_energy_distribution(
            self._time_selection(selection),
            dim=dim,
            kind=kind,
            show=show,
            fit=fit,
            window=window,
            normalize=normalize,
            logy=logy,
            xlabel=xlabel,
            ax=ax,
            title=title,
        )

    @with_backend
    def load_balance(
        self,
        *,
        rank: str = "rank",
        show_ranks: bool | None = None,
        title: str | None = None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot how this quantity is spread over MPI ranks: over time, or per rank.

        Parameters
        ----------
        **selection
            Dimensions to select first, leaving ``rank`` and optionally ``t``: an integer is a
            position (``t=-1`` for bars of the last step), a float the nearest coordinate value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            As :func:`plasma_plots.balance.plot_load_balance`.

        See Also
        --------
        plasma_plots.balance.plot_load_balance : The function behind this method.
        ArrayAnalysis.load_imbalance : The numbers.

        Examples
        --------
        >>> particles.plasma.plot.load_balance()
        >>> step_time.plasma.plot.load_balance(t=-1)
        """
        from .balance import plot_load_balance

        return plot_load_balance(
            self._time_selection(selection),
            rank=rank,
            show_ranks=show_ranks,
            title=title,
        )


class ArrayData(_ArrayAccessor):
    """The data behind each plot in :class:`ArrayPlots`, without rendering it.

    Every method here mirrors one on ``array.plasma.plot`` and returns the plain, already
    selected ``xarray`` object (or a small tuple/dict of them) that method would have drawn —
    useful to hand to a different plotting library (Plotly, bokeh, ...), or to inspect directly.

    Examples
    --------
    >>> phi.plasma.data.slice(x="eta1", y="eta2", t=-1)
    >>> n.plasma.data.lineout(x="eta1", t=-1, eta2=0.3, eta3=0)
    """

    def lineout(self, *, x: str | None = None, **selection) -> xr.DataArray:
        """Return the 1-D profile :meth:`ArrayPlots.lineout` would plot.

        Parameters
        ----------
        x : str, optional
            The dimension to keep: checked to be the only one left after ``selection``.
            Default: whichever it is.
        **selection
            The other dimensions: an integer is a position (``t=-1`` the last), a float the
            nearest coordinate value.

        Returns
        -------
        xarray.DataArray
            The selected profile, over ``x`` only.

        Raises
        ------
        ValueError
            If more or fewer than one dimension remains, or ``x`` is not the remaining one.

        See Also
        --------
        plasma_plots.plotting.prepare_lineout : The check behind this method.
        ArrayPlots.lineout : The plot of this profile.

        Examples
        --------
        >>> n.plasma.data.lineout(x="eta1", t=-1, eta2=0.3, eta3=0)
        """
        from .plotting import _select, prepare_lineout

        view = self._view(None, None, "t", "logical", "XY", selection)
        return prepare_lineout(_select(self._array, view), x=x)

    def vector(
        self,
        *,
        x: str,
        y: str,
        components: tuple[int, int] = (0, 1),
        stride: int = 1,
        coordinates: Coordinates = "logical",
        **selection,
    ) -> xr.DataArray:
        """Return the selected, strided vector field :meth:`ArrayPlots.vector` would plot.

        Returns
        -------
        xarray.DataArray
            The two selected components over ``x`` and ``y``, every ``stride``-th point.

        See Also
        --------
        ArrayPlots.vector : The plot of these components.
        plasma_plots.plotting.prepare_vector : The function that prepares them.
        """
        from .plotting import _select, prepare_vector

        view = self._view(None, None, "t", coordinates, "XY", selection)
        return prepare_vector(
            _select(self._array, view), x=x, y=y, components=components, stride=stride
        )

    def volume_slices(
        self, *, indices: dict[str, int] | None = None, **selection
    ) -> dict[str, xr.DataArray]:
        """Return the three orthogonal planes :meth:`ArrayPlots.volume_slices` would plot.

        Returns
        -------
        dict of str to xarray.DataArray
            The three planes.

        See Also
        --------
        ArrayPlots.volume_slices : The plot of these planes.
        plasma_plots.plotting.prepare_volume_slices : The function that prepares them.
        """
        from .plotting import _select, prepare_volume_slices

        view = self._view(None, None, "t", "logical", "XY", selection)
        return prepare_volume_slices(_select(self._array, view), indices=indices)

    def grid(self, *, name: str | None = None, **selection):
        """Return this field as a ``pyvista.StructuredGrid`` on its physical points.

        Every dimension but ``eta1``, ``eta2``, ``eta3`` (and ``component``) is selected first.
        This is the data behind every 3-D view, ready for any PyVista filter.

        Parameters
        ----------
        **selection
            Every dimension but ``eta1``, ``eta2``, ``eta3`` and ``component``, e.g. ``t=-1``:
            an integer is a position, a float the nearest coordinate value.

        Returns
        -------
        pyvista.StructuredGrid
            The grid, with the field as its point data.

        See Also
        --------
        plasma_plots.pyvista_plots.structured_grid : The function behind this method.
        ArrayData.to_vtk : Write the grid to files instead.

        Examples
        --------
        >>> grid = phi.plasma.data.grid(t=-1)
        """
        from .plotting import _select
        from .pyvista_plots import structured_grid

        view = self._view(None, None, "t", "logical", "XY", selection)
        return structured_grid(_select(self._array, view), name=name)

    def to_vtk(self, path, *, name: str | None = None, **selection) -> list[str]:
        """Write this field to VTK structured-grid files for ParaView.

        One ``.vts`` per time and a ``.pvd`` collection, or a single ``.vts`` without ``t``.
        Select other dimensions first.

        Parameters
        ----------
        **selection
            Every dimension but ``t``, ``eta1``, ``eta2``, ``eta3`` and ``component``: an
            integer is a position, a float the nearest coordinate value. ``t`` is kept unless
            selected too.

        Returns
        -------
        list of str
            The paths of the written files.

        See Also
        --------
        plasma_plots.pyvista_plots.save_vtk : The function behind this method.
        ArrayData.grid : One time as a PyVista grid, in memory.

        Examples
        --------
        >>> field.plasma.data.to_vtk("frames")
        """
        from .plotting import _select
        from .pyvista_plots import save_vtk

        view = self._view(None, None, "t", "logical", "XY", selection)
        return save_vtk(_select(self._array, view, keep_sweep=True), path, name=name)

    def slices_3d(self, *, cuts: dict | None = None, **selection) -> list[xr.DataArray]:
        """Return the logical cuts :meth:`ArrayPlots.slices_3d` would draw.

        Returns
        -------
        list of xarray.DataArray
            One array per cut.

        See Also
        --------
        ArrayPlots.slices_3d : The drawing of these cuts.
        plasma_plots.pyvista_plots.prepare_slices_3d : The function that prepares them.
        """
        from .plotting import _select
        from .pyvista_plots import prepare_slices_3d

        view = self._view(None, None, "t", "logical", "XY", selection)
        return prepare_slices_3d(_select(self._array, view), cuts=cuts)

    def compare(
        self,
        other: xr.DataArray,
        *,
        mode: Literal["difference", "ratio"] = "difference",
    ) -> xr.DataArray:
        """Return the aligned difference or ratio :meth:`ArrayPlots.compare` would plot.

        Returns
        -------
        xarray.DataArray
            This array minus ``other``, or divided by it, after alignment.

        See Also
        --------
        ArrayPlots.compare : The plot of this difference or ratio.
        plasma_plots.plotting.prepare_compare : The function that computes it.

        Examples
        --------
        >>> field.plasma.data.compare(reference_field, mode="ratio")
        """
        from .plotting import prepare_compare

        return prepare_compare(self._array, other, mode=mode)

    def view(
        self,
        *,
        x: str | None = None,
        y: str | None = None,
        sweep: str = "t",
        coords: Coordinates = "logical",
        plane: Plane = "XY",
        **selection,
    ) -> xr.DataArray:
        """Return every remaining dimension of this array, sweep included.

        This data is shared by :meth:`ArrayPlots.panels`, ``.viewer()``, ``.animation()`` and
        ``.frames()``, which each render one frame of exactly this data at a time.

        Returns
        -------
        xarray.DataArray
            The selection ordered ``(sweep, x, y)``. With ``coords="physical"`` the periodic seam
            of a cell-centered grid is closed, as in every drawn frame (one more point along a
            periodic angle).

        Raises
        ------
        ValueError
            If other dimensions than ``sweep``, ``x`` and ``y`` remain, or the physical
            coordinates are missing.

        See Also
        --------
        ArrayPlots.view : The configured view of this data, and its options.

        Examples
        --------
        >>> n.plasma.data.view(coords="physical", plane="XY", eta3=0)
        """
        from .plotting import prepare_view

        view = self._view(x, y, sweep, coords, plane, selection)
        return prepare_view(self._array, view)

    def slice(
        self,
        *,
        x: str | None = None,
        y: str | None = None,
        sweep: str = "t",
        coords: Coordinates = "logical",
        plane: Plane = "XY",
        **selection,
    ) -> xr.DataArray:
        """Return the single 2-D slice :meth:`ArrayPlots.slice` would plot.

        Returns
        -------
        xarray.DataArray
            The selected slice.

        See Also
        --------
        ArrayPlots.slice : The plot of this slice.

        Examples
        --------
        >>> phi.plasma.data.slice(x="eta1", y="eta2", t=-1)
        >>> n.plasma.data.slice(coords="physical", plane="XY", t=-1, eta3=0)
        """
        from .plotting import _slice_data

        view = self._view(x, y, sweep, coords, plane, selection)
        selected, _grids = _slice_data(self._array, view)
        return selected

    def ring(
        self,
        *,
        radial: str | None = None,
        azimuthal: str | None = None,
        **selection,
    ) -> xr.DataArray:
        """Return the 2-D polar field :meth:`ArrayPlots.ring` would plot.

        Parameters
        ----------
        radial : str, optional
            The radial dimension. Default: the first remaining dimension.
        azimuthal : str, optional
            The azimuthal dimension. Default: the second remaining dimension.
        **selection
            Dimensions to select first: an integer is a position (``t=-1`` the last), a float
            the nearest coordinate value.

        Returns
        -------
        xarray.DataArray
            The selected field over ``(radial, azimuthal)``.

        Raises
        ------
        ValueError
            If more than two dimensions remain or the named dimensions do not match.

        See Also
        --------
        ArrayPlots.ring : The plot of this field.

        Examples
        --------
        >>> field.plasma.data.ring(t=-1)
        """
        from .plotting import _select

        view = self._view(radial, azimuthal, "t", "logical", "XY", selection)
        selected = _select(self._array, view)
        if radial is None and azimuthal is None:
            if selected.ndim != 2:
                raise ValueError(
                    f"ring needs a two-dimensional array; got dimensions {selected.dims}"
                )
            return selected
        if radial is None or azimuthal is None:
            raise ValueError("give both radial and azimuthal, or neither")
        if set(selected.dims) != {radial, azimuthal}:
            raise ValueError(
                f"ring needs exactly {radial!r} and {azimuthal!r}; got {selected.dims}"
            )
        return selected.transpose(radial, azimuthal)

    def dispersion(
        self, *, dim: str | None = None, detrend: bool = True
    ) -> xr.DataArray:
        """Return the space-time power spectrum :meth:`ArrayPlots.dispersion` would plot.

        The same as :meth:`ArrayAnalysis.dispersion`; included here too for parity with every
        other plot.

        Returns
        -------
        xarray.DataArray
            The power over angular frequency ``omega`` and wavenumber.

        See Also
        --------
        plasma_plots.analysis.power_spectrum : The function behind this method.
        ArrayPlots.dispersion : The plot of this spectrum.
        ArrayAnalysis.dispersion : The same spectrum.

        Examples
        --------
        >>> field.plasma.data.dispersion(dim="eta1")
        """
        from .analysis import power_spectrum

        return power_spectrum(self._array, dim=dim, detrend=detrend)

    def overlay_orbits(
        self, orbits: xr.Dataset, *, x: str, y: str, max_markers: int = 200, **selection
    ) -> tuple[xr.DataArray, xr.Dataset]:
        """Return the field slice and marker subset :meth:`ArrayPlots.overlay_orbits` would plot.

        Returns
        -------
        tuple of (xarray.DataArray, xarray.Dataset)
            The field slice, and the orbits of the first ``max_markers`` markers.

        Raises
        ------
        ValueError
            If ``orbits`` has no variables named ``x`` and ``y``, or no ``marker`` dimension.

        See Also
        --------
        ArrayPlots.overlay_orbits : The plot of this slice and these orbits.

        Examples
        --------
        >>> field, paths = field.plasma.data.overlay_orbits(
        ...     orbits, x="eta1", y="eta2", t=-1
        ... )
        """
        from .plotting import prepare_orbits

        field = self.slice(x=x, y=y, **selection)
        return field, prepare_orbits(orbits, max_markers=max_markers, required=(x, y))

    def trajectories(self, *, max_markers: int = 200) -> xr.Dataset:
        """Return the marker-position subset :meth:`ArrayPlots.trajectories` would plot.

        Returns
        -------
        xarray.Dataset
            The orbits of the first ``max_markers`` markers.

        Raises
        ------
        ValueError
            If the orbits lack ``x``, ``y`` or ``z``, or a ``marker`` dimension.

        See Also
        --------
        ArrayPlots.trajectories : The plot of these markers.
        """
        from .plotting import prepare_orbits

        return prepare_orbits(
            self._array, max_markers=max_markers, required=("x", "y", "z")
        )

    def timeseries(self, *others) -> list[xr.DataArray]:
        """Return this time series and any ``others``, validated, as :meth:`ArrayPlots.timeseries` plots them.

        Returns
        -------
        list of xarray.DataArray
            This series first, then ``others``.

        Raises
        ------
        ValueError
            If a series does not have the dimension ``t``.

        See Also
        --------
        ArrayPlots.timeseries : The plot of these series.

        Examples
        --------
        >>> energy.plasma.data.timeseries(other_run_energy)
        """
        from .plotting import _items, validate_array

        series = _items(self._array) + list(others)
        for item in series:
            validate_array(item, required_dims=("t",))
        return series

    def poincare(
        self,
        *,
        seeds=8,
        turns: float | None = None,
        section: float | None = None,
        **selection,
    ) -> xr.Dataset:
        """Return the Poincaré section :meth:`ArrayPlots.poincare` would plot.

        Parameters
        ----------
        **selection
            The other dimensions, e.g. ``t=-1``: an integer is a position, a float the nearest
            coordinate value.

        Returns
        -------
        xarray.Dataset
            The punctures over ``(puncture, line)``; see
            :func:`plasma_plots.fieldlines.poincare_section`.

        See Also
        --------
        ArrayPlots.poincare : The plot of these punctures.
        ArrayAnalysis.field_lines : The traced lines themselves.

        Examples
        --------
        >>> B.plasma.data.poincare(seeds=12, turns=100, t=-1)
        """
        from .fieldlines import poincare_section, trace_field_lines
        from .plotting import _select

        view = self._view(None, None, "t", "logical", "XY", selection)
        return poincare_section(
            trace_field_lines(
                _select(self._array, view), seeds=seeds, turns=turns, section=section
            )
        )

    def critical_points(self, *, refine: bool = True, **selection) -> xr.Dataset:
        """Return the O- and X-points :meth:`ArrayPlots.critical_points` would mark.

        Parameters
        ----------
        **selection
            The other dimensions, e.g. ``t=-1``: an integer is a position, a float the nearest
            coordinate value.

        Returns
        -------
        xarray.Dataset
            The points over ``point`` (and the dimensions left, e.g. ``t``).

        See Also
        --------
        plasma_plots.analysis.critical_points : The function behind this method.
        ArrayPlots.critical_points : The plot of these points.

        Examples
        --------
        >>> A.plasma.data.critical_points(t=-1)
        """
        from .analysis import critical_points
        from .plotting import _select

        view = self._view(None, None, "t", "logical", "XY", selection)
        return critical_points(_select(self._array, view), refine=refine)

    def scan(
        self,
        *,
        x: str | None = None,
        error=None,
        samples: str | None = None,
        **selection,
    ) -> xr.Dataset:
        """Return the values and errors :meth:`ArrayPlots.scan` would draw.

        Parameters
        ----------
        **selection
            The dimensions other than ``x`` and ``samples``: an integer is a position, a float
            the nearest coordinate value.

        Returns
        -------
        xarray.Dataset
            ``value``, ``lower`` and ``upper`` over the scanned parameter.

        See Also
        --------
        plasma_plots.charts.prepare_scan : The function behind this method.
        ArrayPlots.scan : The plot of these values.

        Examples
        --------
        >>> divergence.plasma.data.scan(samples="seed").value
        """
        from .charts import prepare_scan
        from .plotting import _select

        view = self._view(None, None, "t", "logical", "XY", selection)
        return prepare_scan(
            _select(self._array, view), x=x, error=error, samples=samples
        )

    def breakdown(self, *, dim: str | None = None, **selection) -> xr.DataArray:
        """Return the parts :meth:`ArrayPlots.breakdown` would draw.

        Parameters
        ----------
        **selection
            The dimensions other than the categories: an integer is a position, a float the
            nearest coordinate value.

        Returns
        -------
        xarray.DataArray
            The parts over the category dimension.

        See Also
        --------
        plasma_plots.charts.prepare_breakdown : The function behind this method.
        ArrayPlots.breakdown : The plot of these parts.

        Examples
        --------
        >>> power.plasma.data.breakdown(t=-1)
        """
        from .charts import prepare_breakdown
        from .plotting import _select

        view = self._view(None, None, "t", "logical", "XY", selection)
        return prepare_breakdown(_select(self._array, view), dim=dim)


class ArrayAnalysis(_ArrayAccessor):
    """Quantitative diagnostics of one array, as ``array.plasma.analysis.<quantity>(...)``.

    Each method applies a function of :mod:`plasma_plots.analysis` or
    :mod:`plasma_plots.spectral` to this array; see there for the definitions and conventions.

    Examples
    --------
    >>> energy.plasma.analysis.growth_rate(window=(0.0, 5.0))
    >>> phi.plasma.analysis.time_fft(detrend=True)
    """

    def growth_rate(
        self,
        *,
        window: tuple[float | None, float | None] = (None, None),
        amplitude: bool = False,
    ):
        """Fit ``exp(rate * t + intercept)`` to this time series within ``window``.

        Parameters
        ----------
        window : (float or None, float or None), optional
            The time interval ``(t0, t1)`` of the fitted samples; ``None`` for an open end.
            Default: every sample.
        amplitude : bool, optional
            The series is quadratic in an amplitude (e.g. an energy): return the amplitude's
            rate. Default: ``False``.

        Returns
        -------
        FitResult or None
            ``.rate``, ``.intercept``, ``.time`` and ``.fitted``; ``None`` with fewer than two
            valid samples.

        See Also
        --------
        plasma_plots.analysis.growth_rate : The function behind this method.
        ArrayAnalysis.damping_rate : The same fit to the envelope of an oscillating series.
        ArrayPlots.timeseries : The series with the fit drawn (``fit=``).

        Examples
        --------
        >>> energy.plasma.analysis.growth_rate(window=(0.0, 5.0), amplitude=True).rate
        """
        from .analysis import GrowthFit, growth_rate

        return growth_rate(
            self._array,
            GrowthFit(window=tuple(window), amplitude_from_quadratic=amplitude),
        )

    def damping_rate(
        self,
        *,
        window: tuple[float | None, float | None] = (None, None),
        amplitude: bool = False,
    ):
        """Fit exponential decay to the envelope of this oscillating time series.

        Parameters
        ----------
        window : (float or None, float or None), optional
            The time interval ``(t0, t1)`` of the peaks that are used; ``None`` for an open end.
            Default: every sample.
        amplitude : bool, optional
            The series is quadratic in an amplitude (e.g. an energy): return the amplitude's
            rate. Default: ``False``.

        Returns
        -------
        FitResult or None
            The fit to the peaks; the rate is negative for damping. ``None`` with fewer than two
            valid peaks.

        See Also
        --------
        plasma_plots.analysis.damping_rate : The function behind this method.
        ArrayAnalysis.growth_rate : The same fit to the series itself.
        ArrayAnalysis.envelope : The peaks that are fitted.

        Examples
        --------
        >>> energy.plasma.analysis.damping_rate(amplitude=True).rate
        """
        from .analysis import GrowthFit, damping_rate

        return damping_rate(
            self._array,
            GrowthFit(window=tuple(window), amplitude_from_quadratic=amplitude),
        )

    def growth_phase(
        self,
        *,
        noise: float | None = None,
        min_efolds: float = 2.0,
        min_r2: float = 0.95,
        amplitude: bool = False,
        peaks_only: bool = False,
    ):
        """Find and fit the exponential growth phase of this time series, without a window.

        Parameters
        ----------
        noise : float, optional
            The noise floor, in the units of the series. Default: the initial level.
        min_efolds : float, optional
            The shortest growth phase that counts, in e-foldings. Default: ``2.0``.
        min_r2 : float, optional
            The smallest coefficient of determination that counts. Default: ``0.95``.
        amplitude : bool, optional
            The series is quadratic in an amplitude (e.g. an energy). Default: ``False``.
        peaks_only : bool, optional
            Fit the local maxima only, for an oscillating amplitude. Default: ``False``.

        Returns
        -------
        GrowthPhase or None
            ``.rate``, ``.start``, ``.stop``, ``.efolds``, ``.r2``, ``.noise``, ``.peak``; ``None``
            when nothing grows.

        See Also
        --------
        plasma_plots.analysis.detect_growth : The function behind this method.
        ArrayAnalysis.growth_rate : The fit within a given window.

        Examples
        --------
        >>> mode.plasma.analysis.growth_phase().rate
        """
        from .analysis import detect_growth

        return detect_growth(
            self._array,
            noise=noise,
            min_efolds=min_efolds,
            min_r2=min_r2,
            amplitude_from_quadratic=amplitude,
            peaks_only=peaks_only,
        )

    def dominant_mode(self, *, dim: str | None = None, min_periods: float = 2.0):
        """Find the strongest wave of this ``(t, dim)`` signal: k, omega and phase velocity.

        Parameters
        ----------
        dim : str, optional
            The spatial dimension. Default: the sole dimension other than ``t``.
        min_periods : float, optional
            The fewest periods of a wave in the time span. Default: ``2.0``.

        Returns
        -------
        ModeFit or None
            ``.k``, ``.omega``, ``.phase_velocity``, ``.wavelength``, ``.power_fraction``.

        See Also
        --------
        plasma_plots.analysis.dominant_mode : The function behind this method.

        Examples
        --------
        >>> phi.plasma.analysis.dominant_mode(dim="x").phase_velocity
        """
        from .analysis import dominant_mode

        return dominant_mode(self._array, dim=dim, min_periods=min_periods)

    def penrose(self, *, dim: str | None = None, prominence: float = 0.05):
        """Test this one-dimensional velocity distribution with the Penrose criterion.

        Parameters
        ----------
        dim : str, optional
            The velocity dimension. Default: the sole dimension.
        prominence : float, optional
            The smallest depth of a tested minimum, relative to ``max f``. Default: ``0.05``.

        Returns
        -------
        PenroseResult
            ``.unstable``, ``.velocity`` and ``.integral`` at the most unstable minimum.

        See Also
        --------
        plasma_plots.analysis.penrose_criterion : The function behind this method.

        Examples
        --------
        >>> f.plasma.analysis.penrose().unstable
        """
        from .analysis import penrose_criterion

        return penrose_criterion(self._array, dim=dim, prominence=prominence)

    def oscillation_frequency(
        self,
        *,
        window: tuple[float | None, float | None] = (None, None),
        method: str = "zero_crossings",
        detrend: bool = True,
    ):
        """Measure the frequency of this oscillating time series from its zero crossings or peaks.

        Returns
        -------
        OscillationFit or None
            ``omega``, ``period`` and the ``times`` of the crossings or peaks used; ``None`` with
            fewer than two.

        See Also
        --------
        plasma_plots.analysis.oscillation_frequency : The function behind this method.
        ArrayAnalysis.damping_rate : The decay of the same oscillation.

        Examples
        --------
        >>> probe.plasma.analysis.oscillation_frequency(window=(5.0, 40.0)).omega
        """
        from .analysis import oscillation_frequency

        return oscillation_frequency(
            self._array, window=window, method=method, detrend=detrend
        )

    def map_coordinate(
        self,
        dim: str,
        mapping,
        *,
        name: str | None = None,
        units: str | None = None,
        label: str | None = None,
    ) -> xr.DataArray:
        """Replace a coordinate by a function of it, e.g. ``eta1`` by the minor radius in meters.

        Returns
        -------
        xarray.DataArray
            The array over the new coordinate, which every plot then draws and labels.

        See Also
        --------
        plasma_plots.arrays.map_coordinate : The function behind this method.

        Examples
        --------
        >>> r_T = T.plasma.analysis.map_coordinate(
        ...     "eta1", lambda eta1: 0.1 + 0.9 * eta1, name="r", units="m"
        ... )
        >>> r_T.plasma.plot.profiles(x="r", eta2=0, eta3=0)
        """
        from .arrays import map_coordinate

        return map_coordinate(
            self._array, dim, mapping, name=name, units=units, label=label
        )

    def envelope(self) -> xr.DataArray:
        """Return the local maxima of this time series.

        Returns
        -------
        xarray.DataArray
            The peaks, over their times ``t``.

        See Also
        --------
        plasma_plots.analysis.envelope : The function behind this method.
        """
        from .analysis import envelope

        return envelope(self._array)

    def norm(self, *, dims=None, squared: bool = False) -> xr.DataArray:
        """Return the L2 norm over ``dims`` (default: every dimension except ``t``).

        Returns
        -------
        xarray.DataArray
            The norm over the remaining dimensions, e.g. ``t``.

        See Also
        --------
        plasma_plots.analysis.norm : The function behind this method.

        Examples
        --------
        >>> div_B.plasma.analysis.norm()
        """
        from .analysis import norm

        return norm(self._array, dims=dims, squared=squared)

    def drift(self, *, ref=None) -> xr.DataArray:
        """Return the signed deviation of this time series from ``ref`` or from its first sample.

        Returns
        -------
        xarray.DataArray
            The deviation over ``t``.

        See Also
        --------
        plasma_plots.analysis.drift : The function behind this method.
        ArrayAnalysis.relative_error : The absolute relative deviation.

        Examples
        --------
        >>> energy.plasma.analysis.drift().plasma.plot.timeseries()
        """
        from .analysis import drift

        return drift(self._array, ref=ref)

    def relative_error(self, *, ref=None, skip_first: bool = True) -> xr.DataArray:
        """Return the absolute relative deviation from ``ref`` or from this series' first sample.

        Returns
        -------
        xarray.DataArray
            The relative deviation over ``t``.

        See Also
        --------
        plasma_plots.analysis.relative_error : The function behind this method.
        ArrayAnalysis.drift : The signed deviation.

        Examples
        --------
        >>> energy.plasma.analysis.relative_error(ref=exact_solution)
        """
        from .analysis import relative_error

        return relative_error(self._array, ref=ref, skip_first=skip_first)

    def spatial_average(self, *, dims=None) -> xr.DataArray:
        """Return the mean over the logical space dimensions ``eta1``, ``eta2``, ``eta3`` (or ``dims``).

        For a binned ``e1_v1`` distribution this is f(v1, t) averaged over space.

        Returns
        -------
        xarray.DataArray
            The mean over the remaining dimensions.

        See Also
        --------
        plasma_plots.analysis.spatial_average : The function behind this method.

        Examples
        --------
        >>> distribution.plasma.analysis.spatial_average()
        """
        from .analysis import spatial_average

        return spatial_average(self._array, dims=dims)

    def velocity_moments(self, *, dims=None) -> xr.Dataset:
        """Return density, mean velocity and variance of a binned distribution over its velocity dimensions.

        See :func:`plasma_plots.analysis.velocity_moments` for the definitions.

        Returns
        -------
        xarray.Dataset
            The moments, over the remaining dimensions.

        See Also
        --------
        plasma_plots.analysis.velocity_moments : The function behind this method.

        Examples
        --------
        >>> distribution.plasma.analysis.velocity_moments()
        """
        from .analysis import velocity_moments

        return velocity_moments(self._array, dims=dims)

    def dispersion(
        self, *, dim: str | None = None, detrend: bool = True
    ) -> xr.DataArray:
        """Return the space-time power spectrum of this ``(t, dim)`` field.

        A plain FFT, as a function of angular frequency and wavenumber: the data behind a
        dispersion-relation plot (:meth:`ArrayPlots.dispersion`). ``dim`` defaults to the sole
        dimension other than ``t``; select every other dimension away first. ``omega`` comes out
        in the angular-frequency units implied by ``t``'s spacing (e.g. rad/s for physical
        seconds, or a normalized angular frequency for normalized time).

        Returns
        -------
        xarray.DataArray
            The power over ``omega`` and the wavenumber.

        See Also
        --------
        plasma_plots.analysis.power_spectrum : The function behind this method, and the definition.
        ArrayPlots.dispersion : The plot of this spectrum.
        ArrayAnalysis.fit_branches : Straight branches fitted to it.

        Examples
        --------
        >>> spectrum = E.isel(eta2=0, eta3=0).plasma.analysis.dispersion()
        """
        from .analysis import power_spectrum

        return power_spectrum(self._array, dim=dim, detrend=detrend)

    def fit_branches(
        self,
        *,
        n_branches: int,
        k_range: tuple[float, float] | None = None,
        noise_level: float = 0.5,
        order: int = 10,
    ):
        """Fit straight dispersion branches (``omega = v * k``) to this ``(omega, k)`` power spectrum.

        Returns
        -------
        list of BranchFit
            One fit per branch.

        See Also
        --------
        plasma_plots.analysis.fit_dispersion_branches : The function behind this method.
        ArrayAnalysis.dispersion : The spectrum to fit.
        ArrayAnalysis.trace_branch : The measured frequency along a curved branch.

        Examples
        --------
        >>> field.plasma.analysis.dispersion().plasma.analysis.fit_branches(
        ...     n_branches=2
        ... )
        """
        from .analysis import fit_dispersion_branches

        return fit_dispersion_branches(
            self._array,
            n_branches=n_branches,
            k_range=k_range,
            noise_level=noise_level,
            order=order,
        )

    # Spectral diagnostics: see plasma_plots.spectral for the definitions and conventions.

    def fft(
        self, *, dim: str, detrend: bool = False, window: str | None = None
    ) -> xr.DataArray:
        """Return the two-sided Fourier coefficients along ``dim``.

        Returns
        -------
        xarray.DataArray
            The complex coefficients.

        See Also
        --------
        plasma_plots.spectral.fft : The function behind this method.
        ArrayAnalysis.time_fft : The one-sided transform in time.

        Examples
        --------
        >>> phi.plasma.analysis.fft(dim="eta1")
        """
        from .spectral import fft

        return fft(self._array, dim=dim, detrend=detrend, window=window)

    def time_fft(
        self, *, detrend: bool = False, window: str | None = None
    ) -> xr.Dataset:
        """Return the one-sided temporal coefficients and the power per bin.

        Returns
        -------
        xarray.Dataset
            ``coefficients`` and ``power`` over ``omega`` and the other dimensions.

        See Also
        --------
        plasma_plots.spectral.time_fft : The function behind this method.
        ArrayPlots.power_spectrum : The plot of the power.

        Examples
        --------
        >>> phi.plasma.analysis.time_fft(detrend=True)
        """
        from .spectral import time_fft

        return time_fft(self._array, detrend=detrend, window=window)

    def filter_time(self, *, dims=None, omega_min: float = 1e-8, pad_bins: int = 0):
        """Return the dominant frequency band, reconstructed.

        Returns
        -------
        TimeFilterResult
            The band and the reconstructed signal.

        See Also
        --------
        plasma_plots.spectral.filter_time : The function behind this method.
        ArrayPlots.filtered : A probe of the signal against the reconstruction.

        Examples
        --------
        >>> band = phi.plasma.analysis.filter_time(dims=("eta1", "eta2", "eta3"))
        """
        from .spectral import filter_time

        return filter_time(
            self._array, dims=dims, omega_min=omega_min, pad_bins=pad_bins
        )

    def band_filter(
        self, omega_lo: float, omega_hi: float, *, detrend: bool = False
    ) -> xr.DataArray:
        """Return only the frequencies in ``[omega_lo, omega_hi]``.

        Returns
        -------
        xarray.DataArray
            The filtered signal, on this array's grid.

        See Also
        --------
        plasma_plots.spectral.band_filter : The function behind this method.
        ArrayAnalysis.filter_time : The dominant band, found automatically.

        Examples
        --------
        >>> phi.plasma.analysis.band_filter(0.08, 0.11)
        """
        from .spectral import band_filter

        return band_filter(self._array, omega_lo, omega_hi, detrend=detrend)

    def spectral_peaks(
        self,
        *,
        n_peaks: int = 3,
        dims=None,
        omega_min: float = 1e-8,
        detrend=True,
        window=None,
    ) -> xr.Dataset:
        """Return the strongest spectral peaks, with sub-bin frequencies.

        Returns
        -------
        xarray.Dataset
            The peaks, strongest first.

        See Also
        --------
        plasma_plots.spectral.spectral_peaks : The function behind this method.
        ArrayPlots.power_spectrum : The spectrum with the peaks labeled (``peaks=``).

        Examples
        --------
        >>> phi.plasma.analysis.spectral_peaks(n_peaks=2)
        """
        from .spectral import spectral_peaks

        return spectral_peaks(
            self._array,
            n_peaks=n_peaks,
            dims=dims,
            omega_min=omega_min,
            detrend=detrend,
            window=window,
        )

    def spectrogram(
        self, *, length, step=None, detrend: bool = True, window: str | None = "hann"
    ) -> xr.DataArray:
        """Return power spectra in sliding time windows.

        Returns
        -------
        xarray.DataArray
            The power over ``(t, omega, ...)``, ``t`` being each window's center.

        See Also
        --------
        plasma_plots.spectral.spectrogram : The function behind this method.
        ArrayPlots.spectrogram : The plot of these spectra.

        Examples
        --------
        >>> signal.plasma.analysis.spectrogram(length=200.0, step=10.0)
        """
        from .spectral import spectrogram

        return spectrogram(
            self._array, length=length, step=step, detrend=detrend, window=window
        )

    def mode_spectrum(
        self, *, dims=None, names=("m", "n"), periods=None, scale=None
    ) -> xr.DataArray:
        """Return the complex amplitudes over poloidal/toroidal mode numbers.

        Returns
        -------
        xarray.DataArray
            The amplitudes over the mode numbers ``names`` and every remaining dimension.

        See Also
        --------
        plasma_plots.spectral.mode_spectrum : The function behind this method.
        ArrayAnalysis.mode_amplitudes : Real amplitudes of this spectrum.

        Examples
        --------
        >>> modes = phi.plasma.analysis.mode_spectrum()
        """
        from .spectral import mode_spectrum

        return mode_spectrum(
            self._array, dims=dims, names=names, periods=periods, scale=scale
        )

    def mode_amplitudes(
        self, *, top: int | None = None, real: bool = True, relative: bool = False
    ) -> xr.DataArray:
        """Return the real amplitudes of this mode spectrum along one ``mode`` dimension.

        Returns
        -------
        xarray.DataArray
            The amplitudes over ``mode`` and every remaining dimension.

        See Also
        --------
        plasma_plots.spectral.mode_amplitudes : The function behind this method.
        ArrayAnalysis.mode_spectrum : The spectrum this is applied to.

        Examples
        --------
        >>> phi.plasma.analysis.mode_spectrum().plasma.analysis.mode_amplitudes(top=4)
        """
        from .spectral import mode_amplitudes

        return mode_amplitudes(self._array, top=top, real=real, relative=relative)

    def mode_structure(
        self, omega: float, *, window: str | None = "hann", detrend: bool = True
    ) -> xr.DataArray:
        """Return the complex amplitude at the exact frequency ``omega`` at every point.

        Returns
        -------
        xarray.DataArray
            The complex amplitude over every dimension but ``t``.

        See Also
        --------
        plasma_plots.spectral.mode_structure : The function behind this method.
        ArrayPlots.mode_profiles : The harmonics of this eigenfunction (``omega=``).

        Examples
        --------
        >>> phi.plasma.analysis.mode_structure(omega)
        """
        from .spectral import mode_structure

        return mode_structure(self._array, omega, window=window, detrend=detrend)

    def cross_spectrum(
        self, other: xr.DataArray, *, dims=None, detrend: bool = True, window=None
    ) -> xr.Dataset:
        """Return the cross-spectrum, phase (of ``other`` relative to this) and coherence.

        Parameters
        ----------
        other : xarray.DataArray
            The second signal, on the same time grid; its phase is relative to this one.

        Returns
        -------
        xarray.Dataset
            The cross-spectrum, phase and (with ``dims``) coherence over ``omega``.

        See Also
        --------
        plasma_plots.spectral.cross_spectrum : The function behind this method.
        ArrayPlots.cross_spectrum : The plot of this spectrum.

        Examples
        --------
        >>> u.plasma.analysis.cross_spectrum(b, dims="eta3")
        """
        from .spectral import cross_spectrum

        return cross_spectrum(
            self._array, other, dims=dims, detrend=detrend, window=window
        )

    def matrix_pencil(
        self, *, n_modes: int = 1, pencil: int | None = None, detrend: bool = False
    ) -> xr.Dataset:
        """Return frequencies and growth rates beyond the FFT resolution.

        Returns
        -------
        xarray.Dataset
            ``omega``, ``gamma``, ``amplitude`` and ``phase`` along ``mode``, strongest first.

        See Also
        --------
        plasma_plots.spectral.matrix_pencil : The function behind this method.
        ArrayPlots.pencil_fit : The plot of this fit.

        Examples
        --------
        >>> probe.plasma.analysis.matrix_pencil(n_modes=1)
        """
        from .spectral import matrix_pencil

        return matrix_pencil(
            self._array, n_modes=n_modes, pencil=pencil, detrend=detrend
        )

    def gradient(self, *, domain=None) -> xr.DataArray:
        """Return the Cartesian gradient of this scalar field on a mapped domain.

        Returns
        -------
        xarray.DataArray
            The gradient, with a ``component`` dimension ``(x, y, z)``.

        See Also
        --------
        plasma_plots.analysis.gradient : The function behind this method.

        Examples
        --------
        >>> phi.plasma.analysis.gradient()
        """
        from .analysis import gradient

        return gradient(self._array, domain=domain)

    def surface_average(
        self, *, jacobian=None, domain=None, quadrature=None
    ) -> xr.DataArray:
        """Return the flux-surface average of this field over its two angles.

        Returns
        -------
        xarray.DataArray
            ``⟨f⟩`` over the radius and every non-spatial dimension.

        See Also
        --------
        plasma_plots.analysis.surface_average : The function behind this method.
        DatasetAnalysis.surface_average : The same, with the Dataset's ``Jac``.

        Examples
        --------
        >>> ev.mod_B.plasma.analysis.surface_average(jacobian=ev.Jac)
        """
        from .analysis import surface_average

        return surface_average(
            self._array, jacobian=jacobian, domain=domain, quadrature=quadrature
        )

    def rational_surfaces(
        self, *, count: int = 4, nfp: int | None = None, max_denominator: int = 12
    ) -> xr.DataArray:
        """Return where this rotational transform (or safety factor) profile is a low-order rational.

        Returns
        -------
        xarray.DataArray
            The positions over ``surface``, with the coordinates ``n``, ``m`` and ``value``.

        See Also
        --------
        plasma_plots.analysis.rational_surfaces : The function behind this method.
        ArrayPlots.lineout : ``rationals=`` marks them on the profile.

        Examples
        --------
        >>> ev.iota.plasma.analysis.rational_surfaces(count=3)
        """
        from .analysis import rational_surfaces

        return rational_surfaces(
            self._array, count=count, nfp=nfp, max_denominator=max_denominator
        )

    def error(
        self,
        exact,
        *,
        norm: str = "rms",
        relative: bool = False,
        dims=None,
        weighted: bool = False,
        domain=None,
        args=None,
    ) -> xr.DataArray:
        """Return the error against an exact solution (an array or a function of the coordinates).

        Returns
        -------
        xarray.DataArray
            The error, over the dimensions not reduced by ``norm``.

        See Also
        --------
        plasma_plots.analysis.error : The function behind this method.

        Examples
        --------
        >>> T.plasma.analysis.error(exact, relative=True)
        >>> T.plasma.analysis.error(exact, norm="max")
        """
        from .analysis import error

        return error(
            self._array,
            exact,
            norm=norm,
            relative=relative,
            dims=dims,
            weighted=weighted,
            domain=domain,
            args=args,
        )

    def project_mode(
        self,
        *,
        dim: str,
        number: float,
        kind: str = "sin",
        period: float = 1.0,
        bin_correction: bool = False,
    ) -> xr.DataArray:
        """Return the amplitude of one Fourier mode along ``dim``.

        Returns
        -------
        xarray.DataArray
            The amplitude over the other dimensions.

        See Also
        --------
        plasma_plots.analysis.project_mode : The function behind this method.

        Examples
        --------
        >>> rho.plasma.analysis.project_mode(dim="eta2", number=3, kind="complex")
        """
        from .analysis import project_mode

        return project_mode(
            self._array,
            dim=dim,
            number=number,
            kind=kind,
            period=period,
            bin_correction=bin_correction,
        )

    def divergence(self, *, components: str = "cartesian", domain=None) -> xr.DataArray:
        """Return the divergence of this vector field.

        Returns
        -------
        xarray.DataArray
            The divergence, without the ``component`` dimension.

        See Also
        --------
        plasma_plots.analysis.divergence : The function behind this method.

        Examples
        --------
        >>> B.plasma.analysis.divergence()
        """
        from .analysis import divergence

        return divergence(self._array, components=components, domain=domain)

    def curl(self, *, components: str = "cartesian", domain=None) -> xr.DataArray:
        """Return the curl of this vector field, in Cartesian components.

        Returns
        -------
        xarray.DataArray
            The curl, with a ``component`` dimension.

        See Also
        --------
        plasma_plots.analysis.curl : The function behind this method.

        Examples
        --------
        >>> B.plasma.analysis.curl()
        """
        from .analysis import curl

        return curl(self._array, components=components, domain=domain)

    def flux_function(self) -> xr.DataArray:
        """Return the flux (or stream) function of this 2-D in-plane field.

        Returns
        -------
        xarray.DataArray
            The flux function, without the ``component`` dimension.

        See Also
        --------
        plasma_plots.analysis.flux_function : The function behind this method.

        Examples
        --------
        >>> B.plasma.analysis.flux_function()
        """
        from .analysis import flux_function

        return flux_function(self._array)

    def cylindrical_components(self) -> xr.DataArray:
        """Return the Cartesian components rotated to ``(R, phi, Z)``.

        Returns
        -------
        xarray.DataArray
            The vector field in cylindrical components.

        See Also
        --------
        plasma_plots.analysis.cylindrical_components : The function behind this method.
        ArrayAnalysis.toroidal_components : Components about a magnetic axis.

        Examples
        --------
        >>> E.plasma.analysis.cylindrical_components()
        """
        from .analysis import cylindrical_components

        return cylindrical_components(self._array)

    def toroidal_components(self, *, R0: float, Z0: float = 0.0) -> xr.DataArray:
        """Return the Cartesian components rotated to ``(radial, poloidal, toroidal)`` about an axis at ``R0``.

        Returns
        -------
        xarray.DataArray
            The vector field in toroidal components.

        See Also
        --------
        plasma_plots.analysis.toroidal_components : The function behind this method.
        ArrayAnalysis.cylindrical_components : Components about the ``Z`` axis.

        Examples
        --------
        >>> u.plasma.analysis.toroidal_components(R0=3.0)
        """
        from .analysis import toroidal_components

        return toroidal_components(self._array, R0=R0, Z0=Z0)

    def polar_coordinates(self, *, center=(0.0, 0.0)) -> xr.DataArray:
        """Return this array with coordinates ``r`` and ``theta`` in the ``X``-``Y`` plane.

        Returns
        -------
        xarray.DataArray
            This array with the added coordinates.

        See Also
        --------
        plasma_plots.analysis.polar_coordinates : The function behind this method.

        Examples
        --------
        >>> n.plasma.analysis.polar_coordinates(center=(0.0, 0.0))
        """
        from .analysis import polar_coordinates

        return polar_coordinates(self._array, center=center)

    def trace_branch(
        self, theory, *, window: float = 0.2, k_range=None, threshold: float = 1e-3
    ) -> xr.Dataset:
        """Return the measured frequency of a dispersion branch near ``theory(k)`` in this ``(omega, k)`` spectrum.

        Returns
        -------
        xarray.Dataset
            The measured branch over ``k``.

        See Also
        --------
        plasma_plots.spectral.trace_branch : The function behind this method.
        ArrayPlots.against_theory : The measured frequencies against the theory.

        Examples
        --------
        >>> spectrum.plasma.analysis.trace_branch(
        ...     bohm_gross, window=0.2, k_range=(1.5, 5.5)
        ... )
        """
        from .spectral import trace_branch

        return trace_branch(
            self._array, theory, window=window, k_range=k_range, threshold=threshold
        )

    def drop_periodic_endpoint(self, dim: str, *, period: float = 1.0) -> xr.DataArray:
        """Return this array without a duplicated periodic endpoint along ``dim``.

        Returns
        -------
        xarray.DataArray
            This array, one point shorter along ``dim`` if its last point repeats the first.

        See Also
        --------
        plasma_plots.spectral.drop_periodic_endpoint : The function behind this method.
        """
        from .spectral import drop_periodic_endpoint

        return drop_periodic_endpoint(self._array, dim, period=period)

    def field_lines(
        self,
        *,
        seeds=8,
        turns: float | None = None,
        length: float | None = None,
        step: float | None = None,
        direction: str = "forward",
        section: float | None = None,
        stride: int | None = None,
        components: str = "cartesian",
        **selection,
    ) -> xr.Dataset:
        """Trace field lines of this vector field through its mapped grid.

        Parameters
        ----------
        **selection
            The other dimensions, e.g. ``t=-1``: an integer is a position, a float the nearest
            coordinate value.

        Returns
        -------
        xarray.Dataset
            The lines over ``(s, line)`` with their punctures, rotational transforms and
            connection lengths; it has ``.plasma.plot.poincare()``, ``.footprint()`` and the
            other field-line plots.

        See Also
        --------
        plasma_plots.fieldlines.trace_field_lines : The function behind this method.
        DatasetPlots.poincare : The Poincaré plot of the lines.
        ArrayAnalysis.sample_along : A field along them.

        Examples
        --------
        >>> lines = B.plasma.analysis.field_lines(seeds=12, turns=100, t=-1)
        >>> lines.plasma.plot.poincare(color_by="iota")
        >>> edge = B.plasma.analysis.field_lines(
        ...     seeds={"eta1": 0.98, "eta2": np.linspace(0, 1, 32)},
        ...     direction="both",
        ...     t=-1,
        ... )
        """
        from .fieldlines import trace_field_lines
        from .plotting import _select

        view = self._view(None, None, "t", "logical", "XY", selection)
        return trace_field_lines(
            _select(self._array, view),
            seeds=seeds,
            turns=turns,
            length=length,
            step=step,
            direction=direction,
            section=section,
            stride=stride,
            components=components,
        )

    def sample_along(self, lines: xr.Dataset) -> xr.DataArray:
        """Return this scalar field interpolated along traced field lines.

        Returns
        -------
        xarray.DataArray
            The field over ``(s, line)`` after its other dimensions.

        See Also
        --------
        plasma_plots.fieldlines.sample_along : The function behind this method.
        ArrayAnalysis.parallel_wavenumber : The dominant wavenumber along each line.
        ArrayPlots.along_field_lines : The plot.

        Examples
        --------
        >>> along = phi.plasma.analysis.sample_along(lines)
        >>> along.isel(line=0).plasma.plot.slice(x="s", y="t")
        """
        from .fieldlines import sample_along

        return sample_along(self._array, lines)

    def parallel_wavenumber(
        self,
        *,
        lines: xr.Dataset | None = None,
        method: str = "fft",
        detrend: bool = True,
    ) -> xr.DataArray:
        """Return the dominant parallel wavenumber of this field along field lines.

        Parameters
        ----------
        lines : xarray.Dataset, optional
            Traced lines to sample this field along first. Default: this array already is the
            samples of :meth:`sample_along`, over ``(s, line)``.

        Returns
        -------
        xarray.DataArray
            ``k_parallel`` over ``line`` and the other dimensions.

        See Also
        --------
        plasma_plots.fieldlines.parallel_wavenumber : The function behind this method.
        plasma_plots.theory.waves.parallel_wavenumber : The expected ``(n + m/q)/R₀``.

        Examples
        --------
        >>> phi.plasma.analysis.parallel_wavenumber(lines=lines)
        """
        from .fieldlines import parallel_wavenumber, sample_along

        samples = self._array if lines is None else sample_along(self._array, lines)
        return parallel_wavenumber(samples, method=method, detrend=detrend)

    def boozer_spectrum(
        self, *, top: int | None = None, angles: str = "boozer"
    ) -> xr.DataArray:
        """Return the Boozer harmonics ``B_mn`` of this quantity over the radius.

        Returns
        -------
        xarray.DataArray
            The real amplitudes over ``mode`` (with ``m``, ``n``) and the radius.

        See Also
        --------
        plasma_plots.analysis.boozer_spectrum : The function behind this method.
        ArrayAnalysis.quasisymmetry_error : The symmetry-breaking part.
        ArrayPlots.boozer_spectrum : The plot.

        Examples
        --------
        >>> boozer.mod_B.plasma.analysis.boozer_spectrum(top=8)
        """
        from .analysis import boozer_spectrum

        return boozer_spectrum(self._array, top=top, angles=angles)

    def quasisymmetry_error(
        self, *, helicity="QA", angles: str = "boozer"
    ) -> xr.DataArray:
        """Return the quasi-symmetry error of this ``|B|`` on each flux surface.

        Returns
        -------
        xarray.DataArray
            ``f_QS`` over the radius.

        See Also
        --------
        plasma_plots.analysis.quasisymmetry_error : The function behind this method.
        ArrayAnalysis.boozer_spectrum : The harmonics it is computed from.

        Examples
        --------
        >>> boozer.mod_B.plasma.analysis.quasisymmetry_error(helicity="QH")
        """
        from .analysis import quasisymmetry_error

        return quasisymmetry_error(self._array, helicity=helicity, angles=angles)

    def critical_points(self, *, refine: bool = True) -> xr.Dataset:
        """Return the O-points and X-points of this flux function (at every time).

        Returns
        -------
        xarray.Dataset
            The points over ``point`` (and ``t``): positions, values and kinds.

        See Also
        --------
        plasma_plots.analysis.critical_points : The function behind this method.
        ArrayAnalysis.reconnected_flux : The flux between them over time.
        ArrayPlots.critical_points : The plot.

        Examples
        --------
        >>> B.plasma.analysis.flux_function().plasma.analysis.critical_points()
        """
        from .analysis import critical_points

        return critical_points(self._array, refine=refine)

    def reconnected_flux(
        self, *, relative: bool = True, o_point=None, x_point=None
    ) -> xr.DataArray:
        """Return the reconnected flux over time: this flux function between an O- and an X-point.

        Returns
        -------
        xarray.DataArray
            ``ΔΨ(t)``.

        See Also
        --------
        plasma_plots.analysis.reconnected_flux : The function behind this method.
        ArrayAnalysis.growth_rate : Its growth rate.

        Examples
        --------
        >>> A = B.plasma.analysis.flux_function()
        >>> A.plasma.analysis.reconnected_flux().plasma.plot.timeseries(
        ...     fit=(10.0, 30.0)
        ... )
        """
        from .analysis import reconnected_flux

        return reconnected_flux(
            self._array, relative=relative, o_point=o_point, x_point=x_point
        )

    def energy_moments(
        self, *, dim: str | None = None, kind: str = "eedf"
    ) -> xr.Dataset:
        """Return the density, mean energy and effective temperature of this energy distribution.

        Returns
        -------
        xarray.Dataset
            ``density``, ``mean_energy`` and ``temperature`` (``2⟨ε⟩ / 3``) over the other
            dimensions.

        See Also
        --------
        plasma_plots.distributions.energy_moments : The function behind this method.

        Examples
        --------
        >>> eedf.plasma.analysis.energy_moments().temperature
        """
        from .distributions import energy_moments

        return energy_moments(self._array, dim=dim, kind=kind)

    def fit_energy_distribution(
        self,
        *,
        model: str = "maxwellian",
        window: tuple[float | None, float | None] = (None, None),
        dim: str | None = None,
        kind: str = "eedf",
    ):
        """Fit a Maxwellian, Druyvesteyn or generalized distribution to this energy distribution.

        Returns
        -------
        EnergyDistributionFit
            The exponent, ``ε₀``, the model's mean energy and temperature, the residual and the
            fitted curve.

        See Also
        --------
        plasma_plots.distributions.fit_energy_distribution : The function behind this method.
        ArrayPlots.energy_distribution : The distribution with the fits over it.

        Examples
        --------
        >>> eedf.plasma.analysis.fit_energy_distribution(
        ...     window=(1.0, 20.0)
        ... ).temperature
        """
        from .distributions import fit_energy_distribution

        return fit_energy_distribution(
            self._array, model=model, window=window, dim=dim, kind=kind
        )

    def load_imbalance(self, *, rank: str = "rank") -> xr.Dataset:
        """Return the spread of this quantity over MPI ranks: extremes, mean and imbalance.

        Returns
        -------
        xarray.Dataset
            ``min``, ``mean``, ``max``, ``total``, ``imbalance`` (``max / mean``) and
            ``efficiency`` (``mean / max``) over the other dimensions.

        See Also
        --------
        plasma_plots.balance.load_imbalance : The function behind this method.
        ArrayPlots.load_balance : The plot.

        Examples
        --------
        >>> particles.plasma.analysis.load_imbalance().imbalance.max()
        """
        from .balance import load_imbalance

        return load_imbalance(self._array, rank=rank)


@xr.register_dataarray_accessor("plasma")
class PlasmaAccessor:
    """Struphy diagnostics of one array: ``array.plasma.plot``, ``.analysis`` and ``.data``.

    Registered on every ``xarray.DataArray`` when ``plasma_plots`` is imported. A GVEC
    evaluation is read in plasma-plots' conventions first (see :func:`plasma_plots.gvec.from_gvec`).

    Examples
    --------
    >>> import plasma_plots
    >>> phi.plasma.plot.slice(x="eta1", y="eta2", t=-1)
    """

    def __init__(self, array: xr.DataArray):
        from .gvec import from_gvec, is_gvec

        self._array = from_gvec(array) if is_gvec(array) else array

    @property
    def plot(self) -> "ArrayPlots":
        """Plots of this array, e.g. ``array.plasma.plot.slice(x="eta1", y="v1", t=-1)``."""
        return ArrayPlots(self._array)

    @property
    def analysis(self) -> "ArrayAnalysis":
        """Diagnostics of this array, e.g. ``array.plasma.analysis.growth_rate()``."""
        return ArrayAnalysis(self._array)

    @property
    def data(self) -> "ArrayData":
        """The data behind each plot, without rendering it.

        E.g. for a different plotting library: ``array.plasma.data.slice(x="eta1", y="v1", t=-1)``.
        """
        return ArrayData(self._array)


class DatasetAnalysis:
    """Quantitative diagnostics of one dataset, as ``dataset.plasma.analysis.<quantity>(...)``.

    Examples
    --------
    >>> orbits.plasma.analysis.classify_orbits()
    """

    def __init__(self, dataset: xr.Dataset):
        self._dataset = dataset

    def classify_orbits(self, *, v_par: str = "v_par") -> xr.DataArray:
        """Classify each marker of this guiding-center orbits product: passing (0), trapped (1) or lost (-1).

        See :func:`plasma_plots.analysis.classify_orbits` for the criteria.

        Returns
        -------
        xarray.DataArray
            The class of each marker, over ``marker``.

        See Also
        --------
        plasma_plots.analysis.classify_orbits : The function behind this method.
        DatasetPlots.orbit_classification : The markers in a phase-space plane, colored by class.

        Examples
        --------
        >>> orbits.plasma.analysis.classify_orbits()
        """
        from .analysis import classify_orbits

        return classify_orbits(self._dataset, v_par=v_par)

    def orbit_invariants(self, *, absB=None) -> xr.Dataset:
        """Return the speed, guiding-centre energy and pitch of the saved orbits.

        Returns
        -------
        xarray.Dataset
            The invariants per marker and time.

        See Also
        --------
        plasma_plots.analysis.orbit_invariants : The function behind this method.

        Examples
        --------
        >>> orbits.plasma.analysis.orbit_invariants(absB=absB_xyz)
        """
        from .analysis import orbit_invariants

        return orbit_invariants(self._dataset, absB=absB)

    def bounce_period(self, *, v_par: str = "v_par") -> xr.DataArray:
        """Return the bounce period of each trapped marker.

        Returns
        -------
        xarray.DataArray
            The bounce period over ``marker``.

        See Also
        --------
        plasma_plots.analysis.bounce_period : The function behind this method.
        DatasetAnalysis.classify_orbits : Which markers are trapped.

        Examples
        --------
        >>> orbits.plasma.analysis.bounce_period()
        """
        from .analysis import bounce_period

        return bounce_period(self._dataset, v_par=v_par)

    def surface_average(
        self, name: str, *, jacobian: str | None = "Jac", domain=None, quadrature=None
    ) -> xr.DataArray:
        """Return the flux-surface average of one variable, with this Dataset's Jacobian.

        Parameters
        ----------
        name : str
            The variable, e.g. ``"mod_B"``.
        jacobian : str or None, optional
            The variable holding ``√g``, used if the Dataset has it. ``None`` (or a missing
            variable) takes ``domain``, else the numerical Jacobian of ``X``, ``Y``, ``Z``.
            Default: ``"Jac"``, GVEC's.

        Returns
        -------
        xarray.DataArray
            ``⟨name⟩`` over the radius and every non-spatial dimension.

        See Also
        --------
        plasma_plots.analysis.surface_average : The function behind this method.

        Examples
        --------
        >>> ev.plasma.analysis.surface_average("mod_B")
        """
        from .analysis import surface_average

        sqrt_g = (
            self._dataset[jacobian]
            if jacobian is not None and jacobian in self._dataset
            else None
        )
        return surface_average(
            self._dataset[name], jacobian=sqrt_g, domain=domain, quadrature=quadrature
        )

    def poincare_section(self, *, angle: float | None = None) -> xr.Dataset:
        """Return the punctures of a poloidal plane by these traced field lines.

        Returns
        -------
        xarray.Dataset
            The punctures over ``(puncture, line)``.

        See Also
        --------
        plasma_plots.fieldlines.poincare_section : The function behind this method.
        DatasetPlots.poincare : The plot.

        Examples
        --------
        >>> lines.plasma.analysis.poincare_section(angle=np.pi / 5)
        """
        from .fieldlines import poincare_section

        return poincare_section(self._dataset, angle=angle)

    def rotational_transform(self) -> xr.DataArray:
        """Return the rotational transform of each traced field line.

        Returns
        -------
        xarray.DataArray
            ``iota`` over ``line``.

        See Also
        --------
        plasma_plots.fieldlines.rotational_transform : The function behind this method.

        Examples
        --------
        >>> lines.plasma.analysis.rotational_transform()
        """
        from .fieldlines import rotational_transform

        return rotational_transform(self._dataset)

    def classify_field_lines(
        self,
        *,
        max_denominator: int = 12,
        tolerance: float | None = None,
        threshold: float = 0.1,
        min_spread: float | None = None,
    ) -> xr.DataArray:
        """Classify each traced field line: on a flux surface (0), in an island (1) or chaotic (2).

        Returns
        -------
        xarray.DataArray
            The class of each line over ``line``.

        See Also
        --------
        plasma_plots.fieldlines.classify_field_lines : The function behind this method.
        DatasetAnalysis.islands : The island chains and their widths.

        Examples
        --------
        >>> lines.plasma.analysis.classify_field_lines()
        """
        from .fieldlines import classify_field_lines

        return classify_field_lines(
            self._dataset,
            max_denominator=max_denominator,
            tolerance=tolerance,
            threshold=threshold,
            min_spread=min_spread,
        )

    def islands(
        self,
        *,
        max_denominator: int = 12,
        tolerance: float | None = None,
        threshold: float = 0.1,
        min_spread: float | None = None,
    ) -> xr.Dataset:
        """Return the island chains these traced field lines show, with their widths.

        Returns
        -------
        xarray.Dataset
            Over ``chain``: ``n``, ``m``, ``width``, ``center``, ...

        See Also
        --------
        plasma_plots.fieldlines.islands : The function behind this method.
        DatasetPlots.poincare : ``islands=True`` labels them.

        Examples
        --------
        >>> lines.plasma.analysis.islands().to_dataframe()
        """
        from .fieldlines import islands

        return islands(
            self._dataset,
            max_denominator=max_denominator,
            tolerance=tolerance,
            threshold=threshold,
            min_spread=min_spread,
        )

    def footprint(self) -> xr.Dataset:
        """Return where these traced field lines left the grid, with their connection lengths.

        Returns
        -------
        xarray.Dataset
            The exit points over ``line``.

        See Also
        --------
        plasma_plots.fieldlines.footprint : The function behind this method.
        DatasetPlots.footprint : The plot.

        Examples
        --------
        >>> edge.plasma.analysis.footprint()
        """
        from .fieldlines import footprint

        return footprint(self._dataset)

    def seed_grid(self, name: str = "connection_length") -> xr.DataArray:
        """Return a per-line quantity of these field lines over their grid of seeds.

        Returns
        -------
        xarray.DataArray
            ``name`` over the two varying seed coordinates.

        See Also
        --------
        plasma_plots.fieldlines.seed_grid : The function behind this method.
        DatasetPlots.connection_length : The plot of the connection lengths.

        Examples
        --------
        >>> edge.plasma.analysis.seed_grid("connection_length").plasma.plot.slice()
        """
        from .fieldlines import seed_grid

        return seed_grid(self._dataset, name)

    def weight_statistics(self, *, weight: str = "weight") -> xr.Dataset:
        """Return the statistics of the marker weights over time, with the noise estimate.

        Returns
        -------
        xarray.Dataset
            ``mean``, ``std``, ``total``, ``noise``, ``effective_markers``, ... over ``t``.

        See Also
        --------
        plasma_plots.analysis.weight_statistics : The function behind this method.
        DatasetPlots.weight_histogram : The distribution of the weights.

        Examples
        --------
        >>> orbits.plasma.analysis.weight_statistics().noise.plasma.plot.timeseries()
        """
        from .analysis import weight_statistics

        return weight_statistics(self._dataset, weight=weight)

    def marker_density(
        self, *, dims=("eta1",), bins=32, weight: str | None = None, ranges=None
    ) -> xr.DataArray:
        """Return the markers binned over position variables, per unit volume.

        Returns
        -------
        xarray.DataArray
            The density over ``t`` and the binned variables.

        See Also
        --------
        plasma_plots.analysis.marker_density : The function behind this method.
        DatasetPlots.marker_density : Sampling against physical density.

        Examples
        --------
        >>> orbits.plasma.analysis.marker_density(dims="eta1", weight="weight")
        """
        from .analysis import marker_density

        return marker_density(
            self._dataset, dims=dims, bins=bins, weight=weight, ranges=ranges
        )

    def lost_fraction(self, *, weight: str | None = None) -> xr.DataArray:
        """Return the fraction of markers lost from the domain, over time.

        Returns
        -------
        xarray.DataArray
            The fraction over ``t``.

        See Also
        --------
        plasma_plots.analysis.lost_fraction : The function behind this method.
        DatasetPlots.lost_fraction : The plot.

        Examples
        --------
        >>> orbits.plasma.analysis.lost_fraction(weight="weight")
        """
        from .analysis import lost_fraction

        return lost_fraction(self._dataset, weight=weight)

    def loss_map(
        self, *, x: str = "v_par", y: str | None = None, t=0, absB=None
    ) -> xr.Dataset:
        """Return each marker's initial phase-space position, whether it is lost, and when.

        Returns
        -------
        xarray.Dataset
            ``x``, ``y``, ``lost`` and ``loss_time`` over ``marker``.

        See Also
        --------
        plasma_plots.analysis.loss_map : The function behind this method.
        DatasetPlots.loss_map : The plot.

        Examples
        --------
        >>> orbits.plasma.analysis.loss_map(x="energy", y="pitch", absB=absB)
        """
        from .analysis import loss_map

        return loss_map(self._dataset, x=x, y=y, t=t, absB=absB)

    def energy_balance(
        self,
        *,
        energy,
        sources=None,
        sinks=None,
        cumulative: bool = False,
    ) -> xr.Dataset:
        """Return the energy balance of an open system, step by step, from these time series.

        Returns
        -------
        xarray.Dataset
            ``energy``, ``input``, ``output``, ``expected``, ``step_error``,
            ``relative_step_error`` and ``drift`` over ``t``.

        See Also
        --------
        plasma_plots.balance.energy_balance : The function behind this method.
        DatasetPlots.energy_balance : The plot.

        Examples
        --------
        >>> log.plasma.analysis.energy_balance(
        ...     energy="energy", sources="source", sinks="wall_loss"
        ... )
        """
        from .balance import energy_balance

        return energy_balance(
            self._dataset,
            energy=energy,
            sources=sources,
            sinks=sinks,
            cumulative=cumulative,
        )


class DatasetPlots:
    """Plots of one dataset, as ``dataset.plasma.plot.<kind>(...)``.

    Most of them are for an orbits product, with one ``(t, marker)`` variable per saved
    quantity; others plot the Dataset results of a spectral analysis.

    Examples
    --------
    >>> orbits.plasma.plot.trajectories()
    >>> orbits.plasma.plot.orbit_classification()
    """

    def __init__(self, dataset: xr.Dataset):
        self._dataset = dataset

    @with_backend
    def power_spectrum(self, *, backend: Backend | None = None, **options):
        """Plot the power of a ``time_fft`` Dataset.

        Parameters
        ----------
        **options
            The keyword options of :func:`plasma_plots.spectral_plots.plot_power_spectrum`,
            e.g. ``peaks=2``.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn artists; ``data`` holds the averaged ``"power"``
            and the found ``"peaks"``.

        See Also
        --------
        plasma_plots.spectral_plots.plot_power_spectrum : The function behind this method.
        ArrayAnalysis.time_fft : The Dataset to plot.

        Examples
        --------
        >>> phi.plasma.analysis.time_fft(detrend=True).plasma.plot.power_spectrum(
        ...     peaks=2
        ... )
        """
        from .spectral_plots import plot_power_spectrum

        return plot_power_spectrum(self._dataset, **options)

    @with_backend
    def cross_spectrum(
        self, *, omega_max: float | None = None, backend: Backend | None = None
    ):
        """Plot the magnitude, coherence and phase of a ``cross_spectrum`` Dataset.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn artists; ``data`` holds ``"peak_omega"`` and
            ``"peak_phase_deg"``.

        See Also
        --------
        plasma_plots.spectral_plots.plot_cross_spectrum : The function behind this method.
        ArrayAnalysis.cross_spectrum : The Dataset to plot.

        Examples
        --------
        >>> u.plasma.analysis.cross_spectrum(
        ...     b, dims="eta3"
        ... ).plasma.plot.cross_spectrum(omega_max=1.5)
        """
        from .spectral_plots import plot_cross_spectrum

        return plot_cross_spectrum(self._dataset, omega_max=omega_max)

    def _plasma_data(self, names=()) -> xr.Dataset:
        """This Dataset, with plasma-data's markers in plasma-plots' layout when they apply."""
        from .plasma_data import is_plasma_data, markers, plasma_data_kind

        if not is_plasma_data(self._dataset):
            return self._dataset
        layout = plasma_data_kind(self._dataset)
        if layout in ("output", "mapped-grid") and "sample" not in self._dataset.dims:
            return self._dataset
        if layout not in ("output", "mapped-grid", "beam-markers"):
            return self._dataset
        converted = markers(self._dataset)
        if all(name is None or name in converted for name in names):
            return converted
        return self._dataset

    @with_backend
    def trajectories(
        self,
        *,
        max_markers: int = 200,
        show_paths: bool | None = None,
        simplify: float | None = None,
        ax=None,
        backend: Backend | None = None,
    ):
        """Plot the three-dimensional paths of saved markers, for an ``orbits`` product.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the 3-D axes and the drawn artists.

        See Also
        --------
        plasma_plots.plotting.plot_marker_trajectories : The function behind this method.
        DatasetData.trajectories : The plotted markers, without plotting them.
        DatasetPlots.orbits_3d : Interactive PyVista orbit lines.

        Examples
        --------
        >>> orbits.plasma.plot.trajectories(max_markers=200)
        """
        from .plotting import plot_marker_trajectories

        return plot_marker_trajectories(
            self._plasma_data(),
            ax=ax,
            max_markers=max_markers,
            show_paths=show_paths,
            simplify=simplify,
        )

    @with_backend
    def scatter(
        self,
        *,
        x: str,
        y: str,
        color: str | None = None,
        ax=None,
        cmap=None,
        s: int = 8,
        color_at=None,
        background: xr.DataArray | None = None,
        background_options: dict | None = None,
        equal_aspect: bool | None = None,
        backend: Backend | None = None,
        **selection,
    ):
        """Scatter two marker variables, optionally colored by a third (e.g. density or a tracer).

        Remaining dimensions such as ``t`` are selected by keyword, exactly like
        :meth:`ArrayPlots.lineout`: an integer is a position (``-1`` the last), and a float is the
        nearest coordinate value. ``color_at`` colors by the values at another time (e.g. ``0``,
        the initial positions); ``background`` draws a field behind the markers.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn artists.

        See Also
        --------
        plasma_plots.plotting.plot_marker_scatter : The function behind this method.
        DatasetData.scatter : The selected markers, without plotting them.
        DatasetPlots.animation : The markers moving over time.

        Examples
        --------
        >>> markers.plasma.plot.scatter(x="x", y="y", color="density", t=-1)
        >>> markers.plasma.plot.scatter(x="x", y="y", color="tracer", color_at=0, t=-1)
        """
        from .plotting import plot_marker_scatter

        return plot_marker_scatter(
            self._plasma_data((x, y, color)),
            x=x,
            y=y,
            color=color,
            ax=ax,
            cmap=cmap,
            s=s,
            color_at=color_at,
            background=background,
            background_options=background_options,
            equal_aspect=equal_aspect,
            **selection,
        )

    @with_backend
    def orbit_classification(
        self,
        *,
        x: str = "v_par",
        y: str | None = None,
        v_par: str = "v_par",
        t=0,
        ax=None,
        s: int = 8,
        backend: Backend | None = None,
    ):
        """Plot markers in a phase-space plane, colored as passing, trapped or lost.

        By default initial ``v_par`` against ``mu``; for a guiding-center orbits product.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn artists; ``data["counts"]`` holds the number of
            markers per class.

        See Also
        --------
        plasma_plots.plotting.plot_orbit_classification : The function behind this method.
        DatasetData.orbit_classification : The plotted values, without plotting them.
        DatasetAnalysis.classify_orbits : The classification alone.

        Examples
        --------
        >>> orbits.plasma.plot.orbit_classification()
        >>> orbits.plasma.plot.orbit_classification(x="p_phi")
        """
        from .plotting import plot_orbit_classification

        return plot_orbit_classification(
            self._dataset, x=x, y=y, v_par=v_par, t=t, ax=ax, s=s
        )

    @with_backend
    def animation(
        self,
        *,
        x: str,
        y: str,
        color: str | None = None,
        color_at=None,
        background: xr.DataArray | None = None,
        background_options: dict | None = None,
        step: int = 1,
        max_frames: int | None = None,
        interval: int = 100,
        s: int = 8,
        cmap=None,
        trail: int | None = None,
        paths: bool = False,
        aspect="equal",
        backend: Backend | None = None,
    ):
        """Animate the markers moving over time, optionally over a field animated in sync.

        E.g. over an SPH density. Keep a reference to the returned animation.

        Parameters
        ----------
        backend : {"matplotlib", "plotly"}, optional
            Draw with Matplotlib, or as an interactive Plotly figure with a slider (in
            ``result.fig``; needs plotly, see :mod:`plasma_plots.plotly_backend`). Default: the
            one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        matplotlib.animation.FuncAnimation or PlotResult
            The animation; with ``backend="plotly"`` a result whose Plotly figure has a slider
            and Play/Pause buttons.

        See Also
        --------
        plasma_plots.plotting.animate_markers : The function behind this method.
        DatasetPlots.scatter : One frame, as a static plot.

        Examples
        --------
        >>> markers.plasma.plot.animation(
        ...     x="x", y="y", color="density", background=n, step=2
        ... )
        >>> orbits.plasma.plot.animation(
        ...     x="R",
        ...     y="z",
        ...     color="classification",
        ...     trail=300,
        ...     paths=True,
        ...     background=psi,
        ... )
        """
        from .plotting import animate_markers

        return animate_markers(
            self._plasma_data((x, y, color)),
            x=x,
            y=y,
            color=color,
            color_at=color_at,
            background=background,
            background_options=background_options,
            step=step,
            max_frames=max_frames,
            interval=interval,
            s=s,
            cmap=cmap,
            trail=trail,
            paths=paths,
            aspect=aspect,
        )

    @with_backend
    def paths(
        self,
        *,
        x: str = "x",
        y: str = "y",
        markers=6,
        near=None,
        background: xr.DataArray | None = None,
        background_options: dict | None = None,
        t=0,
        simplify: float | None = None,
        ax=None,
        backend: Backend | None = None,
    ):
        """Plot the paths of a few markers in a plane, with start and end markers.

        Optionally over a field (e.g. stream-function contour lines).

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn artists; ``data["markers"]`` holds the chosen
            markers.

        See Also
        --------
        plasma_plots.plotting.plot_marker_paths : The function behind this method.

        Examples
        --------
        >>> orbits.plasma.plot.paths(markers=4, background=psi.isel(t=0))
        """
        from .plotting import plot_marker_paths

        return plot_marker_paths(
            self._dataset,
            x=x,
            y=y,
            markers=markers,
            near=near,
            background=background,
            background_options=background_options,
            t=t,
            simplify=simplify,
            ax=ax,
        )

    @with_backend
    def poloidal(
        self,
        *,
        color_by: str | None = "classification",
        max_markers: int = 200,
        boundary: xr.DataArray | None = None,
        ax=None,
        backend: Backend | None = None,
    ):
        """Plot orbits projected onto the poloidal plane (``R`` against ``z``).

        By default colored as passing, trapped or lost.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn lines.

        See Also
        --------
        plasma_plots.plotting.plot_orbit_poloidal : The function behind this method.
        DatasetPlots.orbit_grid : One panel per marker.

        Examples
        --------
        >>> orbits.plasma.plot.poloidal(boundary=field)
        """
        from .plotting import plot_orbit_poloidal

        return plot_orbit_poloidal(
            self._dataset,
            color_by=color_by,
            max_markers=max_markers,
            boundary=boundary,
            ax=ax,
        )

    @with_backend
    def orbit_grid(
        self,
        *,
        markers=8,
        ncols: int = 4,
        boundary: xr.DataArray | None = None,
        backend: Backend | None = None,
    ):
        """Plot one small poloidal panel per marker, colored by orbit class.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn lines; ``data["markers"]`` holds the plotted
            markers.

        See Also
        --------
        plasma_plots.plotting.plot_orbit_grid : The function behind this method.
        DatasetPlots.poloidal : All orbits in one panel.

        Examples
        --------
        >>> orbits.plasma.plot.orbit_grid(markers=8, ncols=4, boundary=field)
        >>> orbits.plasma.plot.orbit_grid(markers=[3, 17, 42])
        """
        from .plotting import plot_orbit_grid

        return plot_orbit_grid(
            self._dataset, markers=markers, ncols=ncols, boundary=boundary
        )

    @with_backend
    def quantities(
        self,
        *,
        quantities=("v_par", "mu"),
        markers=6,
        drift_of=("mu",),
        backend: Backend | None = None,
    ):
        """Plot saved orbit quantities over time for a few markers.

        E.g. ``v_par`` bouncing, or the drift of the invariant ``mu``.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, one axes per quantity and the drawn lines.

        See Also
        --------
        plasma_plots.plotting.plot_orbit_quantities : The function behind this method.

        Examples
        --------
        >>> orbits.plasma.plot.quantities(markers=4)
        """
        from .plotting import plot_orbit_quantities

        return plot_orbit_quantities(
            self._dataset, quantities=quantities, markers=markers, drift_of=drift_of
        )

    def orbits_3d(
        self,
        *,
        color_by: str = "t",
        max_markers: int = 200,
        simplify: float | None = None,
        tube_radius: float | None = None,
        cmap=None,
        domain: xr.DataArray | None = None,
        title: str | None = None,
        plotter=None,
    ):
        """Draw PyVista 3-D orbit lines, colored by ``"t"``, ``"classification"`` or any variable.

        ``domain`` is a field whose boundary is drawn for context.

        Returns
        -------
        pyvista.Plotter
            The plotter with the orbits, not yet shown.

        See Also
        --------
        plasma_plots.pyvista_plots.pyvista_orbits : The function behind this method.
        DatasetPlots.trajectories : A static Matplotlib overview.

        Examples
        --------
        >>> orbits.plasma.plot.orbits_3d(
        ...     color_by="classification", domain=phi.isel(t=0)
        ... ).show()
        """
        from .pyvista_plots import pyvista_orbits

        return pyvista_orbits(
            self._dataset,
            color_by=color_by,
            max_markers=max_markers,
            simplify=simplify,
            tube_radius=tube_radius,
            cmap=cmap,
            domain=domain,
            title=title,
            plotter=plotter,
        )

    @with_backend
    def boundary_sections(
        self,
        *,
        planes: int | None = 5,
        ax=None,
        cmap="viridis",
        title: str | None = None,
        backend: Backend | None = None,
    ):
        """Plot this plasma surface's cross-sections in ``(R, Z)`` at several toroidal angles.

        For a surface of :func:`plasma_plots.from_boundary` (or the last surface of
        :func:`plasma_plots.from_desc`): the planes nearest to ``planes`` angles from 0 to half a
        field period, as ConStellaration draws its boundaries.

        Parameters
        ----------
        planes : int or None, optional
            The number of toroidal angles from 0 to ``π / nfp``; ``None`` for all of the
            Dataset's. Default: 5.
        ax : matplotlib.axes.Axes, optional
            The axes to draw into. Default: a new figure.
        cmap : str or matplotlib colormap, optional
            The colors of the planes. Default: ``"viridis"``.
        title : str, optional
            The axes title. Default: none.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes, one line per plane and ``data["surface"]``.

        See Also
        --------
        plasma_plots.coils.plot_boundary_sections : The function behind this method.

        Examples
        --------
        >>> plasma = plasma_plots.from_boundary(boundary)
        >>> plasma.plasma.plot.boundary_sections(planes=5)
        """
        from .coils import plot_boundary_sections

        return plot_boundary_sections(
            self._dataset, planes=planes, ax=ax, cmap=cmap, title=title
        )

    def coils_3d(
        self,
        *,
        color_by: str | None = None,
        color="#b87333",
        tube_radius: float | None = None,
        cmap=None,
        clim=None,
        surface=None,
        surface_opacity: float = 1.0,
        surface_cmap=None,
        surface_clim=None,
        title: str | None = None,
        plotter=None,
    ):
        """Draw stellarator coils as PyVista tubes, optionally around the plasma surface.

        For coils from :func:`plasma_plots.from_coilset`; ``color_by`` is a variable over
        ``coil`` or ``(coil, s)`` such as ``"current"`` or ``"curvature"``, ``surface`` the plasma
        (:func:`plasma_plots.from_boundary`, or a field on the last surface of
        :func:`plasma_plots.from_desc`).

        Returns
        -------
        pyvista.Plotter
            The plotter with the coils, not yet shown.

        See Also
        --------
        plasma_plots.pyvista_plots.pyvista_coils : The function behind this method.

        Examples
        --------
        >>> coils.plasma.plot.coils_3d(color_by="curvature", surface=plasma).show()
        """
        from .pyvista_plots import pyvista_coils

        return pyvista_coils(
            self._dataset,
            color_by=color_by,
            color=color,
            tube_radius=tube_radius,
            cmap=cmap,
            clim=clim,
            surface=surface,
            surface_opacity=surface_opacity,
            surface_cmap=surface_cmap,
            surface_clim=surface_clim,
            title=title,
            plotter=plotter,
        )

    @with_backend
    def poincare(
        self,
        *,
        coords: str = "physical",
        color_by: str | None = "line",
        s: float = 3.0,
        cmap=None,
        islands: bool = False,
        boundary: xr.DataArray | None = None,
        max_lines: int | None = None,
        ax=None,
        title: str | None = None,
        backend: Backend | None = None,
        **classification,
    ):
        """Plot the Poincaré section of these traced field lines.

        Parameters
        ----------
        islands : bool, optional
            Label the island chains with their ``n/m`` and widths. Default: False.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the scatters; ``data`` holds the section and, with
            ``islands``, the chains and the classification.

        See Also
        --------
        plasma_plots.fieldline_plots.plot_poincare : The function behind this method.
        DatasetData.poincare : The punctures, without plotting them.
        DatasetAnalysis.islands : The island chains alone.

        Examples
        --------
        >>> lines.plasma.plot.poincare(color_by="iota")
        >>> lines.plasma.plot.poincare(color_by="classification", islands=True)
        """
        from .fieldline_plots import plot_poincare

        return plot_poincare(
            self._dataset,
            coords=coords,
            color_by=color_by,
            s=s,
            cmap=cmap,
            islands_=islands,
            boundary=boundary,
            max_lines=max_lines,
            ax=ax,
            title=title,
            **classification,
        )

    @with_backend
    def field_lines(
        self,
        *,
        plane: str = "RZ",
        color_by: str | None = "line",
        max_lines: int = 200,
        cmap=None,
        boundary: xr.DataArray | None = None,
        ax=None,
        title: str | None = None,
        backend: Backend | None = None,
    ):
        """Plot these traced field lines projected onto a plane, or in 3-D.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the lines.

        See Also
        --------
        plasma_plots.fieldline_plots.plot_field_lines : The function behind this method.
        DatasetPlots.poincare : Their punctures of a poloidal plane.

        Examples
        --------
        >>> lines.plasma.plot.field_lines(plane="RZ", color_by="iota")
        >>> lines.plasma.plot.field_lines(plane="3d", max_lines=20)
        """
        from .fieldline_plots import plot_field_lines

        return plot_field_lines(
            self._dataset,
            plane=plane,
            color_by=color_by,
            max_lines=max_lines,
            cmap=cmap,
            boundary=boundary,
            ax=ax,
            title=title,
        )

    @with_backend
    def footprint(
        self,
        *,
        log: bool = True,
        s: float = 14.0,
        cmap=None,
        ax=None,
        title: str | None = None,
        backend: Backend | None = None,
    ):
        """Plot where these open field lines leave the grid, colored by connection length.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the scatter; ``data["footprint"]`` holds the exit points.

        See Also
        --------
        plasma_plots.fieldline_plots.plot_footprint : The function behind this method.
        DatasetData.footprint : The exit points, without plotting them.
        DatasetPlots.connection_length : The connection lengths over the seeds.

        Examples
        --------
        >>> edge.plasma.plot.footprint()
        """
        from .fieldline_plots import plot_footprint

        return plot_footprint(
            self._dataset, log=log, s=s, cmap=cmap, ax=ax, title=title
        )

    @with_backend
    def connection_length(
        self,
        *,
        log: bool = True,
        cmap=None,
        s: float = 14.0,
        ax=None,
        title: str | None = None,
        backend: Backend | None = None,
    ):
        """Plot the connection length of each field line over its seed.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the mesh or scatter; ``data["connection_length"]``.

        See Also
        --------
        plasma_plots.fieldline_plots.plot_connection_length : The function behind this method.
        DatasetAnalysis.seed_grid : The values over the seed grid.

        Examples
        --------
        >>> edge.plasma.plot.connection_length()
        """
        from .fieldline_plots import plot_connection_length

        return plot_connection_length(
            self._dataset, log=log, cmap=cmap, s=s, ax=ax, title=title
        )

    @with_backend
    def weight_histogram(
        self,
        *,
        weight: str = "weight",
        t=-1,
        bins: int = 50,
        log: bool = True,
        density: bool = True,
        ax=None,
        title: str | None = None,
        backend: Backend | None = None,
    ):
        """Plot the distribution of the marker weights at one or several times.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and one outline per time; ``data["statistics"]``.

        See Also
        --------
        plasma_plots.plotting.plot_weight_histogram : The function behind this method.
        DatasetAnalysis.weight_statistics : The numbers.

        Examples
        --------
        >>> orbits.plasma.plot.weight_histogram(t=[0, 0.5, -1])
        """
        from .plotting import plot_weight_histogram

        return plot_weight_histogram(
            self._dataset,
            weight=weight,
            t=t,
            bins=bins,
            log=log,
            density=density,
            ax=ax,
            title=title,
        )

    @with_backend
    def marker_density(
        self,
        *,
        x: str = "eta1",
        weight: str | None = "weight",
        against: xr.DataArray | None = None,
        bins: int = 32,
        normalize: bool = True,
        ax=None,
        title: str | None = None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot where the markers are against what they represent, along one coordinate.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the lines; ``data`` holds the densities.

        See Also
        --------
        plasma_plots.plotting.plot_marker_density : The function behind this method.
        DatasetAnalysis.marker_density : The binned densities.

        Examples
        --------
        >>> orbits.plasma.plot.marker_density(
        ...     x="eta1", against=n.isel(eta2=0, eta3=0), t=-1
        ... )
        """
        from .plotting import plot_marker_density

        return plot_marker_density(
            self._dataset,
            x=x,
            weight=weight,
            against=against,
            bins=bins,
            normalize=normalize,
            ax=ax,
            title=title,
            **selection,
        )

    @with_backend
    def lost_fraction(
        self,
        *,
        weight: str | None = None,
        percent: bool = True,
        ax=None,
        title: str | None = None,
        backend: Backend | None = None,
    ):
        """Plot the fraction of markers lost from the domain, against time.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the line; ``data["lost_fraction"]``.

        See Also
        --------
        plasma_plots.plotting.plot_lost_fraction : The function behind this method.
        DatasetAnalysis.lost_fraction : The fraction alone.

        Examples
        --------
        >>> orbits.plasma.plot.lost_fraction(weight="weight")
        """
        from .plotting import plot_lost_fraction

        return plot_lost_fraction(
            self._dataset, weight=weight, percent=percent, ax=ax, title=title
        )

    @with_backend
    def loss_map(
        self,
        *,
        x: str = "v_par",
        y: str | None = None,
        t=0,
        absB=None,
        ax=None,
        s: int = 10,
        cmap=None,
        title: str | None = None,
        backend: Backend | None = None,
    ):
        """Plot which markers are lost, over their initial phase-space position, colored by when.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the scatters; ``data["losses"]``.

        See Also
        --------
        plasma_plots.plotting.plot_loss_map : The function behind this method.
        DatasetData.loss_map : The values, without plotting them.
        DatasetPlots.orbit_classification : Passing, trapped and lost markers.

        Examples
        --------
        >>> orbits.plasma.plot.loss_map(x="energy", y="pitch", absB=absB)
        """
        from .plotting import plot_loss_map

        return plot_loss_map(
            self._dataset, x=x, y=y, t=t, absB=absB, ax=ax, s=s, cmap=cmap, title=title
        )

    @with_backend
    def phase_space(
        self,
        *,
        x: str,
        v: str,
        kind: Literal["scatter", "histogram"] = "scatter",
        species: str | None = None,
        color: str | None = None,
        weight: str | None = None,
        bins=64,
        log: bool = False,
        ax=None,
        s: float = 4,
        alpha: float = 0.6,
        max_markers: int | None = 20_000,
        cmap=None,
        title: str | None = None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot the markers in phase space, a position against a velocity.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes, the points or mesh, and for a histogram
            ``data["histogram"]``.

        See Also
        --------
        plasma_plots.phase_space.plot_phase_space : The function behind this method.
        DatasetData.phase_space : The histogram, without plotting it.
        DatasetPlots.scatter : Any two variables, colored by a third.

        Examples
        --------
        >>> markers.plasma.plot.phase_space(x="x", v="vx", species="species", t=-1)
        >>> markers.plasma.plot.phase_space(
        ...     x="x", v="vx", kind="histogram", log=True, t=0
        ... )
        """
        from .phase_space import plot_phase_space

        return plot_phase_space(
            self._plasma_data((x, v, species, color, weight)),
            x=x,
            v=v,
            kind=kind,
            species=species,
            color=color,
            weight=weight,
            bins=bins,
            log=log,
            ax=ax,
            s=s,
            alpha=alpha,
            max_markers=max_markers,
            cmap=cmap,
            title=title,
            **selection,
        )

    @with_backend
    def variables(
        self,
        names=None,
        *,
        cols: int | None = None,
        x: str | None = None,
        y: str | None = None,
        logy: bool = False,
        title: str | None = None,
        backend: Backend | None = None,
        **selection,
    ):
        """Plot every variable of this Dataset in a grid of panels, as a profile or a slice each.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the array of axes and ``data["results"]``, the result of each panel.

        See Also
        --------
        plasma_plots.charts.plot_variables : The function behind this method.

        Examples
        --------
        >>> state.plasma.plot.variables(t=-1)
        >>> state.plasma.plot.variables(["n", "T"], cols=1, t=0.5)
        """
        from .charts import plot_variables

        return plot_variables(
            self._dataset,
            names,
            cols=cols,
            x=x,
            y=y,
            logy=logy,
            title=title,
            **selection,
        )

    def density(
        self,
        *,
        x: str | None = None,
        over: str = "t",
        species: str | None = None,
        at=None,
        logy: bool = True,
        **selection,
    ):
        """Plot the density profile of each species of a plasma-data run.

        The other spatial dimensions are averaged, or selected with ``**selection`` (e.g.
        ``y=0``), so a 2-D run gives the profile along ``x`` averaged over ``y``.

        Parameters
        ----------
        x : str, optional
            The dimension along the profile. Default: the first spatial one.
        over : str, optional
            The dimension drawn as profiles. Default: ``"t"``.
        species : str, optional
            One species by name. Default: one panel per species.
        at : sequence, optional
            The values of ``over`` drawn, as in :func:`plasma_plots.plotting.plot_profiles`.
        logy : bool, optional
            Logarithmic density axis. Default: ``True``.
        **selection
            Dimensions to select before drawing, e.g. ``y=0``.

        Returns
        -------
        plasma_plots.figures.Figure
            One panel per species; ``fig.save(...)`` writes it.

        See Also
        --------
        plasma_plots.plasma_data.plot_density : The function behind this method.
        DatasetPlots.overview : Density, fields and scalars in one figure.

        Examples
        --------
        >>> run.plasma.plot.density(x="x")
        """
        from .plasma_data import plot_density

        return plot_density(
            self._dataset,
            x=x,
            over=over,
            species=species,
            at=at,
            logy=logy,
            **selection,
        )

    def fields(
        self,
        *,
        x: str | None = None,
        y: str | None = None,
        t=-1,
        **selection,
    ):
        """Plot every 2-D field of a plasma-data run at one time, one panel each.

        Parameters
        ----------
        x, y : str, optional
            The dimensions to draw. Default: the first two spatial ones.
        t : int or float, optional
            The record to draw (an integer is a position, ``-1`` the last). Default: the last.
        **selection
            Dimensions to select before drawing, e.g. ``z=0`` for a 3-D run.

        Returns
        -------
        plasma_plots.figures.Figure
            One panel per field.

        See Also
        --------
        plasma_plots.plasma_data.plot_fields : The function behind this method.
        DatasetPlots.overview : Density, fields and scalars in one figure.

        Examples
        --------
        >>> run.plasma.plot.fields(x="x", y="y", t=-1)
        """
        from .plasma_data import plot_fields

        return plot_fields(self._dataset, x=x, y=y, t=t, **selection)

    def scalars(self):
        """Plot every scalar and time-only variable of a plasma-data run.

        Returns
        -------
        plasma_plots.figures.Figure
            One time-series panel per variable, or a breakdown of dimensionless scalars.

        See Also
        --------
        plasma_plots.plasma_data.plot_scalars : The function behind this method.
        DatasetPlots.overview : Density, fields and scalars in one figure.

        Examples
        --------
        >>> run.plasma.plot.scalars()
        """
        from .plasma_data import plot_scalars

        return plot_scalars(self._dataset)

    def overview(
        self,
        *,
        x: str | None = None,
        y: str | None = None,
        t=-1,
        at=None,
        **selection,
    ):
        """A plasma-data run at a glance: density profiles, fields and scalar series.

        Parameters
        ----------
        x, y : str, optional
            The profile and slice dimensions. Default: the first two spatial ones.
        t : int or float, optional
            The field record. Default: the last.
        at : sequence, optional
            The records of the density profiles.
        **selection
            Dimensions to select before drawing.

        Returns
        -------
        plasma_plots.figures.Figure
            The figure; ``fig.save(...)`` writes it.

        See Also
        --------
        plasma_plots.plasma_data.plot_overview : The function behind this method.
        DatasetPlots.density, DatasetPlots.fields, DatasetPlots.scalars : The parts.

        Examples
        --------
        >>> run.plasma.plot.overview()
        """
        from .plasma_data import plot_overview

        return plot_overview(self._dataset, x=x, y=y, t=t, at=at, **selection)

    @with_backend
    def breakdown(
        self,
        *,
        ax=None,
        sort: bool = False,
        total: bool = False,
        annotate: bool = True,
        scale: float = 1.0,
        color=None,
        title: str | None = None,
        xlabel: str | None = None,
        backend: Backend | None = None,
    ):
        """Draw this Dataset's scalar variables as horizontal bars, e.g. the power per component.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes, the bars and ``data["values"]``.

        See Also
        --------
        plasma_plots.charts.plot_breakdown : The function behind this method.

        Examples
        --------
        >>> deposited.plasma.plot.breakdown(sort=True, total=True)
        """
        from .charts import plot_breakdown

        return plot_breakdown(
            self._dataset,
            ax=ax,
            sort=sort,
            total=total,
            annotate=annotate,
            scale=scale,
            color=color,
            title=title,
            xlabel=xlabel,
        )

    @with_backend
    def cross_sections(
        self,
        *,
        ax=None,
        reference=None,
        markers: bool = True,
        logx: bool = True,
        logy: bool = True,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        backend: Backend | None = None,
    ):
        """Plot this Dataset's cross sections over energy, one line per variable.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn lines.

        See Also
        --------
        plasma_plots.charts.plot_cross_sections : The function behind this method.

        Examples
        --------
        >>> catalogue.plasma.plot.cross_sections()
        """
        from .charts import plot_cross_sections

        return plot_cross_sections(
            self._dataset,
            ax=ax,
            reference=reference,
            markers=markers,
            logx=logx,
            logy=logy,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
        )

    @with_backend
    def roofline(
        self,
        *,
        compute,
        bandwidth,
        arrows=None,
        ax=None,
        xlim=None,
        ylim=None,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        backend: Backend | None = None,
    ):
        """Plot this Dataset's measured codes against a machine's roofline.

        The Dataset has a ``case`` dimension with ``intensity`` and ``performance``, and
        optionally ``intensity_low`` and ``intensity_high``.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn ceilings and points.

        See Also
        --------
        plasma_plots.charts.plot_roofline : The function behind this method.

        Examples
        --------
        >>> cases.plasma.plot.roofline(
        ...     compute={"FP64 peak": 80.6}, bandwidth={"DRAM": 33.0}
        ... )
        """
        from .charts import plot_roofline

        return plot_roofline(
            self._dataset,
            compute=compute,
            bandwidth=bandwidth,
            arrows=arrows,
            ax=ax,
            xlim=xlim,
            ylim=ylim,
            title=title,
            xlabel=xlabel,
            ylabel=ylabel,
        )

    @with_backend
    def energy_balance(
        self,
        *,
        energy,
        sources=None,
        sinks=None,
        cumulative: bool = False,
        tolerance: float | None = None,
        show_terms: bool = True,
        title: str | None = None,
        backend: Backend | None = None,
    ):
        """Plot the energy balance of an open system: the energy, its sources and losses, the error.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            As :func:`plasma_plots.balance.plot_energy_balance`.

        See Also
        --------
        plasma_plots.balance.plot_energy_balance : The function behind this method.
        DatasetAnalysis.energy_balance : The numbers.

        Examples
        --------
        >>> log.plasma.plot.energy_balance(
        ...     energy="energy", sources="source", sinks="wall_loss", tolerance=1e-10
        ... )
        """
        from .balance import plot_energy_balance

        return plot_energy_balance(
            self._dataset,
            energy=energy,
            sources=sources,
            sinks=sinks,
            cumulative=cumulative,
            tolerance=tolerance,
            show_terms=show_terms,
            title=title,
        )


class DatasetData:
    """The data behind each plot in :class:`DatasetPlots`, without rendering it.

    Examples
    --------
    >>> markers.plasma.data.scatter(x="x", y="y", t=-1).to_dataframe()
    """

    def __init__(self, dataset: xr.Dataset):
        self._dataset = dataset

    def trajectories(self, *, max_markers: int = 200) -> xr.Dataset:
        """Return the marker-position subset :meth:`DatasetPlots.trajectories` would plot.

        Returns
        -------
        xarray.Dataset
            The orbits of the first ``max_markers`` markers.

        Raises
        ------
        ValueError
            If the orbits lack ``x``, ``y`` or ``z``, or a ``marker`` dimension.

        See Also
        --------
        DatasetPlots.trajectories : The plot of these markers.

        Examples
        --------
        >>> markers.plasma.data.trajectories(max_markers=50)
        """
        from .plotting import prepare_orbits

        return prepare_orbits(
            self._dataset, max_markers=max_markers, required=("x", "y", "z")
        )

    def markers(
        self,
        *,
        snapshot: int | float | None = None,
        species: str | None = None,
    ) -> xr.Dataset:
        """Return plasma-data's marker samples in plasma-plots' marker layout.

        The output layout's ``sample_x``, ``sample_vx``, ``sample_weight`` and ``sample_id``
        on ``(t, species, sample)`` become ``x``, ``vx``, ``weighting`` and ``id`` on
        ``(t, marker)``, with ``species`` as a variable and the NaN-padded rows dropped; the
        beam markers' ``position``/``velocity`` on ``component`` become ``x``, ``y``,
        ``z``/``vx``, ``vy``, ``vz``.

        Parameters
        ----------
        snapshot : int or float, optional
            Select one record of ``t`` at the conversion (an integer is a position, ``-1``
            the last; a float the nearest value). Default: keep every record.
        species : str, optional
            One species of the output layout by name. Default: all of them.

        Returns
        -------
        xarray.Dataset
            The markers over ``marker`` (and ``t`` for the samples).

        Raises
        ------
        ValueError
            If the Dataset has no plasma-data marker samples or beam markers.

        See Also
        --------
        plasma_plots.plasma_data.markers : The function behind this method.
        DatasetPlots.phase_space : The phase-space plot of these markers.

        Examples
        --------
        >>> run.plasma.data.markers(snapshot=-1).plasma.plot.phase_space(
        ...     x="x", v="vx", species="species", t=-1
        ... )
        """
        from .plasma_data import markers

        return markers(self._dataset, snapshot=snapshot, species=species)

    def scatter(
        self, *, x: str, y: str, color: str | None = None, color_at=None, **selection
    ) -> xr.Dataset:
        """Return the per-marker positions and colors :meth:`DatasetPlots.scatter` would plot.

        ``.to_dataframe()`` hands them straight to e.g. Plotly Express.

        Returns
        -------
        xarray.Dataset
            ``x``, ``y`` and ``color`` over ``marker``.

        See Also
        --------
        plasma_plots.plotting.prepare_marker_scatter : The function behind this method.
        DatasetPlots.scatter : The plot of these markers.

        Examples
        --------
        >>> markers.plasma.data.scatter(
        ...     x="x", y="y", color="density", t=-1
        ... ).to_dataframe()
        >>> # colored by the start
        >>> markers.plasma.data.scatter(x="x", y="y", color="x", color_at=0, t=-1)
        """
        from .plotting import prepare_marker_scatter

        return prepare_marker_scatter(
            self._dataset, x=x, y=y, color=color, color_at=color_at, **selection
        )

    def orbit_classification(
        self, *, x: str = "v_par", y: str | None = None, v_par: str = "v_par", t=0
    ) -> xr.Dataset:
        """Return the per-marker ``x``, ``y`` and ``classification`` that orbit_classification plots.

        The values :meth:`DatasetPlots.orbit_classification` would plot.

        Returns
        -------
        xarray.Dataset
            ``x``, ``y`` and ``classification`` over ``marker``.

        See Also
        --------
        DatasetPlots.orbit_classification : The plot of these values.
        plasma_plots.plotting.prepare_orbit_classification : The function that prepares them.

        Examples
        --------
        >>> orbits.plasma.data.orbit_classification(x="p_phi")
        """
        from .plotting import prepare_orbit_classification

        return prepare_orbit_classification(self._dataset, x=x, y=y, v_par=v_par, t=t)

    def poincare(self, *, angle: float | None = None) -> xr.Dataset:
        """Return the punctures :meth:`DatasetPlots.poincare` would plot.

        Returns
        -------
        xarray.Dataset
            The punctures over ``(puncture, line)``.

        See Also
        --------
        plasma_plots.fieldlines.poincare_section : The function behind this method.
        DatasetPlots.poincare : The plot of these punctures.

        Examples
        --------
        >>> lines.plasma.data.poincare().to_dataframe()
        """
        from .fieldlines import poincare_section

        return poincare_section(self._dataset, angle=angle)

    def footprint(self) -> xr.Dataset:
        """Return the exit points :meth:`DatasetPlots.footprint` would plot.

        Returns
        -------
        xarray.Dataset
            The exit points over ``line``, with the connection lengths.

        See Also
        --------
        plasma_plots.fieldlines.footprint : The function behind this method.
        DatasetPlots.footprint : The plot of these points.

        Examples
        --------
        >>> edge.plasma.data.footprint()
        """
        from .fieldlines import footprint

        return footprint(self._dataset)

    def loss_map(
        self, *, x: str = "v_par", y: str | None = None, t=0, absB=None
    ) -> xr.Dataset:
        """Return the per-marker values :meth:`DatasetPlots.loss_map` would plot.

        Returns
        -------
        xarray.Dataset
            ``x``, ``y``, ``lost`` and ``loss_time`` over ``marker``.

        See Also
        --------
        plasma_plots.analysis.loss_map : The function behind this method.
        DatasetPlots.loss_map : The plot of these values.

        Examples
        --------
        >>> orbits.plasma.data.loss_map(x="energy", y="pitch", absB=absB)
        """
        from .analysis import loss_map

        return loss_map(self._dataset, x=x, y=y, t=t, absB=absB)

    def phase_space(
        self,
        *,
        x: str,
        v: str,
        weight: str | None = None,
        bins=64,
        limits=None,
        density: bool = False,
        **selection,
    ) -> xr.DataArray:
        """Return the 2-D histogram :meth:`DatasetPlots.phase_space` draws with ``kind="histogram"``.

        Returns
        -------
        xarray.DataArray
            The summed weights over ``x`` and ``v``.

        See Also
        --------
        plasma_plots.phase_space.phase_space_histogram : The function behind this method.
        DatasetPlots.phase_space : The plot of this histogram.

        Examples
        --------
        >>> f = markers.plasma.data.phase_space(x="x", v="vx", bins=(128, 64), t=-1)
        """
        from .phase_space import phase_space_histogram

        return phase_space_histogram(
            self._dataset,
            x=x,
            v=v,
            weight=weight,
            bins=bins,
            limits=limits,
            density=density,
            **selection,
        )


@xr.register_dataset_accessor("plasma")
class PlasmaDatasetAccessor:
    """Struphy diagnostics of one dataset, e.g. an ``orbits`` product: ``dataset.plasma.plot``.

    Also ``dataset.plasma.analysis`` and ``dataset.plasma.data``. Registered on every
    ``xarray.Dataset`` when ``plasma_plots`` is imported. A GVEC evaluation is read in
    plasma-plots' conventions first (see :func:`plasma_plots.gvec.from_gvec`).

    Examples
    --------
    >>> orbits.plasma.plot.trajectories()
    >>> orbits.plasma.analysis.classify_orbits()
    """

    def __init__(self, dataset: xr.Dataset):
        from .gvec import from_gvec, is_gvec
        from .plasma_data import from_plasma_data, is_plasma_data

        if is_gvec(dataset):
            self._dataset = from_gvec(dataset)
        elif is_plasma_data(dataset):
            self._dataset = from_plasma_data(dataset)
        else:
            self._dataset = dataset

    @property
    def plot(self) -> "DatasetPlots":
        """Plots of this dataset, e.g. ``orbits.plasma.plot.trajectories()``."""
        return DatasetPlots(self._dataset)

    @property
    def data(self) -> "DatasetData":
        """The data behind each plot, without rendering it: ``orbits.plasma.data.scatter(...)``."""
        return DatasetData(self._dataset)

    @property
    def analysis(self) -> "DatasetAnalysis":
        """Diagnostics of this dataset, e.g. ``orbits.plasma.analysis.classify_orbits()``."""
        return DatasetAnalysis(self._dataset)


class SliceView:
    """A configured array view, shared by static, interactive and exported plots.

    Construct with ``array.plasma.plot.view(...)`` (:meth:`ArrayPlots.view`), which sets its
    selection and rendering options. Configuration does not create figures or copy the
    underlying array.

    Examples
    --------
    >>> view = phi.plasma.plot.view(
    ...     x="eta1", y="eta2", cmap="RdBu_r", symmetric=True
    ... )
    >>> view.slice(t=-1)
    >>> view.animation(step=2)
    """

    def __init__(self, array, coordinates, selection, options):
        self._array = array
        self._coordinates = dict(coordinates)
        self._selection = dict(selection)
        self._options = dict(options)

    def _view(self, **selection):
        return ArrayPlots(self._array)._view(
            **self._coordinates, selection={**self._selection, **selection}
        )

    @with_backend
    def slice(self, *, ax=None, backend: Backend | None = None, **selection):
        """Draw a snapshot, e.g. ``view.slice(t=-1)``.

        With ``shared_clim``, the color limits come from all of the view's data, so the snapshot
        uses the same scale as its panels, animation and exported frames.

        Parameters
        ----------
        **selection
            Further dimensions to select, e.g. ``t=-1``, in addition to (or overriding) the
            view's own selection: an integer is a position, a float the nearest coordinate
            value.
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the axes and the drawn mesh.

        See Also
        --------
        plasma_plots.plotting.plot_slice : The function behind this method.

        Examples
        --------
        >>> view.slice(t=-1)
        """
        # Resolve shared limits before selecting a single snapshot, so it uses
        # the same scale as panels, animation and export of this configured view.
        from .mpi import SkippedPlot, mpi_rank
        from .plotting import _SliceRenderer, plot_slice

        rank = mpi_rank()
        if rank:  # skip the limits over the whole sweep too
            return SkippedPlot("SliceView.slice", rank)
        options = dict(self._options)
        if options["shared_clim"]:
            renderer = _SliceRenderer(self._array, self._view(), **options)
            options.update(zip(("vmin", "vmax"), renderer.limits))
        return plot_slice(self._array, view=self._view(**selection), ax=ax, **options)

    @with_backend
    def panels(self, *, nrows=3, ncols=4, backend: Backend | None = None):
        """Draw snapshots spread evenly along the sweep.

        Parameters
        ----------
        backend : {"matplotlib", "plotly", "tikz"}, optional
            Draw with Matplotlib, as an interactive Plotly figure, or as TikZ/pgfplots code for
            LaTeX (in ``result.fig``; needs plotly or maxplotlib, see
            :mod:`plasma_plots.plotly_backend` and :mod:`plasma_plots.tikz_backend`). Default:
            the one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        PlotResult
            The figure, the array of axes and the drawn meshes.

        See Also
        --------
        plasma_plots.plotting.plot_panels : The function behind this method.

        Examples
        --------
        >>> view.panels(nrows=2, ncols=3)
        """
        from .plotting import plot_panels

        return plot_panels(
            self._array, view=self._view(), nrows=nrows, ncols=ncols, **self._options
        )

    @with_backend
    def viewer(self, *, backend: Backend | None = None):
        """Create a viewer with sliders for the unselected dimensions.

        Keep a reference to the returned viewer.

        Parameters
        ----------
        backend : {"matplotlib", "plotly"}, optional
            Draw with Matplotlib, or as an interactive Plotly figure with a slider (in
            ``result.fig``; needs plotly, see :mod:`plasma_plots.plotly_backend`). Default: the
            one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        plasma_plots.plotting.InteractiveSliceViewer or PlotResult
            The viewer, with this view's rendering options; with ``backend="plotly"`` a result
            whose Plotly figure has one slider (one unselected dimension at most).

        See Also
        --------
        plasma_plots.plotting.InteractiveSliceViewer : The viewer class.
        """
        from .plotting import InteractiveSliceViewer

        return InteractiveSliceViewer(self._array, view=self._view(), **self._options)

    @with_backend
    def animation(
        self,
        *,
        interval=100,
        step=1,
        max_frames=None,
        alongside=None,
        backend: Backend | None = None,
    ):
        """Create a Matplotlib animation using this view's rendering options.

        Keep a reference to the returned animation.

        Parameters
        ----------
        alongside : list of xarray.DataArray, optional
            Further arrays with the same dimensions, animated side by side in sync, each with
            its own color limits.
        backend : {"matplotlib", "plotly"}, optional
            Draw with Matplotlib, or as an interactive Plotly figure with a slider (in
            ``result.fig``; needs plotly, see :mod:`plasma_plots.plotly_backend`). Default: the
            one set with :func:`plasma_plots.set_backend`, ``"matplotlib"`` unless changed.

        Returns
        -------
        matplotlib.animation.FuncAnimation or PlotResult
            The animation; with ``backend="plotly"`` a result whose Plotly figure has a slider
            and Play/Pause buttons.

        See Also
        --------
        plasma_plots.plotting.animate_slices : The function behind this method.
        plasma_plots.plotting.animate_fields : The function used with ``alongside``.

        Examples
        --------
        >>> view.animation(step=2)
        """
        from .plotting import animate_fields, animate_slices

        if alongside:
            return animate_fields(
                [self._array, *alongside],
                view=self._view(),
                interval=interval,
                step=step,
                max_frames=max_frames,
                **self._options,
            )
        return animate_slices(
            self._array,
            view=self._view(),
            interval=interval,
            step=step,
            max_frames=max_frames,
            **self._options,
        )

    def save_frames(self, directory, *, step=1, prefix="frame", dpi=110):
        """Export PNG frames using this view's rendering options.

        Returns
        -------
        list of str
            The paths of the written files.

        See Also
        --------
        plasma_plots.plotting.save_frames : The function behind this method.

        Examples
        --------
        >>> view.save_frames("frames")
        """
        from .plotting import save_frames

        return save_frames(
            self._array,
            directory,
            view=self._view(),
            step=step,
            prefix=prefix,
            dpi=dpi,
            **self._options,
        )


def _complete_docstrings():
    """Give every accessor method the parameter docs it inherits, so ``help()`` shows them all, and
    let every accessor print a menu of its methods."""
    from ._docs import add_menu, complete_class

    for cls in (
        ArrayPlots,
        ArrayAnalysis,
        ArrayData,
        SliceView,
        DatasetPlots,
        DatasetAnalysis,
        DatasetData,
    ):
        complete_class(cls)
        add_menu(cls)
    add_menu(PlasmaAccessor)
    add_menu(PlasmaDatasetAccessor)


_complete_docstrings()
