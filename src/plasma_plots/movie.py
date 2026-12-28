"""Movies of a simulation: the fields of a mesh at several times, and its patches.

A :class:`Movie` is filled while the simulation runs, one frame per :meth:`Movie.add`. Then
:meth:`Movie.play` animates a field, with the outlines of the patches that moved along with it, and
:meth:`Movie.picture` draws one frame without axes, e.g. for the card of a gallery page.

The mesh is any object with ``to_xarray(level=, fields=, composite=True)``, which returns the
fields on the uniform grid of one level, and ``corners()``, which returns the ``(n, 4)`` boxes of
its patches, such as patchwork's ``AMRHierarchy``. A simulation on one uniform grid adds its
``xarray`` data instead.

Examples
--------
>>> movie = Movie("density", level=3)
>>> for time in times:
...     advance(mesh, time)
...     movie.add(time, mesh)
>>> movie.play(cmap="magma", title="Density")
"""

from __future__ import annotations

import io

import numpy as np
import xarray as xr

from .mpi import rank_zero

#: How the patches are outlined, unless ``overlays`` says otherwise.
OUTLINES = {"cell_label": "patches", "cell_color": "#9aa4aecc", "cell_linewidth": 0.5}


class Movie:
    """The fields of a mesh at several times, on one uniform grid, and its patches.

    Parameters
    ----------
    *fields : str
        The names of the fields to keep. Default: all.
    level : int, optional
        The refinement level whose grid the fields are put on; it stays the same while the mesh
        changes. Needed for a mesh, not for ``xarray`` data.

    Attributes
    ----------
    times : list of float
        The time of each frame.
    frames : list of xarray.Dataset
        The fields of each frame.
    patches : list of numpy.ndarray
        The ``(n, 4)`` boxes ``(x0, y0, x1, y1)`` of the patches in each frame; empty for a movie
        of ``xarray`` data.

    See Also
    --------
    plasma_plots.amr.animate_amr : A mesh over time, with one value per leaf.

    Examples
    --------
    >>> movie = Movie("density", "light", level=2)
    >>> movie.add(0.0, mesh)
    >>> data = movie.dataset()
    >>> movie.play(data.light / data.density, title="Share of light gas")
    """

    def __init__(self, *fields: str, level: int | None = None):
        self.fields, self.level = list(fields), level
        self.times: list[float] = []
        self.frames: list[xr.Dataset] = []
        self.patches: list[np.ndarray] = []

    def add(self, time: float, mesh) -> None:
        """Add a frame.

        Under MPI every rank calls it, as ``to_xarray`` collects the fields of all ranks.

        Parameters
        ----------
        time : float
            The time of the frame.
        mesh : object
            The mesh with its fields (see :mod:`plasma_plots.movie`), or an ``xarray.Dataset`` or
            named ``xarray.DataArray`` on the same grid in every frame.

        Raises
        ------
        ValueError
            If the movie has no ``level`` for a mesh, or mixes meshes with ``xarray`` data.
        """
        plain = isinstance(mesh, (xr.Dataset, xr.DataArray))
        if self.times and plain == bool(self.patches):
            raise ValueError("a movie is made of meshes or of xarray data, not of both")
        if plain:
            data = mesh.to_dataset() if isinstance(mesh, xr.DataArray) else mesh
            frame = (data[self.fields] if self.fields else data).copy(deep=True)
        else:
            if self.level is None:
                raise ValueError("a movie of a mesh needs a level: Movie(..., level=)")
            fields = self.fields or None
            frame = mesh.to_xarray(level=self.level, fields=fields, composite=True)
            self.patches.append(np.asarray(mesh.corners()))
        self.frames.append(frame)
        self.times.append(float(time))

    def dataset(self) -> xr.Dataset:
        """The fields of all frames.

        Returns
        -------
        xarray.Dataset
            The fields, with the dimension ``t`` first.

        Raises
        ------
        ValueError
            If the movie has no frames.
        """
        if not self.frames:
            raise ValueError("the movie has no frames")
        return xr.concat(self.frames, xr.Variable("t", self.times))

    def _data(self, data) -> xr.DataArray:
        if isinstance(data, xr.DataArray):
            return data
        dataset = self.dataset()
        if data is None:
            if len(dataset.data_vars) != 1:
                raise ValueError(f"name one of the fields: {list(dataset.data_vars)}")
            (data,) = dataset.data_vars
        return dataset[data]

    def _options(self, data: xr.DataArray, options: dict) -> dict:
        x, y = [dim for dim in data.dims if dim != "t"][:2]
        overlays = dict(options.get("overlays") or {})
        cells = overlays.pop("cells", self.patches)
        if cells is not None and len(cells):
            overlays = {"cells": cells, **OUTLINES, **overlays}
        return {"x": x, "y": y, "equal_aspect": True, **options, "overlays": overlays}

    def play(self, data=None, **options):
        """Animate a field, with the outlines of the patches.

        Parameters
        ----------
        data : str or xarray.DataArray, optional
            The name of a field, or an array over ``t`` made from :meth:`dataset`, e.g. a ratio of
            two fields. Default: the field of the movie, if it has only one.
        **options
            As in :meth:`~plasma_plots.accessors.ArrayPlots.animation`, e.g. ``cmap``, ``vmin``,
            ``title`` and ``backend``. The first two dimensions after ``t`` are drawn along ``x``
            and ``y``, to the same scale. In ``overlays``, ``cells`` replaces the patches, e.g. by
            those of a mirrored picture, and ``None`` leaves them out.

        Returns
        -------
        matplotlib.animation.FuncAnimation or PlotResult
            The animation; with ``backend="plotly"`` a figure with a slider and Play/Pause
            buttons, where a click in the legend hides the patches.

        Raises
        ------
        ValueError
            If the movie has no frames, or has several fields and ``data`` names none.

        See Also
        --------
        Movie.picture : One frame.

        Examples
        --------
        >>> movie.play("density", cmap="magma", title="Density")
        """
        data = self._data(data)
        return data.plasma.plot.animation(**self._options(data, options))

    @rank_zero
    def picture(self, data=None, number: int = -1, *, dpi: int = 150, **options):
        """Draw one frame without its axes, title and legend, e.g. for a card on a page.

        Parameters
        ----------
        data : str or xarray.DataArray, optional
            The field, as in :meth:`play`.
        number : int, optional
            Which frame. Default: the last one.
        dpi : int, optional
            The resolution. Default: 150.
        **options
            Those of :meth:`play` that are not about the animation (``interval``, ``step``,
            ``max_frames``).

        Returns
        -------
        IPython.display.Image
            The picture, shown by a notebook; its PNG file is in ``.data``.

        See Also
        --------
        Movie.play : All frames.

        Examples
        --------
        >>> picture = movie.picture("density", 27, cmap="magma")
        >>> Path("density.png").write_bytes(picture.data)
        """
        import matplotlib.pyplot as plt
        from IPython.display import Image

        data = self._data(data)
        options = {**self._options(data, options), "backend": "matplotlib"}
        plot = data.plasma.plot.slice(t=number, **options)
        if (legend := plot.ax.get_legend()) is not None:
            legend.remove()
        plot.fig.canvas.draw()
        inches = plot.fig.dpi_scale_trans.inverted()
        frame, png = plot.ax.get_window_extent().transformed(inches), io.BytesIO()
        plot.fig.savefig(png, dpi=dpi, bbox_inches=frame)
        plt.close(plot.fig)
        return Image(png.getvalue())

    def __len__(self) -> int:
        return len(self.times)

    def __repr__(self) -> str:
        names = ", ".join(self.fields) or "all fields"
        return f"Movie({names}: {len(self)} frames)"
