"""Small xarray metadata helpers used by :mod:`plasma_plots`.

They intentionally live here rather than in Struphy so the plotting package can
operate on labeled xarray data from any producer.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence

import numpy as np
import xarray as xr

DIM_LABELS = {
    "t": r"$t$",
    "eta1": r"$\eta_1$",
    "eta2": r"$\eta_2$",
    "eta3": r"$\eta_3$",
    "v1": r"$v_1$",
    "v2": r"$v_2$",
    "v3": r"$v_3$",
    "x": r"$x$",
    "y": r"$y$",
    "z": r"$z$",
    "R": r"$R$",
    "Z": r"$Z$",
    "component": "component",
    "marker": "marker",
    "quantity": "quantity",
    "rho": r"$\rho$",
    "theta": r"$\theta$",
    "zeta": r"$\zeta$",
    "theta_B": r"$\theta_B$",
    "zeta_B": r"$\zeta_B$",
    "theta_P": r"$\theta_P$",
}
SCALARS_EXCLUDE = ("time",)

#: The names of the three logical dimensions, radial first, as the codes that plasma-plots reads
#: name them: Struphy's ``eta1``, ``eta2``, ``eta3`` in [0, 1], and GVEC's flux coordinates (after
#: :func:`plasma_plots.gvec.from_gvec`) with its logical, Boozer or PEST angles in radians.
LOGICAL_DIMS = (
    ("eta1", "eta2", "eta3"),
    ("rho", "theta", "zeta"),
    ("rho", "theta_B", "zeta_B"),
    ("rho", "theta_P", "zeta"),
)
#: plasma-data's Cartesian output dimensions, used when none of :data:`LOGICAL_DIMS` matches.
CARTESIAN_DIMS = ("x", "y", "z")


def logical_dims(data: xr.DataArray | xr.Dataset) -> tuple[str, str, str]:
    """The names of the three logical dimensions of ``data``, radial first.

    One of :data:`LOGICAL_DIMS`: the one with the most of its names among the dimensions of
    ``data`` (then among its coordinates, for a slice that selected some away), Struphy's
    ``("eta1", "eta2", "eta3")`` when none match. A plasma-data output's Cartesian ``x``, ``y``,
    ``z`` are used when no logical name is there.

    Parameters
    ----------
    data : xarray.DataArray or xarray.Dataset
        The field.

    Returns
    -------
    tuple of str
        Three dimension names, e.g. ``("eta1", "eta2", "eta3")`` or ``("rho", "theta_B", "zeta_B")``;
        ``data`` need not have all three.

    Examples
    --------
    >>> logical_dims(phi)  # Struphy
    ('eta1', 'eta2', 'eta3')
    >>> # GVEC, Boozer
    >>> logical_dims(ev.mod_B.plasma.data.slice(x="zeta_B", y="theta_B", rho=0.5))
    ('rho', 'theta_B', 'zeta_B')
    """
    dims, coords = set(data.dims), set(data.coords)
    best = max(
        LOGICAL_DIMS,
        key=lambda names: (
            sum(n in dims for n in names),
            sum(n in coords for n in names),
        ),
    )
    if any(name in dims or name in coords for name in best):
        return best
    present = [name for name in CARTESIAN_DIMS if name in dims]
    if present:
        absent = [name for name in CARTESIAN_DIMS if name not in dims]
        return tuple(present + absent)
    return best


def periodicity(points: np.ndarray, axis: int) -> str | None:
    """How a direction of a ``(..., 3)`` array of physical points wraps around, if it does.

    The direction is ``"closed"`` when its last slice coincides with its first (to 1e-9 of the
    median step), and ``"open"`` when the seam between them is at most 1.5 times the last grid
    step everywhere.

    Parameters
    ----------
    points : numpy.ndarray
        Physical points, with the Cartesian coordinates ``(X, Y, Z)`` along the last axis.
    axis : int
        The axis of ``points`` to examine; it needs at least three points to be periodic.

    Returns
    -------
    {"closed", "open", None}
        ``"closed"`` (the last slice repeats the first), ``"open"`` (it stops one step short of
        the seam, as on Struphy's cell centers), or ``None`` (not periodic, e.g. a radius or the
        ends of a torus sector).
    """
    n = points.shape[axis]
    if n < 3:
        return None
    take = lambda i: np.take(points, i, axis=axis)  # noqa: E731
    seam = np.linalg.norm(take(-1) - take(0), axis=-1)
    step = np.linalg.norm(take(-1) - take(-2), axis=-1)
    scale = np.median(step)
    if scale <= 0:
        return None
    if np.all(seam < 1e-9 * scale):
        return "closed"
    if np.all(seam <= 1.5 * np.maximum(step, 1e-12 * scale)):
        return "open"
    return None


def repeat_periodic(
    data: xr.DataArray | xr.Dataset,
    *,
    poloidal_period: int = 1,
    toroidal_period: int = 1,
    R0: float = 0.0,
    Z0: float = 0.0,
    dims: tuple[str, str] | None = None,
) -> xr.DataArray | xr.Dataset:
    """Copy a poloidal/toroidal sector to the full periodic domain.

    The copies retain the values of ``data`` and extend its logical coordinates by one
    sector per copy.  Attached ``X``, ``Y`` and ``Z`` coordinates are rotated around
    the toroidal axis and around the circular poloidal axis, respectively.  This is
    useful for plotting a Struphy run whose mapping covers only one of several identical
    sectors.

    Parameters
    ----------
    data : xarray.DataArray or xarray.Dataset
        The field or collection of fields.  Physical coordinates are transformed when
        all of ``X``, ``Y`` and ``Z`` are present; without them only the data and logical
        coordinates are repeated.
    poloidal_period, toroidal_period : int, optional
        Number of copies represented by the input in the poloidal and toroidal
        directions.  A value of one leaves that direction unchanged. Default: one.
    R0, Z0 : float, optional
        Centre of the circular poloidal rotation in the ``(R, Z)`` plane. ``R0`` is
        normally the major radius of a Struphy torus. Default: zero.
    dims : tuple of str, optional
        Names of the poloidal and toroidal dimensions. Default: the second and third
        logical dimensions, e.g. ``("eta2", "eta3")``.

    Returns
    -------
    xarray.DataArray or xarray.Dataset
        ``data`` copied over the requested full periodic domain.

    Raises
    ------
    ValueError
        If a period is not a positive integer or a requested dimension is absent.

    Examples
    --------
    >>> full = repeat_periodic(phi, poloidal_period=2, toroidal_period=6, R0=3.0)
    >>> full.sizes["eta3"] == 6 * phi.sizes["eta3"]
    True
    """
    periods = (poloidal_period, toroidal_period)
    if any(
        not isinstance(period, (int, np.integer)) or period < 1 for period in periods
    ):
        raise ValueError(
            "poloidal_period and toroidal_period must be positive integers"
        )
    logical = logical_dims(data)
    poloidal, toroidal = logical[1:] if dims is None else dims
    missing = [dim for dim in (poloidal, toroidal) if dim not in data.dims]
    if missing:
        raise ValueError(f"periodic dimensions {missing} are missing from {data.dims}")
    has_physical = all(name in data.coords for name in ("X", "Y", "Z"))
    sign_p, sign_t = 1.0, 1.0
    if has_physical:
        points = []
        for name in ("X", "Y", "Z"):
            coordinate = data.coords[name]
            for dim in (poloidal, toroidal):
                if dim not in coordinate.dims:
                    coordinate = coordinate.expand_dims({dim: data.sizes[dim]})
            remaining = tuple(
                dim for dim in coordinate.dims if dim not in (poloidal, toroidal)
            )
            points.append(
                np.asarray(
                    coordinate.transpose(poloidal, toroidal, *remaining), dtype=float
                )
            )
        points = np.stack(points, axis=-1)
        if points.shape[0] >= 2:
            radial = np.hypot(points[..., 0], points[..., 1]) - R0
            z_coord = points[..., 2] - Z0
            theta = np.arctan2(z_coord, radial)
            dtheta = np.unwrap(theta, axis=0)
            delta_p = np.take(dtheta, -1, axis=0) - np.take(dtheta, 0, axis=0)
            if float(np.nanmedian(delta_p)) < 0.0:
                sign_p = -1.0
        if points.shape[1] >= 2:
            phi = np.arctan2(points[..., 1], points[..., 0])
            dphi = np.unwrap(phi, axis=1)
            delta_t = np.take(dphi, -1, axis=1) - np.take(dphi, 0, axis=1)
            if float(np.nanmedian(delta_t)) < 0.0:
                sign_t = -1.0
        for axis, dim in enumerate((poloidal, toroidal)):
            if data.sizes[dim] >= 3 and periodicity(points, axis) == "closed":
                data = data.isel({dim: slice(None, -1)})
        if any(data.sizes[dim] < 1 for dim in (poloidal, toroidal)):
            raise ValueError("periodic dimensions must contain at least one point")

    def transformed(part, poloidal_copy, toroidal_copy):
        coords = {}
        if has_physical:
            angle_p = sign_p * 2.0 * np.pi * poloidal_copy / poloidal_period
            angle_t = sign_t * 2.0 * np.pi * toroidal_copy / toroidal_period
            cos_p, sin_p = np.cos(angle_p), np.sin(angle_p)
            cos_t, sin_t = np.cos(angle_t), np.sin(angle_t)
            X, Y, Z = (
                np.asarray(part.coords[name], dtype=float) for name in ("X", "Y", "Z")
            )
            R = np.hypot(X, Y)
            radial = R - R0
            poloidal_r = R0 + radial * cos_p - (Z - Z0) * sin_p
            poloidal_z = Z0 + radial * sin_p + (Z - Z0) * cos_p
            safe_R = np.where(R > 0.0, R, 1.0)
            cos_phi, sin_phi = X / safe_R, Y / safe_R
            coords["X"] = (
                part.coords["X"].dims,
                poloidal_r * (cos_phi * cos_t - sin_phi * sin_t),
            )
            coords["Y"] = (
                part.coords["Y"].dims,
                poloidal_r * (sin_phi * cos_t + cos_phi * sin_t),
            )
            coords["Z"] = (part.coords["Z"].dims, poloidal_z)
        for dim, copy in ((poloidal, poloidal_copy), (toroidal, toroidal_copy)):
            if dim in part.coords:
                coords[dim] = np.asarray(part[dim]) + copy
        return part.assign_coords(coords)

    result = data
    for dim, period, index in (
        (poloidal, poloidal_period, 0),
        (toroidal, toroidal_period, 1),
    ):
        if period == 1:
            continue
        parts = [
            transformed(
                result.isel({dim: slice(None)}),
                p if index == 0 else 0,
                p if index == 1 else 0,
            )
            for p in range(period)
        ]
        result = xr.concat(
            parts, dim=dim, coords="minimal", compat="override", join="override"
        )
    return result


def angle_period(data: xr.DataArray | xr.Dataset, dim: str) -> float | None:
    """The period of an angle coordinate, from its ``period`` attribute.

    GVEC's angles carry one (2π for the poloidal angles, 2π/nfp for the toroidal ones, see
    :func:`plasma_plots.gvec.from_gvec`); Struphy's logical coordinates have none.

    Parameters
    ----------
    data : xarray.DataArray or xarray.Dataset
        The field.
    dim : str
        One of its coordinates.

    Returns
    -------
    float or None
        The period, or ``None`` if ``dim`` has no ``period`` attribute (or is no coordinate).
    """
    coordinate = data.coords.get(dim)
    period = None if coordinate is None else coordinate.attrs.get("period")
    return None if period is None else float(period)


def validate_array(
    data: xr.DataArray, *, required_dims: Sequence[str] = ()
) -> xr.DataArray:
    """Check that ``data`` is an xarray.DataArray with the required dimensions.

    Parameters
    ----------
    data : xarray.DataArray
        The array to check.
    required_dims : sequence of str, optional
        Dimensions ``data`` must have. Default: none.

    Returns
    -------
    xarray.DataArray
        ``data`` itself, unchanged.

    Raises
    ------
    TypeError
        If ``data`` is not an xarray.DataArray.
    ValueError
        If one of ``required_dims`` is missing.
    """
    if not isinstance(data, xr.DataArray):
        raise TypeError(f"expected xarray.DataArray, got {type(data).__name__}")
    missing = tuple(dim for dim in required_dims if dim not in data.dims)
    if missing:
        raise ValueError(
            f"missing dimensions {missing}; available dimensions are {data.dims}"
        )
    return data


_UNIT_POWER = re.compile(r"\^\s*(\{[^{}]*\}|\([-+]?\d+(?:\.\d+)?\)|[-+]?\d+(?:\.\d+)?)")


def unit_label(units: str) -> str:
    """Units for a label: their exponents as superscripts, in mathtext.

    ``units`` stay a plain string that unit libraries read (``"W/m^3"``, ``"m^-3"``); a label shows
    ``W/m³``: Matplotlib, and Plotly through :func:`plasma_plots.plotly_backend.plotly_text`, draw
    the mathtext. Units that already have mathtext (a ``$``) are kept as they are.

    Parameters
    ----------
    units : str
        The units, e.g. ``"1/(m^3 s)"``.

    Returns
    -------
    str
        The label of the units, e.g. ``"1/(m$^{3}$ s)"``.

    Examples
    --------
    >>> unit_label("W/m^3")
    'W/m$^{3}$'
    >>> unit_label("m^-3")
    'm$^{-3}$'
    """
    if not units or "$" in units:
        return units
    return _UNIT_POWER.sub(lambda m: "$^{" + m.group(1).strip("{}()") + "}$", units)


def axis_label(data: xr.DataArray, dim: str) -> str:
    """The axis label of a dimension, with its units.

    The label is the coordinate's ``label`` attribute, else its ``long_name``, else a default for
    the known dimensions (matplotlib mathtext such as ``$\\eta_1$`` for ``eta1``), else the
    dimension name.

    Parameters
    ----------
    data : xarray.DataArray
        The array.
    dim : str
        One of its dimensions.

    Returns
    -------
    str
        The label, followed by ``[units]`` when the coordinate has a ``units`` attribute.

    Raises
    ------
    KeyError
        If ``dim`` is not a dimension of ``data``.
    """
    if dim not in data.dims:
        raise KeyError(f"dimension {dim!r} not found in {data.dims}")
    coord = data.coords.get(dim)
    attrs = {} if coord is None else coord.attrs
    label = attrs.get("label") or attrs.get("long_name") or DIM_LABELS.get(dim, dim)
    unit = "" if coord is None else unit_label(coord.attrs.get("units", ""))
    return f"{label} [{unit}]" if unit else label


def map_coordinate(
    data: xr.DataArray,
    dim: str,
    mapping,
    *,
    name: str | None = None,
    units: str | None = None,
    label: str | None = None,
) -> xr.DataArray:
    """Replace a coordinate by a function of it, e.g. a logical one by a physical length.

    Every plot then draws and labels the new coordinate, e.g. the minor radius
    ``r = a1 + (a2 - a1) * eta1`` in meters instead of ``eta1``. With ``name``, the dimension is
    renamed too, so ``r`` is what selections (``r=0.5``) and plots (``x="r"``) name; without it,
    ``dim`` keeps its name and only its values, label and units change.

    Parameters
    ----------
    data : xarray.DataArray
        The array.
    dim : str
        The dimension whose coordinate is mapped, e.g. ``"eta1"``.
    mapping : callable or float
        A function of the coordinate's values (``lambda eta1: 0.1 + 0.9 * eta1``), or a factor
        (a length, for ``length * eta1``).
    name : str, optional
        The name of the new dimension, e.g. ``"r"``. Default: keep ``dim``.
    units : str, optional
        The new coordinate's units, e.g. ``"m"``. Default: none.
    label : str, optional
        The new coordinate's axis label (its ``long_name``), mathtext allowed. Default: ``name``.

    Returns
    -------
    xarray.DataArray
        The array over the new coordinate; the data itself is unchanged.

    Raises
    ------
    KeyError
        If ``dim`` is not a dimension of ``data``.

    Examples
    --------
    >>> map_coordinate(
    ...     T, "eta1", lambda eta1: 0.1 + 0.9 * eta1, name="r", units="m"
    ... ).plasma.plot.lineout(x="r", t=-1)
    >>> # a length of 2π along eta1
    >>> map_coordinate(n, "eta1", 2 * np.pi, units="m")
    """
    if dim not in data.dims:
        raise KeyError(f"dimension {dim!r} not found in {data.dims}")
    values = np.asarray(data[dim], dtype=float)
    mapped = np.asarray(
        mapping(values) if callable(mapping) else mapping * values, dtype=float
    )
    attrs = {"long_name": label if label is not None else (name or dim)}
    if units:
        attrs["units"] = units
    if name is None or name == dim:
        return data.assign_coords({dim: (dim, mapped, attrs)})
    renamed = data.assign_coords({name: (dim, mapped, attrs)}).swap_dims({dim: name})
    return renamed.drop_vars(dim)


#: The ``units`` of dimensionless values (CF conventions): their label has no unit.
DIMENSIONLESS = ("1", "dimensionless")


def value_label(data: xr.DataArray) -> str:
    """The label of an array's values, with their units.

    Parameters
    ----------
    data : xarray.DataArray
        The array. The label is its ``label`` attribute, else ``long_name``, else its name.

    Returns
    -------
    str
        ``"label [units]"``, with the ``units`` attribute or ``a.u.``; only ``"[units]"`` when
        there is no label; only the label for dimensionless values (``units`` of ``"1"`` or
        ``"dimensionless"``).
    """
    label = data.attrs.get("label") or data.attrs.get("long_name") or data.name or ""
    if data.attrs.get("units") in DIMENSIONLESS and label:
        return label  # a ratio or a fraction: no unit to show
    unit = unit_label(data.attrs.get("units", "")) or "a.u."
    return f"{label} [{unit}]" if label else f"[{unit}]"


def scalar_names(
    scalars: xr.Dataset | Mapping, *, names=None, exclude=SCALARS_EXCLUDE
) -> list[str]:
    """The names of the scalar time series to use from a collection.

    Parameters
    ----------
    scalars : xarray.Dataset or mapping
        The scalars, e.g. ``out.scalars``.
    names : sequence of str, optional
        Explicit names, which must all be present; ``exclude`` then does not apply. Default:
        every variable not in ``exclude``.
    exclude : sequence of str, optional
        Names left out when ``names`` is not given. Default: ``("time",)``.

    Returns
    -------
    list of str
        The selected names, in order.

    Raises
    ------
    KeyError
        If one of ``names`` is not in ``scalars``.
    """
    available = tuple(
        scalars.data_vars if isinstance(scalars, xr.Dataset) else scalars.keys()
    )
    if names is not None:
        missing = [name for name in names if name not in available]
        if missing:
            raise KeyError(f"no scalars {missing}, available: {available}")
        return list(names)
    return [name for name in available if name not in exclude]


def save_scalars(
    scalars: xr.Dataset | Mapping,
    path: str,
    *,
    names=None,
    exclude=SCALARS_EXCLUDE,
    fmt=None,
) -> str:
    """Save scalar time series to a CSV or NPZ file; under MPI only rank 0 writes it.

    Parameters
    ----------
    scalars : xarray.Dataset or mapping
        The scalars, e.g. ``out.scalars``. Each selected one must have ``t`` as its only
        dimension, with identical time coordinates.
    path : str
        The file to write.
    names : sequence of str, optional
        The scalars to save. Default: every one not in ``exclude``; see :func:`scalar_names`.
    exclude : sequence of str, optional
        Names left out when ``names`` is not given. Default: ``("time",)``.
    fmt : {"csv", "npz"}, optional
        The file format. Default: from the extension of ``path``, else ``"csv"``. A CSV has a
        header line ``t,<names>`` and one row per time; an NPZ has the arrays ``t`` and one per
        name.

    Returns
    -------
    str
        ``path``, on every rank.

    Raises
    ------
    ValueError
        If a scalar has dimensions other than ``t``, the time coordinates differ, or the format
        is unknown.
    KeyError
        If one of ``names`` is not in ``scalars``.

    Examples
    --------
    >>> save_scalars(out.scalars, "scalars.csv", names=["en_E", "en_tot"])
    """
    from .mpi import is_plotting_rank

    if not is_plotting_rank():
        return path
    selected = scalar_names(scalars, names=names, exclude=exclude)
    arrays = [scalars[name] for name in selected]
    for array in arrays:
        validate_array(array, required_dims=("t",))
        if array.dims != ("t",):
            raise ValueError(
                f"scalar {array.name!r} must have only the 't' dimension, got {array.dims}"
            )
    if arrays:
        arrays = xr.align(*arrays, join="exact")
        time = np.asarray(arrays[0].coords["t"])
        values = np.column_stack([np.asarray(array) for array in arrays])
    else:
        time, values = np.zeros(0), np.zeros((0, 0))
    fmt = (fmt or os.path.splitext(path)[1].lstrip(".") or "csv").lower()
    if fmt == "npz":
        np.savez(
            path, t=time, **{name: values[:, i] for i, name in enumerate(selected)}
        )
    elif fmt == "csv":
        np.savetxt(
            path,
            np.column_stack((time, values)),
            delimiter=",",
            header=",".join(("t", *selected)),
            comments="",
        )
    else:
        raise ValueError(f"unknown format {fmt!r}, expected 'csv' or 'npz'")
    return path


def close_periodic(data: xr.DataArray, dims=None) -> xr.DataArray:
    """Repeat the first slice at the end of every direction that wraps around in physical space.

    Struphy evaluates fields at cell centers, which leave out the seam of a periodic direction
    (e.g. the poloidal angle), so a surface or pcolormesh drawn through the points has a gap
    there. A direction counts as periodic when its last slice lies about one grid step from its
    first one (``"open"`` in :func:`periodicity`); a radius, or the ends of a torus sector, do
    not. The repeated slice gets the logical coordinate one step past the last.

    Parameters
    ----------
    data : xarray.DataArray
        The field, with the physical ``X``, ``Y``, ``Z`` coordinates; without them ``data``
        comes back unchanged.
    dims : sequence of str, optional
        The directions to close, if periodic. Default: those of the logical dimensions (see
        :func:`logical_dims`) that ``data`` has.

    Returns
    -------
    xarray.DataArray
        ``data``, one point longer along each periodic direction in ``dims``.
    """
    dims = [d for d in (dims or logical_dims(data)) if d in data.dims]
    if not dims or any(name not in data.coords for name in ("X", "Y", "Z")):
        return data

    def points(array):
        stacked = []
        for name in ("X", "Y", "Z"):
            coordinate = array.coords[name]
            for dim in dims:
                if dim not in coordinate.dims:
                    coordinate = coordinate.expand_dims({dim: array.sizes[dim]})
            stacked.append(np.asarray(coordinate.transpose(*dims), dtype=float))
        return np.stack(stacked, axis=-1)

    current = points(data)
    for axis, dim in enumerate(dims):
        if periodicity(current, axis) == "open":
            first = data.isel({dim: [0]})
            step = float(data[dim][1] - data[dim][0]) if dim in data.coords else 1.0
            end = (
                float(data[dim][-1]) + step
                if dim in data.coords
                else float(data.sizes[dim])
            )
            data = xr.concat(
                [data, first.assign_coords({dim: [end]})],
                dim=dim,
                coords="minimal",
                compat="override",
            )
            current = points(data)
    return data


def logical_derivative(
    values: np.ndarray, coordinate: np.ndarray, axis: int, kind: str | None
) -> np.ndarray:
    """The derivative ``∂ values / ∂ coordinate`` along ``axis``.

    Around a periodic direction on a uniform grid (``kind`` ``"open"`` or ``"closed"``, see
    :func:`periodicity`) the derivative is spectral (an FFT), which is exact for the smooth,
    periodic angles of Struphy's mappings; the Nyquist mode of an even number of points is
    dropped. Elsewhere numpy's second-order differences (one-sided at the ends; first order with
    only two points).

    Parameters
    ----------
    values : numpy.ndarray
        The values to differentiate.
    coordinate : numpy.ndarray
        The coordinate along ``axis``, one value per point.
    axis : int
        The axis of ``values`` to differentiate along.
    kind : {"open", "closed", None}
        How the direction wraps around, from :func:`periodicity`: ``"open"`` (the seam is left
        out), ``"closed"`` (the last point repeats the first) or ``None`` (not periodic).

    Returns
    -------
    numpy.ndarray
        The derivative, of the same shape as ``values``.
    """
    spacing = np.diff(coordinate)
    uniform = len(spacing) > 0 and np.allclose(spacing, spacing[0])
    if kind is None or not uniform:
        return np.gradient(
            values, coordinate, axis=axis, edge_order=2 if len(coordinate) > 2 else 1
        )
    unique = (
        np.take(values, range(values.shape[axis] - 1), axis=axis)
        if kind == "closed"
        else values
    )
    n = unique.shape[axis]
    wavenumbers = 2 * np.pi * np.fft.fftfreq(n, d=spacing[0])
    if n % 2 == 0:
        wavenumbers[n // 2] = 0.0  # the Nyquist mode has no well-defined derivative
    shape = [1] * unique.ndim
    shape[axis] = n
    derivative = np.fft.ifft(
        1j * wavenumbers.reshape(shape) * np.fft.fft(unique, axis=axis), axis=axis
    ).real
    if kind == "closed":
        derivative = np.concatenate(
            [derivative, np.take(derivative, [0], axis=axis)], axis=axis
        )
    return derivative


def mapping_jacobian(data: xr.DataArray) -> np.ndarray:
    """The Jacobian ``J[a, i] = ∂X_a / ∂η_i`` of the mapping, shape ``(3, 3, n1, n2, n3)``.

    Differentiated numerically from the ``X``, ``Y``, ``Z`` coordinates of ``data`` on its
    logical grid (``(eta1, eta2, eta3)``, or GVEC's, see :func:`logical_dims`): spectrally around periodic directions (see :func:`periodicity`),
    second order elsewhere (see :func:`logical_derivative`).

    Parameters
    ----------
    data : xarray.DataArray
        An array with the three logical dimensions, each with at least two points, and the
        ``X``, ``Y``, ``Z`` coordinates over them.

    Returns
    -------
    numpy.ndarray
        ``J`` of shape ``(3, 3, n1, n2, n3)``: the Cartesian component ``a`` first, the logical
        direction ``i`` second.

    Raises
    ------
    ValueError
        If a logical dimension is missing or has fewer than two points (pass a struphy domain to
        the calling function instead).
    """
    spatial = logical_dims(data)
    missing = [d for d in spatial if d not in data.dims]
    short = [d for d in spatial if d in data.dims and data.sizes[d] < 2]
    if missing or short:
        raise ValueError(
            f"a numerical Jacobian needs at least two points along each of {spatial}; "
            f"{missing + short} have fewer (pass a struphy domain instead)"
        )
    points = [
        np.asarray(data.coords[name].transpose(*spatial), dtype=float)
        for name in ("X", "Y", "Z")
    ]
    axes = [np.asarray(data[d], dtype=float) for d in spatial]
    kinds = [periodicity(np.stack(points, axis=-1), axis) for axis in range(3)]
    return np.array(
        [
            [logical_derivative(points[a], axes[i], i, kinds[i]) for i in range(3)]
            for a in range(3)
        ]
    )
