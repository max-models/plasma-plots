"""Read plasma-data's layouts into plasma-plots' conventions.

`plasma-data <https://github.com/max-models/plasma-data>`_ is the shared output format of the
max-models codes: one ``xarray.Dataset`` layout for model output (``max-models-output-1.0``),
one for gridded external fields (``max-models-field-map-1.0``) and one for the markers one beam
code hands to the next (``max-models-beam-markers-2.0``). plasma-data keeps the formats free of
plotting; this module recognises them from their ``Conventions`` attribute and attaches what
the plots need, without importing plasma-data (a path is opened with xarray):

* the physical coordinates ``X``, ``Y``, ``Z`` over the spatial dimensions, from ``frame``
  (``"cartesian"``: the dimensions themselves; ``"cylindrical"``: ``X = y`` the radius,
  ``Z = x`` the axis) or from ``frame_axes`` (the dimensions' labels follow the device axes,
  e.g. ``x=z`` labels the ``x`` dimension ``z``);
* ``label`` and ``long_name`` for the known variables (``density``, ``flux_*``, ``moment_*``,
  ``potential``, ``e_field_*``, ``b_field_*``, ``sample_*``) and coordinates;
* the marker samples (``sample_*`` on ``(t, species, sample)``) as plasma-plots' marker layout
  (``marker``, ``x``, ``vx``, ``weighting``, ``species``), with the NaN-padded rows dropped;
* the beam markers' ``position``/``velocity`` on ``component`` split into ``x``, ``y``, ``z``
  and ``vx``, ``vy``, ``vz``.

Examples
--------
>>> import plasma_plots
>>> run = plasma_plots.from_plasma_data("run.nc")
>>> run.plasma.plot.density(x="x", over="t")
>>> run.potential.isel(t=-1).plasma.plot.slice(x="x", y="y", coords="physical")
>>> run.plasma.data.markers().plasma.plot.phase_space(
...     x="x", v="vx", species="species", t=-1
... )
>>> field_map = plasma_plots.from_plasma_data(
...     plasma_data.FieldMap.read("magnets.nc")
... )
>>> field_map.b_field_z.plasma.plot.slice(x="x", y="y")
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import xarray as xr

#: The ``Conventions`` prefixes of the layouts this module reads, and their supported majors.
CONVENTIONS = {
    "max-models-output": (1,),
    "max-models-field-map": (1,),
    "max-models-beam-markers": (2,),
    "max-models-mapped-grid": (1,),
}

_CONVENTION = re.compile(r"^(max-models-[a-z][a-z-]*?)-(\d+)\.(\d+)$")
_SPATIAL = ("x", "y", "z")
_MAPPED = ("rho", "theta", "zeta")
_SAMPLE = re.compile(r"sample_(v?)([xyz]|rho|theta|zeta)")
_FLUX = re.compile(r"flux_([xyz])")
_MOMENT = re.compile(r"moment_([xyz]{2,})")
_ELECTRIC = re.compile(r"e_field_([xyz])")
_MAGNETIC = re.compile(r"b_field_([xyz])")

#: ``(long_name, label)`` of the plasma-data variables and coordinates.
_LABELS = {
    "density": ("number density", r"$n$"),
    "potential": ("electric potential", r"$\phi$"),
    "sample_id": ("marker id", "id"),
    "sample_weight": ("marker weight", r"$w$"),
    "weighting": ("marker weight", r"$w$"),
    "weight": ("marker weight", r"$w$"),
    "state": ("charge state", "state"),
    "id": ("marker id", "id"),
    "t": ("time", r"$t$"),
    "x": ("x", r"$x$"),
    "y": ("y", r"$y$"),
    "z": ("z", r"$z$"),
    "R": ("major radius", r"$R$"),
    "Z": ("height", r"$Z$"),
    "species": ("species", "species"),
    "sample": ("marker", "marker"),
    "marker": ("marker", "marker"),
    "component": ("component", "component"),
    "iteration": ("iteration", "iteration"),
    "rho": ("normalized toroidal flux radius", r"$\rho$"),
    "theta": ("poloidal angle", r"$\theta$"),
    "zeta": ("toroidal angle", r"$\zeta$"),
    "X": ("Cartesian x", r"$X$"),
    "Y": ("Cartesian y", r"$Y$"),
    "B": ("magnetic field", r"$\mathbf{B}$"),
    "mod_B": ("magnetic field strength", r"$|B|$"),
    "u": ("fluid velocity", r"$\mathbf{u}$"),
    "b": ("magnetic perturbation", r"$\mathbf{b}$"),
    "iota": ("rotational transform", r"$\iota$"),
    "p": ("pressure", r"$p$"),
    "rho_weight": ("radial quadrature weight", r"$w_\rho$"),
    "theta_weight": ("poloidal quadrature weight", r"$w_\theta$"),
    "zeta_weight": ("toroidal quadrature weight", r"$w_\zeta$"),
}
#: Default units of the mapped-grid layout's known variables and coordinates.
_MAPPED_UNITS = {
    "rho": "1",
    "theta": "rad",
    "zeta": "rad",
    "X": "m",
    "Y": "m",
    "Z": "m",
    "t": "s",
    "B": "T",
    "mod_B": "T",
    "u": "m/s",
    "b": "T",
    "iota": "1",
    "p": "Pa",
    "rho_weight": "1",
    "theta_weight": "rad",
    "zeta_weight": "rad",
    "sample_id": "1",
    "sample_weight": "1",
    "sample_x": "m",
    "sample_y": "m",
    "sample_z": "m",
    "sample_vx": "m/s",
    "sample_vy": "m/s",
    "sample_vz": "m/s",
    "sample_rho": "1",
    "sample_theta": "rad",
    "sample_zeta": "rad",
}


def _parsed(conventions: str) -> tuple[str, int] | None:
    """The layout prefix and major version of a ``Conventions`` value, or ``None``."""
    match = _CONVENTION.fullmatch(conventions)
    if match is None:
        return None
    prefix, major, _minor = match.groups()
    if prefix not in CONVENTIONS:
        return None
    return prefix, int(major)


def is_plasma_data(data: xr.Dataset) -> bool:
    """Whether ``data`` is a Dataset in one of plasma-data's layouts.

    Parameters
    ----------
    data : xarray.Dataset
        The dataset.

    Returns
    -------
    bool
        ``True`` for the output, field-map and beam-marker layouts; a DataArray, a path or a
        dataset with another ``Conventions`` attribute is not one.

    Examples
    --------
    >>> plasma_plots.is_plasma_data(run)
    True
    """
    if not isinstance(data, xr.Dataset):
        return False
    conventions = data.attrs.get("Conventions")
    return isinstance(conventions, str) and _parsed(conventions) is not None


def plasma_data_kind(data: xr.Dataset) -> str:
    """Return the plasma-data layout of ``data``: ``"output"``, ``"field-map"`` or ``"beam-markers"``.

    Parameters
    ----------
    data : xarray.Dataset
        The dataset.

    Returns
    -------
    str
        The layout's name, without the ``max-models-`` prefix and version.

    Raises
    ------
    ValueError
        If ``data`` is not in one of plasma-data's layouts.
    """
    conventions = (
        data.attrs.get("Conventions") if isinstance(data, xr.Dataset) else None
    )
    parsed = _parsed(conventions) if isinstance(conventions, str) else None
    if parsed is None:
        raise ValueError(
            "not a plasma-data dataset: expected the Conventions attribute of the output, "
            f"field-map or beam-markers layout ({', '.join(CONVENTIONS)})"
        )
    return parsed[0].removeprefix("max-models-")


def _check_version(data: xr.Dataset) -> None:
    """Raise ``ValueError`` if the layout's major version is not one this module reads."""
    conventions = data.attrs["Conventions"]
    prefix, major = _parsed(conventions)  # is_plasma_data checked this
    supported = CONVENTIONS[prefix]
    if major not in supported:
        majors = ", ".join(str(value) for value in supported)
        raise ValueError(
            f"{conventions}: plasma-plots reads {prefix} major {majors}, not {major}; "
            "upgrade plasma-plots or convert the file"
        )


def _frames(data: xr.Dataset) -> str:
    """The ``frame`` attribute, Cartesian when absent."""
    frame = data.attrs.get("frame", "cartesian")
    return str(frame)


def _device_axes(data: xr.Dataset) -> dict[str, tuple[str, float]]:
    """Parse ``frame_axes`` into ``{dim: (device axis, sign)}``; empty when absent."""
    text = data.attrs.get("frame_axes")
    if not isinstance(text, str) or not text.strip():
        return {}
    axes = {}
    for entry in text.split():
        if "=" not in entry:
            continue
        dim, target = entry.split("=", 1)
        sign, name = (-1.0, target[1:]) if target.startswith("-") else (1.0, target)
        if dim in _SPATIAL:
            axes[dim] = (name, sign)
    return axes


def _is_mapped(data: xr.Dataset) -> bool:
    """Whether ``data`` uses the mapped-grid layout."""
    return (
        isinstance(data, xr.Dataset)
        and isinstance(data.attrs.get("Conventions"), str)
        and data.attrs["Conventions"].startswith("max-models-mapped-grid-")
    )


def _spatial(data: xr.Dataset) -> list[str]:
    """The spatial dimensions of ``data``: ``x, y, z`` or the flux coordinates.

    Only dimensions a data variable lives on count: a coordinate of its own (a stray ``z``
    axis on a 2-D run) is not a spatial dimension of the fields. Mapped-grid data use the
    ordered subset of ``rho``, ``theta`` and ``zeta`` of its coordinates.
    """
    if _is_mapped(data):
        dims = [dim for dim in _MAPPED if dim in data.dims]
        if dims:
            return dims
        return [dim for dim in _MAPPED if dim in data.coords]
    used = {dim for variable in data.data_vars.values() for dim in variable.dims}
    if not used:
        used = set(data.dims)
    return [dim for dim in _SPATIAL if dim in used]


def _physical(data: xr.Dataset) -> dict[str, xr.DataArray]:
    """The ``X``, ``Y``, ``Z`` coordinates over the spatial dimensions."""
    spatial = _spatial(data)
    if not spatial:
        return {}
    shape = tuple(data.sizes[dim] for dim in spatial)
    coordinates = dict(
        zip(
            spatial,
            np.meshgrid(
                *[np.asarray(data[dim], dtype=float) for dim in spatial], indexing="ij"
            ),
            strict=True,
        )
    )
    frame = _frames(data)
    if frame == "cylindrical" and "x" in spatial and "y" in spatial:
        values = {"X": coordinates["y"], "Y": np.zeros(shape), "Z": coordinates["x"]}
    else:
        values = {
            "X": coordinates.get("x", np.zeros(shape)),
            "Y": coordinates.get("y", np.zeros(shape)),
            "Z": coordinates.get("z", np.zeros(shape)),
        }
    return {
        name: xr.DataArray(value, dims=spatial, attrs={"units": "m"})
        for name, value in values.items()
    }


def _label_variable(name: str) -> tuple[str, str] | None:
    """The ``(long_name, label)`` of a plasma-data variable, or ``None``."""
    if name in _LABELS:
        return _LABELS[name]
    match = _SAMPLE.fullmatch(name)
    if match is not None:
        axis = match.group(2)
        return (
            ("velocity", rf"$v_{{{axis}}}$")
            if match.group(1)
            else ("position", rf"${axis}$")
        )
    match = _FLUX.fullmatch(name)
    if match is not None:
        return ("particle flux", rf"$n u_{{{match.group(1)}}}$")
    match = _ELECTRIC.fullmatch(name)
    if match is not None:
        return ("electric field", rf"$E_{{{match.group(1)}}}$")
    match = _MAGNETIC.fullmatch(name)
    if match is not None:
        return ("magnetic field", rf"$B_{{{match.group(1)}}}$")
    match = _MOMENT.fullmatch(name)
    if match is not None:
        indices = " ".join(match.group(1))
        return ("velocity moment", rf"$n v_{{{indices}}}$")
    return None


def _add_labels(data: xr.Dataset) -> xr.Dataset:
    """Add ``long_name`` and ``label`` where they are missing, known names only."""
    for name in (*data.data_vars, *data.coords):
        label = _label_variable(str(name))
        if label is None:
            continue
        long_name, short = label
        attrs = data[name].attrs
        if "long_name" not in attrs or "label" not in attrs:
            data[name].attrs = {
                **attrs,
                "long_name": attrs.get("long_name", long_name),
                "label": attrs.get("label", short),
            }
    return data


def _add_frame_labels(data: xr.Dataset) -> xr.Dataset:
    """Label the spatial dimensions with the device axes of ``frame_axes``, if any."""
    for dim, (name, sign) in _device_axes(data).items():
        if dim not in data.coords:
            continue
        label = f"$-{name}$" if sign < 0 else f"${name}$"
        data[dim].attrs = {**data[dim].attrs, "long_name": label, "label": label}
    return data


def _decorate_mapped(data: xr.Dataset) -> xr.Dataset:
    """Keep the mapped geometry, and attach labels and missing known units to it."""
    spatial = _spatial(data)
    if spatial:
        for axis in ("X", "Y", "Z"):
            if axis not in data.coords:
                raise ValueError(
                    f"a mapped-grid dataset needs the coordinates X, Y and Z over {spatial}"
                )
            coordinate = data[axis]
            if tuple(str(dim) for dim in coordinate.dims) != tuple(spatial):
                raise ValueError(
                    f"coordinate {axis!r} has dims {coordinate.dims}, expected {tuple(spatial)}"
                )
    for name in (*data.coords, *data.data_vars):
        units = _MAPPED_UNITS.get(str(name))
        if units is not None and "units" not in data[name].attrs:
            data[name].attrs = {**data[name].attrs, "units": units}
    data = _add_labels(data)
    return data


def _decorate(data: xr.Dataset) -> xr.Dataset:
    """Attach the physical coordinates, labels and frame labels to a plasma-data dataset."""
    if _is_mapped(data):
        return _decorate_mapped(data.copy())
    coordinates = _physical(data)
    if coordinates:
        data = data.assign_coords(coordinates)
    data = _add_labels(data)
    data = _add_frame_labels(data)
    return data


def from_plasma_data(source) -> xr.Dataset:
    """Read a plasma-data layout and attach the coordinates, labels and frames plots use.

    Parameters
    ----------
    source : xarray.Dataset, str, pathlib.Path or plasma_data.FieldMap
        The dataset, a path ``xarray.open_dataset`` reads, or an object with the map's
        ``dataset`` attribute (plasma-data's ``FieldMap``). The layout is recognised from its
        ``Conventions`` attribute.

    Returns
    -------
    xarray.Dataset
        The dataset, in memory, with ``X``, ``Y`` and ``Z`` over its spatial dimensions and
        ``label``/``long_name`` on the known variables and coordinates. Calling
        :func:`from_plasma_data` again changes nothing.

    Raises
    ------
    ValueError
        If the source is not in one of plasma-data's layouts, or its major version is newer than
        this plasma-plots reads.

    See Also
    --------
    plasma_plots.from_openpmd : Particles from openPMD files, as a marker Dataset.
    plasma_plots.from_gvec : GVEC equilibria in plasma-plots' flux coordinates.

    Examples
    --------
    >>> run = plasma_plots.from_plasma_data("run.nc")
    >>> run.potential.isel(t=-1).plasma.plot.slice(x="x", y="y", coords="physical")
    >>> plasma_plots.from_plasma_data(run) is run or run.equals(
    ...     plasma_plots.from_plasma_data(run)
    ... )
    True
    """
    if isinstance(source, xr.Dataset):
        data = source
    elif isinstance(source, str | Path):
        with xr.open_dataset(source) as opened:
            data = opened.load()
    elif hasattr(source, "dataset"):
        data = source.dataset
    else:
        raise TypeError(
            "from_plasma_data takes an xarray.Dataset, a path or an object with a dataset"
        )
    if not is_plasma_data(data):
        raise ValueError(
            "not a plasma-data dataset: expected the Conventions attribute of the output, "
            f"field-map or beam-markers layout ({', '.join(CONVENTIONS)})"
        )
    _check_version(data)
    return _decorate(data.copy())


def _variable(data: xr.Dataset | xr.DataArray, name) -> xr.DataArray:
    """Select the coordinate by a name, a position, a value or ``"first"``/``"last"``."""
    if not isinstance(name, str) or name in ("first", "last"):
        index = 0 if name == "first" else -1 if name == "last" else int(name)
        return data.isel(t=index)
    return data.sel(t=float(name), method="nearest")


def _selected(data: xr.Dataset | xr.DataArray, dim: str, value):
    """Select ``dim`` of ``data`` by a position, a value or ``"first"``/``"last"``."""
    if isinstance(value, str) and value in ("first", "last"):
        return data.isel({dim: 0 if value == "first" else -1})
    if isinstance(value, int | np.integer):
        return data.isel({dim: int(value)})
    if dim in data.coords:
        return data.sel({dim: float(value)}, method="nearest")
    return data.isel({dim: int(value)})


def _samples(
    data: xr.Dataset, *, snapshot: int | float | None, species: str | None
) -> xr.Dataset:
    """Convert the output layout's ``sample_*`` variables to markers."""
    names = [str(name) for name in data.data_vars if str(name).startswith("sample_")]
    if not names:
        raise ValueError("this plasma-data dataset has no sample_* variables")
    data = data[names]
    if species is not None:
        if "species" not in data.coords:
            raise ValueError("species= needs a species coordinate")
        data = data.sel(species=species)
    if snapshot is not None and "t" in data.dims:
        data = _variable(data, snapshot)
    if "species" in data.dims:
        data = data.stack(marker=("species", "sample"), create_index=False)
    else:
        data = data.rename({"sample": "marker"})
    renames = {}
    for name in data.data_vars:
        match = _SAMPLE.fullmatch(str(name))
        if match is not None:
            axis = match.group(2)
            renames[str(name)] = f"v{axis}" if match.group(1) else axis
    renames.update({"sample_id": "id", "sample_weight": "weighting"})
    data = data.rename({old: new for old, new in renames.items() if old in data})

    positions = [
        name for name in ("x", "y", "z", "rho", "theta", "zeta") if name in data
    ]
    speeds = [name for name in ("vx", "vy", "vz") if name in data]
    valid = None
    if "id" in data:
        identifier = data["id"]
        valid = (identifier != -1) & identifier.notnull()
    elif positions or speeds:
        valid = xr.zeros_like(data["marker"], dtype=bool)
        for name in positions + speeds:
            valid = valid | data[name].notnull()
    if valid is not None:
        if "t" in valid.dims:
            valid = valid.any("t")
        data = data.isel(marker=np.flatnonzero(np.asarray(valid)))
    order = ([dim for dim in ("t",) if dim in data.dims]) + ["marker"]
    data = data.transpose(*order, ...)
    data = _add_labels(data)
    return data


def _beam_markers(data: xr.Dataset) -> xr.Dataset:
    """Split the beam markers' ``position`` and ``velocity`` on ``component``."""
    if "position" not in data:
        if "x" in data:
            return data  # already split
        raise ValueError("beam markers need 'position' on a 'component' dimension")
    if "component" not in data.dims:
        raise ValueError("beam markers need 'position' on a 'component' dimension")
    components = [str(value) for value in np.asarray(data["component"])]
    if not set(components) <= set(_SPATIAL):
        raise ValueError(
            f"unknown position components {components}; expected x, y or z"
        )
    out = data
    for axis in components:
        out[f"{axis}"] = data["position"].sel(component=axis, drop=True)
        if "velocity" in data:
            out[f"v{axis}"] = data["velocity"].sel(component=axis, drop=True)
    out = out.drop_vars(["position", "velocity"], errors="ignore")
    if "component" in out.dims:
        out = out.drop_dims("component")
    if "t" not in out.dims:
        out = out.expand_dims(t=[0.0])
        out["t"].attrs = {"units": "s", "long_name": "time", "label": "$t$"}
    return _add_labels(out)


def markers(
    data: xr.Dataset,
    *,
    snapshot: int | float | None = None,
    species: str | None = None,
) -> xr.Dataset:
    """Convert plasma-data's markers to plasma-plots' marker layout.

    The marker samples of the output layout (``sample_x``, ``sample_vx``, ``sample_weight``
    on ``(t, species, sample)``) become ``x``, ``vx``, ``weighting`` on ``(t, marker)``, with
    the species as a variable over ``marker``; the beam markers' ``position``/``velocity`` on
    ``component`` become ``x``, ``y``, ``z``/``vx``, ``vy``, ``vz``.

    Parameters
    ----------
    data : xarray.Dataset
        A plasma-data output or beam-marker Dataset.
    snapshot : int or float, optional
        Select one record of ``t`` at the conversion (an integer is a position, ``-1`` the
        last; a float the nearest value). Default: keep every record.
    species : str, optional
        One species of the output layout by name. Default: all of them.

    Returns
    -------
    xarray.Dataset
        The markers over ``marker`` (and ``t`` for the samples), the padded rows dropped.

    Raises
    ------
    ValueError
        If ``data`` has neither the output samples nor the beam-marker positions.

    See Also
    --------
    plasma_plots.from_plasma_data : The dataset reader.
    plasma_plots.phase_space.plot_phase_space : The phase-space plot of these markers.

    Examples
    --------
    >>> markers = plasma_plots.from_plasma_data(run).plasma.data.markers(
    ...     snapshot=-1
    ... )
    >>> markers.plasma.plot.phase_space(x="x", v="vx", species="species", t=-1)
    """
    layout = plasma_data_kind(data)
    if layout == "beam-markers":
        return _beam_markers(data)
    if "sample" not in data.dims:
        raise ValueError(
            "this plasma-data dataset has no marker samples ('sample' is missing)"
        )
    return _samples(data, snapshot=snapshot, species=species)


def _density_profiles(
    data: xr.Dataset,
    *,
    x: str | None,
    over: str,
    species: str | None,
    selection: dict,
) -> list[tuple[str, xr.DataArray]]:
    """The density profiles of each species, the other spatial dimensions averaged."""
    if "density" not in data:
        raise KeyError(f"no 'density' variable; the run has {tuple(data.data_vars)}")
    density = data["density"]
    spatial = _spatial(data)
    x = x or (spatial[0] if spatial else None)
    if x is None:
        raise ValueError("density needs a spatial dimension")
    for dim, value in selection.items():
        if dim in density.dims and dim != x:
            density = _selected(density, dim, value)
    extra = [
        dim
        for dim in density.dims
        if dim not in (x, over, "species") and dim not in selection
    ]
    if extra:
        density = density.mean(extra)
    if species is not None:
        density = density.sel(species=species)
    if "species" in density.dims:
        names = [str(value) for value in np.asarray(density["species"])]
        panels = [
            (name, density.isel(species=index)) for index, name in enumerate(names)
        ]
    else:
        panels = [("", density)]
    return panels


def _is_field(name: str, variable: xr.DataArray) -> bool:
    """Whether a variable is an electric or magnetic field on the grid."""
    if name == "potential" or name.startswith(("e_field_", "b_field_")):
        return True
    return variable.attrs.get("units") in ("V", "V/m", "T")


def _field_panels(
    data: xr.Dataset,
    *,
    x: str | None,
    y: str | None,
    t,
    selection: dict,
) -> list[tuple[str, xr.DataArray]]:
    """The 2-D fields of a run at one time, one panel each."""
    spatial = _spatial(data)
    x = x or (spatial[0] if spatial else None)
    y = y or (spatial[1] if len(spatial) > 1 else None)
    if x is None or y is None:
        raise ValueError("fields need two spatial dimensions")
    panels = []
    for name, variable in data.data_vars.items():
        if not _is_field(str(name), variable):
            continue
        spatial_dims = _spatial(data)
        dims = [dim for dim in variable.dims if dim in spatial_dims]
        if "component" in variable.dims or len(dims) < 2 or not set(dims) >= {x, y}:
            continue
        field = variable
        if "t" in field.dims:
            field = _variable(field, t)
        for dim in dims:
            if dim in (x, y):
                continue
            if dim in selection:
                field = _selected(field, dim, selection[dim])
            else:
                field = field.isel({dim: 0})
        panels.append((str(name), field))
    if not panels:
        raise ValueError("the run has no 2-D field to draw")
    return panels


def _scalar_series(data: xr.Dataset) -> list[tuple[str, xr.DataArray]]:
    """The variables with time only."""
    return [
        (str(name), variable)
        for name, variable in data.data_vars.items()
        if variable.dims == ("t",)
    ]


def _constant_scalars(data: xr.Dataset) -> list[tuple[str, xr.DataArray]]:
    """The variables without dimensions."""
    return [
        (str(name), variable)
        for name, variable in data.data_vars.items()
        if not variable.dims
    ]


def plot_density(
    data: xr.Dataset,
    *,
    x: str | None = None,
    over: str = "t",
    species: str | None = None,
    at=None,
    logy: bool = True,
    backend=None,
    **selection,
):
    """Plot one density-profile panel per species, over the time of a plasma-data run.

    The other spatial dimensions are averaged (or selected with ``**selection``), so a 2-D
    run gives the profile along ``x`` averaged over ``y``.

    Parameters
    ----------
    data : xarray.Dataset
        A plasma-data output layout.
    x : str, optional
        The dimension along the profile. Default: the first spatial one.
    over : str, optional
        The dimension drawn as profiles. Default: ``"t"``.
    species : str, optional
        One species by name. Default: one panel per species.
    at : sequence, optional
        The values of ``over`` drawn, as for :func:`plasma_plots.plotting.plot_profiles`.
    logy : bool, optional
        Logarithmic density axis. Default: ``True``.
    backend : {"matplotlib", "plotly", "tikz"}, optional
        The backend of :func:`plasma_plots.figure`.
    **selection
        Dimensions to select before drawing, e.g. ``y=0``.

    Returns
    -------
    plasma_plots.figures.Figure
        The figure, one panel per species.

    See Also
    --------
    plasma_plots.plotting.plot_profiles : The plot of one panel.

    Examples
    --------
    >>> plasma_plots.from_plasma_data(run).plasma.plot.density(x="x")
    """
    from .figures import figure

    panels = _density_profiles(
        data, x=x, over=over, species=species, selection=selection
    )
    with figure(
        len(panels), 1, figsize=(7.0, 2.4 * len(panels)), backend=backend
    ) as fig:
        for index, (name, profile) in enumerate(panels):
            profile.plasma.plot.profiles(
                x=x or _spatial(data)[0],
                over=over,
                at=at,
                logy=logy,
                ax=fig[index],
                title=name or None,
            )
    return fig


def plot_fields(
    data: xr.Dataset,
    *,
    x: str | None = None,
    y: str | None = None,
    t=-1,
    backend=None,
    **selection,
):
    """Plot every 2-D field of a plasma-data run at one time, one panel each.

    Parameters
    ----------
    data : xarray.Dataset
        A plasma-data output layout.
    x, y : str, optional
        The dimensions to draw. Default: the first two spatial ones.
    t : int or float, optional
        The record to draw (an integer is a position, ``-1`` the last). Default: the last.
    backend : {"matplotlib", "plotly", "tikz"}, optional
        The backend of :func:`plasma_plots.figure`.
    **selection
        Dimensions to select before drawing, e.g. ``z=0`` for a 3-D run.

    Returns
    -------
    plasma_plots.figures.Figure
        The figure, one panel per field.

    Examples
    --------
    >>> plasma_plots.from_plasma_data(run).plasma.plot.fields(x="x", y="y", t=-1)
    """
    from .figures import figure

    panels = _field_panels(data, x=x, y=y, t=t, selection=selection)
    with figure(
        len(panels), 1, figsize=(7.0, 2.8 * len(panels)), backend=backend
    ) as fig:
        for index, (name, field) in enumerate(panels):
            field.plasma.plot.slice(
                x=x or _spatial(data)[0],
                y=y or _spatial(data)[1],
                ax=fig[index],
                title=name,
            )
    return fig


def plot_scalars(data: xr.Dataset, *, backend=None):
    """Plot every scalar and time-only variable of a plasma-data run as a time series.

    Parameters
    ----------
    data : xarray.Dataset
        A plasma-data output layout.
    backend : {"matplotlib", "plotly", "tikz"}, optional
        The backend of :func:`plasma_plots.figure`.

    Returns
    -------
    plasma_plots.figures.Figure
        The figure, one panel per series.

    Examples
    --------
    >>> plasma_plots.from_plasma_data(run).plasma.plot.scalars()
    """
    from .figures import figure

    series = _scalar_series(data)
    constants = _constant_scalars(data)
    if not series and not constants:
        raise ValueError("the run has no scalar or time-only variable")
    if not series:
        with figure(1, 1, figsize=(7.0, 2.4), backend=backend) as fig:
            data[list(dict(constants))].plasma.plot.breakdown(ax=fig[0])
        return fig
    with figure(
        len(series), 1, figsize=(7.0, 2.2 * len(series)), backend=backend
    ) as fig:
        for index, (name, values) in enumerate(series):
            values.plasma.plot.timeseries(ax=fig[index], title=name)
    return fig


def plot_overview(
    data: xr.Dataset,
    *,
    x: str | None = None,
    y: str | None = None,
    t=-1,
    at=None,
    backend=None,
    **selection,
):
    """A run at a glance: the density profiles, the fields and the scalar series.

    Parameters
    ----------
    data : xarray.Dataset
        A plasma-data output layout.
    x, y : str, optional
        The profile and slice dimensions. Default: the first two spatial ones.
    t : int or float, optional
        The field record. Default: the last.
    at : sequence, optional
        The records of the density profiles.
    backend : {"matplotlib", "plotly", "tikz"}, optional
        The backend of :func:`plasma_plots.figure`.
    **selection
        Dimensions to select before drawing.

    Returns
    -------
    plasma_plots.figures.Figure
        The figure: one density panel per species, one panel per field, then the scalars.

    Examples
    --------
    >>> plasma_plots.from_plasma_data(run).plasma.plot.overview()
    """
    from .figures import figure

    spatial = _spatial(data)
    x = x or (spatial[0] if spatial else None)
    try:
        density = _density_profiles(
            data, x=x, over="t", species=None, selection=selection
        )
    except KeyError:
        density = []
    try:
        fields = _field_panels(data, x=x, y=y, t=t, selection=selection)
    except ValueError:
        fields = []
    scalars = _scalar_series(data)
    rows = len(density) + len(fields) + (1 if scalars else 0)
    if rows == 0:
        raise ValueError("the run has nothing to draw: no density, field or scalar")
    with figure(rows, 1, figsize=(7.0, 2.4 * rows), backend=backend) as fig:
        index = 0
        for name, profile in density:
            profile.plasma.plot.profiles(
                x=x, over="t", at=at, logy=True, ax=fig[index], title=name or None
            )
            index += 1
        for name, field in fields:
            field.plasma.plot.slice(x=x, y=y, ax=fig[index], title=name)
            index += 1
        if scalars:
            for name, values in scalars:
                values.plasma.plot.timeseries(ax=fig[index], label=name)
            fig[index].legend(fontsize="small")
    return fig
