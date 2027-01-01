"""The figures of a run of any code: what it holds, how to draw it, and the command for that.

A run is anything with ``keys()`` and ``evaluate(name)``, as plasma-data's ``RunOutput``, which
picnic and SAPIC return. :class:`RunPlots` is its ``out.plot``::

    out.plot  # lists the products and their figures
    out.plot("potential")  # the default figure
    out.plot("potential", t=0)  # of another time
    out.plot.save_all("figures")  # the default figure of every product

:func:`plot_command` is the same in the shell, for a code to offer under its own name::

    picnic plot runs/a potential t=0 -o phi.png

A code can add what it alone knows with two methods of its output: ``plot_overlays(array)``
returns the ``overlays`` of a map, e.g. ``{"geometry": electrodes}``, and ``plot_extras()`` the
further figures of the run, a function without arguments by name.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping, Sequence
from itertools import product as combinations
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

__all__ = ["Figure", "RunPlots", "default_figures", "plot_command"]

#: the dimension whose entries are the curves of one figure, if an array has several named ones
_CURVES = "species"
#: the longest name of a quantity that fits on the axis of a figure
_LABEL = 45


class Figure(NamedTuple):
    """A figure of an array: the plot method, its options, and what to select first.

    Attributes
    ----------
    method : str
        The name of a method of ``array.plasma.plot``.
    options : dict
        Its keyword arguments.
    selection : dict
        The entry of each named dimension that has a figure of its own.
    """

    method: str
    options: dict[str, Any]
    selection: dict[str, Any]


def _is_named(array, dim: str) -> bool:
    """Return whether the entries of ``dim`` have names, as species have, and no order."""
    return dim == "species" or (
        dim in array.coords and array[dim].dtype.kind not in "fiubmM"
    )


def _axes(array) -> list[str]:
    """Return the dimensions of ``array`` that can be an axis of a figure, without the time."""
    from .arrays import logical_dims

    logical = [d for d in logical_dims(array) if d in array.dims]
    rest = [d for d in array.dims if d not in logical and d != "t"]
    return [d for d in logical + rest if array.sizes[d] > 1 and not _is_named(array, d)]


def default_figures(array, *, movie: bool = False) -> list[Figure]:
    """Return the figures that show ``array``, without a choice by the user.

    A time series is drawn over ``t``; a product on a line as its profile and one on a plane as a
    map, both at the last time; one in space as the map of its first two axes, in the middle of the
    others. A dimension with named entries (``species``, ``target``) is no axis: its entries are the
    curves of a figure, and a map has a figure for each.

    Parameters
    ----------
    array : xarray.DataArray
        A product of a run.
    movie : bool, optional
        Whether to animate over ``t``. Default: ``False``.

    Returns
    -------
    list of Figure
        The figures; none for a single number, and for a movie of something without space or time.

    Examples
    --------
    >>> default_figures(density)  # dims t, x, species
    [Figure(method='profiles', options={'x': 'x', 'over': 'species', 't': -1}, selection={})]
    """
    axes = _axes(array)
    series = "t" in array.dims and array.sizes["t"] > 1
    named = [d for d in array.dims if _is_named(array, d)]
    fixed = {
        d: array.sizes[d] // 2 if d in axes else 0
        for d in array.dims
        if d not in (*axes[:2], *named, "t")
    }
    if movie and not (series and axes) or not (axes or series):
        return []
    curves = None
    if named and not movie and len(axes) < 2:
        curves = _CURVES if _CURVES in named else named[-1]
    if movie:
        method = "line_animation" if len(axes) == 1 else "animation"
        options = dict(zip(("x", "y"), axes, strict=False))
    elif not axes:
        method, options = ("profiles", {"x": "t"}) if curves else ("timeseries", {})
    elif len(axes) == 1:
        method, options = "profiles" if curves else "lineout", {"x": axes[0]}
    else:
        method, options = "slice", {"x": axes[0], "y": axes[1]}
    if curves:
        options["over"] = curves
    if axes and not movie and "t" in array.dims:
        fixed["t"] = -1
    apart = [d for d in named if d != curves]
    entries = [
        array[d].values.tolist() if d in array.coords else range(array.sizes[d])
        for d in apart
    ]
    return [
        Figure(method, {**options, **fixed}, dict(zip(apart, each, strict=True)))
        for each in combinations(*entries)
    ]


def _select(array, selection: Mapping[str, Any]):
    """Select along dims: an integer is a position, a float the nearest value, a text a name."""
    for dim, value in selection.items():
        named = _is_named(array, dim)
        if isinstance(value, str) or (named and not isinstance(value, int)):
            if dim not in array.coords or value not in array[dim].values:
                known = array[dim].values if dim in array.coords else []
                raise ValueError(
                    f"{dim} has no {value!r}; it has {', '.join(map(str, known)) or 'no names'}"
                )
            array = array.sel({dim: value})
        elif isinstance(value, (int, np.integer)):
            try:
                array = array.isel({dim: value})
            except IndexError:
                raise ValueError(
                    f"{dim} has {array.sizes[dim]} entries, so {value} is none of them"
                ) from None
        else:
            array = array.sel({dim: value}, method="nearest")
    return array


def _short_label(array, name: str):
    """Give ``array`` its product's name as label, if its own one is a whole sentence."""
    if len(str(array.attrs.get("long_name", ""))) <= _LABEL:
        return array
    return array.assign_attrs(long_name=name.replace("_", " "))


def _title(array, figure: Figure, selection: Mapping[str, Any]) -> str:
    """Return the title of a default figure: the quantity, the entries selected and the time."""
    parts = [str(array.attrs.get("long_name") or array.name or "")]
    parts += [str(each) for each in figure.selection.values()]
    parts += [str(v) for d, v in selection.items() if isinstance(v, str) and d != "t"]
    time = array.coords.get("t")
    if time is not None:
        if time.ndim:
            time = time[figure.options["t"]] if "t" in figure.options else None
        if time is not None:
            units = time.attrs.get("units", "")
            parts.append(f"t = {float(time):.4g} {units}".rstrip())
    return ", ".join(part for part in parts if part)


def _words(array) -> str:
    """Return which figures ``array`` has, for the list of products."""
    figures = default_figures(array)
    if not figures:
        return "a single value"
    method, options, _ = figures[0]
    word = {"slice": "map", "timeseries": "time series"}.get(method, "profile")
    if options.get("x") == "t":
        word = "time series"
    if len(figures) > 1:
        word += f" ({len(figures)})"
    return word + (", movie" if default_figures(array, movie=True) else "")


def _text(error: Exception) -> str:
    """Return the text of an error; that of a KeyError would come with quotes."""
    return str(error.args[0] if isinstance(error, KeyError) and error.args else error)


class RunPlots:
    """The figures of a run: ``out.plot``.

    Parameters
    ----------
    run : plasma_data.RunOutput
        The output of a run, or anything else with ``keys()`` and ``evaluate(name)``.

    Examples
    --------
    >>> out.plot  # the products and their figures
    >>> out.plot("density", species="e-").save("density.png")
    """

    def __init__(self, run: Any) -> None:
        self._run = run

    def _extras(self) -> Mapping[str, Callable[[], Any]]:
        extras = getattr(self._run, "plot_extras", None)
        return extras() if extras is not None else {}

    def names(self) -> list[str]:
        """Return the names that can be drawn: the products, then the code's own figures.

        Returns
        -------
        list of str
            The names.
        """
        return [*self._run.keys(), *self._extras()]

    def _product(self, name: str):
        if name not in self._run.keys():
            from .cli import _suggest

            raise KeyError(
                f"no product {name!r}{_suggest(name, self.names())}; "
                f"the run has {', '.join(self.names())}"
            )
        return self._run.evaluate(name)

    def table(self) -> str:
        """Return the products as a table: dimensions, units and figures.

        It reads every product once, one after the other.

        Returns
        -------
        str
            The table.
        """
        from .cli import _table

        rows = []
        for name in self._run.keys():
            array = self._run.evaluate(name)
            dims = ", ".join(array.dims) or "-"
            rows.append((name, dims, array.attrs.get("units", ""), _words(array)))
        rows += [(name, "-", "", "figure of the code") for name in self._extras()]
        return _table(rows, ("Product", "Dimensions", "Units", "Figures"))

    def figures(
        self,
        name: str,
        *,
        method: str | None = None,
        movie: bool = False,
        output: str | Path | None = None,
        show: bool = False,
        **options: Any,
    ) -> dict[str, Any]:
        """Draw a product, with a figure for each named entry that needs one.

        Parameters
        ----------
        name : str
            A name of :meth:`names`.
        method : str, optional
            A method of ``array.plasma.plot``. Default: that of :func:`default_figures`.
        movie : bool, optional
            Whether to animate over ``t``. Default: ``False``.
        output : str or pathlib.Path, optional
            The file the figure is for; ``.html`` draws with Plotly and ``.tex`` with TikZ. It is
            not written here. Default: none.
        show : bool, optional
            Whether an interactive method is allowed. Default: ``False``.
        **options
            A dimension of the product, to select from (``t=0`` is a position, ``t=1e-9`` the
            nearest value, ``species="e-"`` a name), or an option of the plot method.

        Returns
        -------
        dict of str to object
            What the plot method returned, by the entries it is of (``""`` for one figure).

        Raises
        ------
        ValueError
            If the product has no such figure or entry.
        KeyError
            If the run has no such product.
        """
        from .cli import _call_plot

        extras = self._extras()
        if name in extras and name not in self._run.keys():
            if options or method or movie:
                raise ValueError(f"{name} has no options")
            return {"": extras[name]()}
        array = _short_label(self._product(name), name)
        selection = {
            key: options.pop(key)
            for key, value in list(options.items())
            # x="y" is the axis of a figure, not a place on x
            if key in array.dims
            and not (isinstance(value, str) and value in array.dims)
        }
        array = _select(array, selection)
        if method is not None:
            chosen = [Figure(method, {}, {})]
        else:
            chosen = default_figures(array, movie=movie)
        if not chosen:
            kind = "movie" if movie else "figure"
            left = ", ".join(array.dims) or "no dimension"
            value = f": {array.item():.6g}" if array.size == 1 else ""
            raise ValueError(f"{name} has no {kind} with {left} left{value}")
        drawn = {}
        overlays = getattr(self._run, "plot_overlays", None)
        for figure in chosen:
            part = _select(array, figure.selection)
            given = {**figure.options, **options}
            if figure.method in ("lineout", "profiles", "timeseries"):
                given.setdefault("title", _title(part, figure, selection))
            if overlays is not None and figure.method in ("slice", "animation"):
                more = overlays(part)
                if more:
                    given["overlays"] = {**more, **given.get("overlays", {})}
            drawn["-".join(map(str, figure.selection.values()))] = _call_plot(
                part, figure.method, given, output, show=show
            )
        return drawn

    def save(
        self, name: str, path: str | Path, *, dpi: int | None = None, **options: Any
    ) -> list[str]:
        """Draw a product into a file; several figures have their entries in the file names.

        Parameters
        ----------
        name : str
            A name of :meth:`names`.
        path : str or pathlib.Path
            The file; its ending is the format.
        dpi : int, optional
            The resolution of an image.
        **options
            As for :meth:`figures`.

        Returns
        -------
        list of str
            The files written.
        """
        import matplotlib.pyplot as plt

        from .cli import _file_stem, _save_result

        path = Path(path)
        written: list[str] = []
        try:
            for entry, result in self.figures(name, output=path, **options).items():
                stem = f"{path.stem}-{_file_stem(entry)}" if entry else path.stem
                file = path.with_name(stem.replace(" ", "_") + path.suffix)
                written += _save_result(result, file, dpi=dpi)
        finally:
            plt.close("all")
        return written

    def save_all(
        self,
        folder: str | Path,
        *,
        format: str = "png",
        dpi: int | None = None,
        log: Callable[[str], Any] = print,
    ) -> list[str]:
        """Save the default figures of every product; one that fails does not stop the rest.

        Parameters
        ----------
        folder : str or pathlib.Path
            Where to save them; made if missing.
        format : str, optional
            The ending of the files. Default: ``"png"``.
        dpi : int, optional
            The resolution of images.
        log : callable, optional
            Gets a line for each file and each product without one. Default: ``print``.

        Returns
        -------
        list of str
            The files written.
        """
        from .cli import _file_stem

        written: list[str] = []
        for name in self.names():
            path = Path(folder) / f"{_file_stem(name)}.{format.lstrip('.')}"
            try:
                files = self.save(name, path, dpi=dpi)
            except Exception as error:  # noqa: BLE001 -- a broken figure, not the last one
                log(f"skipped {name}: {_text(error)}")
                continue
            for file in files:
                log(f"wrote {file}")
            written += files
        return written

    def __call__(self, name: str, **options: Any):
        """Draw a product and return its figure; a dict of them if it has several.

        Parameters
        ----------
        name : str
            A name of :meth:`names`.
        **options
            As for :meth:`figures`.

        Returns
        -------
        PlotResult or dict of str to PlotResult
            The figure, with ``save``.
        """
        drawn = self.figures(name, **options)
        return next(iter(drawn.values())) if len(drawn) == 1 else drawn

    def __repr__(self) -> str:
        """Return the table of the products."""
        return self.table()


def _parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        usage=f"{prog} RUN [PRODUCT [key=value ...]] [options]",
        description="List what a run holds, or draw it.",
        epilog=(
            f"  {prog} runs/a                          what the run has\n"
            f"  {prog} runs/a --all                    the figures of everything\n"
            f"  {prog} runs/a potential                the default figure\n"
            f"  {prog} runs/a potential t=0 -o phi.png another time, into a file\n"
            f"  {prog} runs/a density species=e- --movie\n"
            f"  {prog} runs/a potential --list         its other figures\n"
            f"  {prog} --about lineout                 the options of one\n\n"
            "t=0 and t=-1 are the first and the last record, t=1e-9 the nearest time; the same "
            "for x, y and z.\nThe other key=value are options of the figure, e.g. logy=true."
        ),
    )
    parser.add_argument("run", metavar="RUN", nargs="?", help="the folder of the run")
    parser.add_argument(
        "product", metavar="PRODUCT", nargs="?", help="what to draw; default: list all"
    )
    parser.add_argument(
        "options", metavar="key=value", nargs="*", help="a place, a time or an option"
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="FILE",
        help="the file, whose ending is the format (default: PRODUCT.png, or .gif for a movie, "
        "in RUN/figures); the folder with --all",
    )
    parser.add_argument("--all", action="store_true", help="draw every product")
    parser.add_argument("--movie", action="store_true", help="animate over the time")
    parser.add_argument(
        "--as",
        dest="method",
        metavar="FIGURE",
        help="another figure than the default one, e.g. lineout",
    )
    parser.add_argument(
        "--list", action="store_true", help="list the figures for PRODUCT"
    )
    parser.add_argument(
        "--about", metavar="FIGURE", help="explain a figure and its options"
    )
    parser.add_argument(
        "--show", action="store_true", help="open a window; writes a file only with -o"
    )
    parser.add_argument("--dpi", type=int, help="the resolution of images")
    return parser


def _about(name: str, prog: str) -> str:
    """Return the signature and the documentation of a plot method."""
    import inspect

    from .accessors import ArrayPlots
    from .cli import _suggest

    method = None if name.startswith("_") else getattr(ArrayPlots, name, None)
    if not inspect.isfunction(method):
        known = [n for n, _ in inspect.getmembers(ArrayPlots, inspect.isfunction)]
        raise ValueError(
            f"there is no figure {name!r}{_suggest(name, [n for n in known if n[0] != '_'])}"
        )
    parameters = list(inspect.signature(method).parameters.values())[1:]
    signature = inspect.Signature(parameters)
    use = f"{prog} RUN PRODUCT --as {name} key=value ..."
    return f"{use}\n\n{name}{signature}\n\n{inspect.getdoc(method)}"


def plot_command(
    arguments: Sequence[str],
    *,
    prog: str,
    open_run: Callable[[Path], Any] | None = None,
) -> int:
    """List or draw what a run holds: the body of ``picnic plot`` and ``sapic plot``.

    Parameters
    ----------
    arguments : sequence of str
        The arguments after the name of the command.
    prog : str
        The name of the command, for its help and its errors, e.g. ``"picnic plot"``.
    open_run : callable, optional
        Opens the folder. Default: ``plasma_data.open_run``, for the run of any code.

    Returns
    -------
    int
        0, or 2 if something is wrong with the arguments or the run.

    Examples
    --------
    >>> plot_command(
    ...     ["runs/a", "potential", "t=0", "-o", "phi.png"], prog="picnic plot"
    ... )
    wrote phi.png
    0
    """
    from .cli import CLIError, _parse_options, plot_methods

    parser = _parser(prog)
    args = parser.parse_intermixed_args(list(arguments))
    try:
        if args.about:
            print(_about(args.about, prog))
            return 0
        if args.run is None:
            parser.error("give the folder of a run")
        if args.all and (args.product or args.movie or args.method or args.show):
            parser.error("--all draws everything: give only the folder of the run")
        if args.movie and args.method:
            parser.error("give either --movie or --as FIGURE")
        if args.product is None and (args.movie or args.method or args.list):
            parser.error("give a product too")
        options = _parse_options(args.options)
        if open_run is None:
            from plasma_data import open_run
        folder = Path(args.run)
        plots = RunPlots(open_run(folder))
        if not args.show:
            import matplotlib

            matplotlib.use("Agg")  # also where there is no display
        if args.all:
            written = plots.save_all(args.output or folder / "figures", dpi=args.dpi)
            return 0 if written else 2
        if args.product is None:
            print(plots.table())
            print(f"\nDraw one:  {prog} {folder} PRODUCT")
            print(f"Draw all:  {prog} {folder} --all")
            return 0
        if args.list:
            print("\n".join(plot_methods(plots._product(args.product))))
            print(f"\nDraw one:     {prog} {folder} {args.product} --as FIGURE")
            print(f"Its options:  {prog} --about FIGURE")
            return 0
        chosen = {"method": args.method, "movie": args.movie, **options}
        output = args.output
        if output is None and not args.show:
            from .cli import _file_stem

            ending = "gif" if args.movie else "png"
            output = folder / "figures" / f"{_file_stem(args.product)}.{ending}"
        if args.show:
            from .cli import _save_result, _show_result

            for entry, result in plots.figures(
                args.product, output=output, show=True, **chosen
            ).items():
                if output is not None:
                    file = Path(output)
                    name = f"{file.stem}-{entry}" if entry else file.stem
                    for each in _save_result(
                        result, file.with_name(name + file.suffix), dpi=args.dpi
                    ):
                        print(f"wrote {each}")
                _show_result(result)
            return 0
        for file in plots.save(args.product, output, dpi=args.dpi, **chosen):
            print(f"wrote {file}")
    except (CLIError, KeyError, OSError, TypeError, ValueError, ImportError) as error:
        print(
            f"{prog}: error: {_text(error).replace('plasma-plots help', prog + ' --about')}",
            file=sys.stderr,
        )
        return 2
    return 0
