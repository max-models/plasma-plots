"""Interactive Plotly versions of the plots: ``backend="plotly"``.

Every accessor plot that draws with Matplotlib (``array.plasma.plot.*``,
``dataset.plasma.plot.*``, ``out.plot.*``) takes ``backend="plotly"``. The plot is drawn with
Matplotlib as usual, off screen, and the drawn figure is converted into a Plotly figure: the same
data, color limits, fits, reference curves, labels and layout, but with hover values, zoom and,
for animations and viewers, a slider in the browser. The two backends cannot disagree about what
they show, because there is only one drawing code path.

>>> result = phi.plasma.plot.slice(
...     coords="physical", plane="XY", t=-1, eta3=0, backend="plotly"
... )
>>> result.fig  # a plotly.graph_objects.Figure
>>> result.save("phi.html")  # a standalone page; .png/.pdf/.svg need kaleido
>>> # the default for every plot from now on
>>> plasma_plots.set_backend("plotly")

Plots return a :class:`~plasma_plots.plotting.PlotResult` with either backend (``fit_results``
and ``data`` included); animations and viewers return one too, whose figure has a slider. Plotly
is optional: ``uv pip install "plasma-plots[plotly]"``.

For a web page, ``result.save("phi.plotly.json")`` writes a web figure (:func:`web_figure`):
Plotly JSON without plotly.js and without a look of its own, which the ``PlotlyFigure``
component of the max-models docs theme embeds in the site's colours, animations included
(``uv pip install "plasma-plots[web]"``).

The conversion itself is maxplotlib's, for any Matplotlib figure:
``maxplotlib.backends.plotly.figure_to_plotly`` and ``animation_to_plotly``, and here
:meth:`~plasma_plots.plotting.PlotResult.to_plotly`.
"""

from __future__ import annotations

import base64
import contextlib
import contextvars
import functools
import inspect
import io
import re
import warnings

import numpy as np

BACKENDS = ("matplotlib", "plotly", "tikz")

_default = "matplotlib"
# inside a plot method: nested accessor calls draw with Matplotlib (the outermost call converts)
_drawing = contextvars.ContextVar("plasma_plots_drawing", default=False)
# how many plot methods are running, one inside the other
_depth = contextvars.ContextVar("plasma_plots_depth", default=0)
# the result lists of the figures being composed with plasma_plots.figure, innermost last
_collecting: list[list] = []


def _check(backend):
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; expected one of {BACKENDS}")
    return backend


# ---------------------------------------------------------------------------------------------
# Choosing the backend
# ---------------------------------------------------------------------------------------------
def set_backend(backend: str) -> str:
    """Set the backend of every plot that does not pass ``backend=`` itself.

    Parameters
    ----------
    backend : {"matplotlib", "plotly", "tikz"}
        The new default (``"tikz"``: see :mod:`plasma_plots.tikz_backend`).

    Returns
    -------
    str
        The previous default, e.g. to restore it afterwards.

    Raises
    ------
    ValueError
        If ``backend`` is not ``"matplotlib"``, ``"plotly"`` or ``"tikz"``.

    See Also
    --------
    get_backend : The current default.

    Examples
    --------
    >>> previous = plasma_plots.set_backend("plotly")
    >>> phi.plasma.plot.slice(t=-1, eta3=0)  # a Plotly figure
    >>> plasma_plots.set_backend(previous)
    """
    global _default
    previous, _default = _default, _check(backend)
    return previous


def converter():
    """The module that converts Matplotlib figures to Plotly, ``maxplotlib.backends.plotly``.

    Returns
    -------
    module
        With ``figure_to_plotly``, ``animation_to_plotly``, ``plotly_text`` and others.

    Raises
    ------
    ImportError
        If maxplotlib, or a version with the conversion, is not installed.
    """
    try:
        from maxplotlib.backends import plotly

        plotly.figure_to_plotly  # noqa: B018 - missing in maxplotlib 0.3
    except (ImportError, AttributeError) as error:
        raise ImportError(
            'backend="plotly" needs plotly and a newer maxplotlib: '
            'uv pip install "plasma-plots[plotly]"'
        ) from error
    return plotly


def set_math(mode: str) -> str:
    """Set how the formulas of labels (Matplotlib's ``$...$`` mathtext) reach Plotly figures.

    With ``"unicode"`` (the default) a formula becomes Unicode text with sub- and superscripts.
    With ``"latex"`` it is kept as LaTeX, which plotly.js typesets with MathJax: on the max-models
    docs sites, in the pictures kaleido draws, and in the HTML pages
    :meth:`~plasma_plots.plotting.PlotResult.save` writes. The mode applies when a figure is
    converted, so set it before plotting. See ``maxplotlib.backends.plotly.set_math``.

    Parameters
    ----------
    mode : {"unicode", "latex"}
        The new mode.

    Returns
    -------
    str
        The previous mode, e.g. to restore it afterwards.

    Raises
    ------
    ValueError
        If ``mode`` is not ``"unicode"`` or ``"latex"``.
    ImportError
        If maxplotlib is not installed.

    See Also
    --------
    get_math : The current mode.

    Examples
    --------
    >>> plasma_plots.set_backend("plotly")
    >>> plasma_plots.set_math("latex")  # e.g. in the first cell of a docs notebook
    """
    return converter().set_math(mode)


def get_math() -> str:
    """Return how the formulas of labels reach Plotly figures.

    Returns
    -------
    str
        ``"unicode"`` (the default) or ``"latex"``.

    See Also
    --------
    set_math : Changes it.
    """
    return converter().get_math()


def get_backend() -> str:
    """Return the backend of plots that do not pass ``backend=`` themselves.

    Returns
    -------
    str
        ``"matplotlib"`` (the default), ``"plotly"`` or ``"tikz"``.

    See Also
    --------
    set_backend : Changes it.
    """
    return _default


def resolve_backend(backend: str | None) -> str:
    """The backend a plot draws with: ``backend``, or the default if it is ``None``.

    Inside another plot (e.g. ``ArrayPlots.slice`` calling ``SliceView.slice``) it is always
    ``"matplotlib"``: the outermost call converts the finished figure.

    Parameters
    ----------
    backend : {"matplotlib", "plotly", "tikz"} or None
        The backend asked for.

    Returns
    -------
    str
        ``"matplotlib"``, ``"plotly"`` or ``"tikz"``.
    """
    if _drawing.get():
        return "matplotlib"
    return _default if backend is None else _check(backend)


def _plotly():
    try:
        import plotly.graph_objects as go
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError(
            'backend="plotly" needs plotly: uv pip install "plasma-plots[plotly]"'
        ) from error
    return go


@contextlib.contextmanager
def _offscreen():
    """Draw without showing anything, and close every figure created meanwhile."""
    import matplotlib.pyplot as plt

    before = set(plt.get_fignums())
    try:
        with plt.ioff():
            yield
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)


def _plotly_result(figure, result):
    from .plotting import PlotResult

    return PlotResult(
        figure, None, list(figure.data), list(result.fit_results), dict(result.data)
    )


PLOTLY_MIME = "application/vnd.plotly.v1+json"


#: The width, in pixels, at which a docs page shows a figure, roughly. A figure laid out wider
#: than this (e.g. a row of three Matplotlib panels, 13 inches at 100 px per inch) is shrunk to
#: the page, so :func:`web_figure` shrinks its text with it, as an image of the figure would be.
PAGE_PIXELS = 800


def _scale_fonts(node, factor: float) -> None:
    """Scale every explicit font size (``font``, ``tickfont``, ...) in a layout, in place."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key.endswith("font") and isinstance(value, dict) and "size" in value:
                value["size"] = round(value["size"] * factor, 1)
            else:
                _scale_fonts(value, factor)
    elif isinstance(node, list):
        for item in node:
            _scale_fonts(item, factor)


def _page_font(figure) -> dict:
    """The figure as a dict, its text scaled down when it is laid out wider than a page.

    The theme draws every figure at the page's width with its own font size (12 px at most), so
    a wide multi-panel figure, whose panels were laid out for its own width, has its axis titles
    and tick labels run into the neighbouring panels. Its font is scaled by the ratio of the page
    to the figure, not below 9 px, unless the figure sets a font size itself.
    """
    import copy
    import json

    import plotly.io as pio

    spec = (
        copy.deepcopy(figure)
        if isinstance(figure, dict)
        else json.loads(pio.to_json(figure, validate=False))
    )
    layout = spec.setdefault("layout", {})
    width = layout.get("width")
    font = layout.get("font") or {}
    if width and width > PAGE_PIXELS and "size" not in font:
        size = max(9.0, round(12 * PAGE_PIXELS / width, 1))
        _scale_fonts(
            layout, size / 12
        )  # the panel titles and other text with a size of its own
        layout["font"] = {**font, "size": size}
    return spec


def web_figure(figure, **hints) -> dict:
    """A Plotly figure as a web figure, the format of ``maxplotlib.web``.

    Plotly JSON for a page of a max-models docs site: no template, no fixed size, transparent
    backgrounds, the palette position of each trace in a default colour
    (``trace.meta["color_slot"]``) and hints for the page in ``layout.meta["web"]``. The theme's
    ``PlotlyFigure`` component gives it the site's colours in light and dark mode.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure or dict
        The figure.
    **hints
        ``title``, ``alt`` (a text alternative), ``aspect`` (width over height) and
        ``white_plot`` (keep a white plot area and the figure's own colours in dark mode), as
        for ``maxplotlib.web.web_figure``. ``white_plot`` is off by default, also for a figure
        converted from Matplotlib: the theme draws its black and white in the page's colours.

    Returns
    -------
    dict
        ``data``, ``layout`` and, for an animation, ``frames``.

    Raises
    ------
    ImportError
        If maxplotlib (with ``maxplotlib.web``) is not installed.

    Examples
    --------
    >>> web = web_figure(result.fig, alt="Field energy over time")
    """
    try:
        from maxplotlib.web import web_figure as convert
    except ImportError as error:
        raise ImportError(
            "web figures need maxplotlib (with maxplotlib.web): "
            'uv pip install "plasma-plots[web]"'
        ) from error
    hints.setdefault("white_plot", False)
    return convert(_page_font(figure), **hints)


def save_posters(figure, stem, *, width: int = 800) -> list[str]:
    """Write pictures of a Plotly figure for a docs page, for light and dark mode.

    A page shows them until plotly.js has drawn the figure, and in its place without JavaScript
    (the ``poster`` and ``posterDark`` of the docs theme's ``PlotlyFigure``). Both have a
    transparent background and the theme's text colours; an animation shows its first frame. Written by
    ``maxplotlib.web.write_posters``; needs kaleido.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure
        The figure.
    stem : str or pathlib.Path
        The files' path without the extension: ``<stem>.png`` and ``<stem>.dark.png``.
    width : int, optional
        Width in pixels; the height follows the figure's aspect ratio. Default: 800.

    Returns
    -------
    list of str
        The paths written.

    Raises
    ------
    ImportError
        If maxplotlib (with ``maxplotlib.web.write_posters``) is not installed.

    Examples
    --------
    >>> save_posters(result.fig, "docs/public/plotly/energy")
    """
    try:
        from maxplotlib.web import write_posters
    except ImportError as error:
        raise ImportError(
            "posters need maxplotlib (with maxplotlib.web.write_posters): "
            'uv pip install "plasma-plots[web]"'
        ) from error
    # like the web figure: the theme draws a converted figure's black and white in its colours,
    # and a figure wider than a page gets the smaller text
    return write_posters(_page_font(figure), stem, width=width, white_plot=False)


def _notebook_figure(figure, title):
    """The figure's JSON for a notebook, with the palette slots and hints of a web figure.

    It keeps its own look (template, backgrounds) for Jupyter, but not a fixed size: the figure
    fills the notebook cell, and the docs page built from the notebook, which draws it in the
    site's colours, sizes it by the ``aspect`` hint (a fixed width would overflow the page).
    """
    import json

    import plotly.io as pio

    plain = json.loads(pio.to_json(figure, validate=False))
    web = web_figure(plain, title=title)
    layout = web["layout"]
    for key in ("template", "paper_bgcolor", "plot_bgcolor"):
        if key in plain.get("layout", {}):
            layout[key] = plain["layout"][key]
        else:
            layout.pop(key, None)
    for key, axis in layout.items():  # automargin only where the figure set it
        own = plain.get("layout", {}).get(key)
        if re.fullmatch(r"[xy]axis\d*", key) and isinstance(axis, dict):
            if not (isinstance(own, dict) and "automargin" in own):
                axis.pop("automargin", None)
    return web


def display_bundle(figure, *, title: str | None = None):
    """The notebook output of a Plotly figure: its JSON, an HTML copy and a text line.

    ``application/vnd.plotly.v1+json`` is what JupyterLab renders and what docs sites built from
    the notebook embed as an interactive chart (the output's metadata has the key
    ``"plotly-figure"``); ``text/html`` loads plotly.js from its CDN for other front ends. The
    JSON also carries the palette slots and hints of a web figure
    (:func:`web_figure`), so the docs site recolours it as it does a saved ``.plotly.json``.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure
        The figure.
    title : str, optional
        A caption, in the output's ``"plotly-figure"`` metadata. Default: the figure's caption
        (``layout.meta["caption"]``), if it has one.

    Returns
    -------
    tuple of dict
        The MIME bundle and its metadata, as for ``IPython.display.display(..., raw=True)``.
    """
    import plotly.io as pio

    if title is None:
        meta = figure.layout.meta
        title = meta.get("caption") if isinstance(meta, dict) else None
    data = {
        PLOTLY_MIME: _notebook_figure(figure, title),
        "text/html": pio.to_html(
            figure,
            full_html=False,
            include_plotlyjs="cdn",
            include_mathjax=converter().mathjax_source(figure),
            config={"responsive": True},
        ),
        "text/plain": f"<Plotly figure: {len(figure.data)} traces>",
    }
    info = {} if title is None else {"title": title}
    return data, {"plotly-figure": info}


def _is_plotly(figure) -> bool:
    return type(figure).__module__.startswith("plotly")


def _is_animation(obj) -> bool:
    from matplotlib.animation import FuncAnimation

    return isinstance(obj, FuncAnimation)


def viewer_to_plotly(viewer):
    """Convert a slider viewer into a Plotly figure with one slider.

    The Matplotlib viewer has one slider per remaining dimension; a Plotly figure can combine only
    one, so exactly one dimension besides the two drawn may be left with more than one value.

    Parameters
    ----------
    viewer : plasma_plots.plotting.InteractiveSliceViewer
        The viewer (drawn or not).

    Returns
    -------
    PlotResult
        The Plotly figure, with a slider over the remaining dimension (a static slice if there is
        none).

    Raises
    ------
    ValueError
        If more than one dimension remains to slide over.

    See Also
    --------
    plasma_plots.plotting.PlotResult.to_plotly : The same for a plot result.
    """
    from .plotting import PlotResult, View, _select, animate_slices, plot_slice

    data = _select(viewer.data, viewer.view)
    x, y = viewer.view.x, viewer.view.y
    if x is None or y is None:
        candidates = [dim for dim in data.dims if dim != viewer.view.sweep]
        if len(candidates) < 2:
            raise ValueError("viewer needs two display dimensions")
        x, y = candidates[:2]
    controls = [dim for dim in data.dims if dim not in (x, y)]
    single = [dim for dim in controls if data.sizes[dim] == 1]
    data = data.isel({dim: 0 for dim in single})
    controls = [dim for dim in controls if dim not in single]
    if len(controls) > 1:
        raise ValueError(
            f"a Plotly viewer has one slider, but {controls} remain; select all but one of them (e.g. {controls[-1]}=0)"
        )
    base = View(x=x, y=y, coordinates=viewer.view.coordinates, plane=viewer.view.plane)
    options = dict(viewer.options)
    if not controls:
        result = plot_slice(data, view=base, **options)
        return _plotly_result(converter().figure_to_plotly(result.fig), result)
    sweep = controls[0]
    view = View(
        x=x,
        y=y,
        sweep=sweep,
        coordinates=viewer.view.coordinates,
        plane=viewer.view.plane,
    )
    animation = animate_slices(data, view=view, **options)
    figure = converter().animation_to_plotly(animation, play=False)
    return PlotResult(figure, None, list(figure.data))


def _drawn_as_plotly(draw):
    """Run ``draw`` off screen and convert what it returns."""
    from .mpi import SkippedPlot
    from .plotting import InteractiveSliceViewer, PlotResult

    _plotly()  # fail before drawing if plotly is missing
    with _offscreen():
        result = draw()
        if isinstance(result, SkippedPlot) or result is None:
            return result
        if isinstance(result, PlotResult):
            if _is_plotly(result.fig):
                return result
            return _plotly_result(converter().figure_to_plotly(result.fig), result)
        if isinstance(result, InteractiveSliceViewer):
            return viewer_to_plotly(result)
        if _is_animation(result):
            figure = converter().animation_to_plotly(result)
            return PlotResult(figure, None, list(figure.data))
    raise TypeError(f"cannot convert a {type(result).__name__} to Plotly")


def with_backend(method):
    """Give an accessor plot method the ``backend`` option.

    The decorated method declares ``backend=None`` in its signature (so that its docs and
    ``help()`` show it) and draws with Matplotlib as before; with ``backend="plotly"`` or
    ``backend="tikz"`` (or that default, see :func:`set_backend`) the decorator draws off screen
    and returns the converted result instead (see :mod:`plasma_plots.tikz_backend`). An ``ax``
    given with either raises ``TypeError``, since such a figure cannot be drawn into a
    Matplotlib axes.

    Parameters
    ----------
    method : callable
        A method returning a ``PlotResult``, a ``FuncAnimation`` or an
        ``InteractiveSliceViewer``.

    Returns
    -------
    callable
        The method with the ``backend`` option.
    """
    signature = inspect.signature(method)
    if "backend" not in signature.parameters:
        raise TypeError(f"{method.__qualname__} must declare a backend parameter")

    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        arguments = signature.bind(*args, **kwargs).arguments
        backend = resolve_backend(arguments.get("backend"))
        token, depth = _drawing.set(True), _depth.set(_depth.get() + 1)
        try:
            if backend == "matplotlib":
                result = method(*args, **kwargs)
                if _collecting and _depth.get() == 1:  # a panel of plasma_plots.figure
                    _collecting[-1].append(result)
                return result
            ax = arguments.get("ax", (arguments.get("options") or {}).get("ax"))
            if ax is not None:
                raise TypeError(
                    f"ax= draws into a Matplotlib axes; it cannot be combined with backend={backend!r}"
                )
            if backend == "tikz":
                from .tikz_backend import _drawn_as_tikz

                return _drawn_as_tikz(lambda: method(*args, **kwargs))
            return _drawn_as_plotly(lambda: method(*args, **kwargs))
        finally:
            _drawing.reset(token)
            _depth.reset(depth)

    return wrapper
