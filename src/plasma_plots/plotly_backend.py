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

The conversion itself is also available for any Matplotlib figure drawn with the plotting
functions: :func:`to_plotly`, :func:`animation_to_plotly` and
:meth:`~plasma_plots.plotting.PlotResult.to_plotly`.

What converts: lines, markers and scatters (also colored by a value), bars (``ax.bar``,
``ax.barh`` and histograms), meshes (heatmaps on
rectilinear grids; on mapped, curvilinear grids an image of the mesh with the values under the
cursor), images of values (``imshow`` with a colormap, as heatmaps over their extent), contour lines, quivers, colored line collections, horizontal and vertical lines and
bands, annotations, colorbars, legends, log axes, twin axes, 3-D lines and scatters, shared and
equal-aspect axes, and titles. Mathtext labels (``$\\omega$``, ``$p_0$``) become Unicode and
sub/superscripts. Anything else is left out with a :class:`ConversionWarning`.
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
PX_PER_INCH = 100.0
PX_PER_PT = PX_PER_INCH / 72.0
#: The longer side, in pixels, of the image a mesh on a mapped (curvilinear) grid is drawn as. Lower it
#: for smaller pages, e.g. of long animations: ``plasma_plots.plotly_backend.IMAGE_PIXELS = 600``.
IMAGE_PIXELS = 1200
#: How exactly an animation keeps the values of its heatmaps, as a fraction of their range (or of the
#: color range, if that is smaller). Rounded values compress several times better, so a page with an
#: animation loads quickly; 1e-3 is finer than the colors and as fine as the numbers shown under the
#: cursor. ``0`` keeps every value as it is.
FRAME_PRECISION = 1e-3

_default = "matplotlib"
MATH_MODES = ("unicode", "latex")
# how formulas in labels reach Plotly: as Unicode text, or as LaTeX for MathJax (see set_math)
_math_mode = "unicode"
# inside a plot method: nested accessor calls draw with Matplotlib (the outermost call converts)
_drawing = contextvars.ContextVar("plasma_plots_drawing", default=False)
# how many plot methods are running, one inside the other
_depth = contextvars.ContextVar("plasma_plots_depth", default=0)
# the result lists of the figures being composed with plasma_plots.figure, innermost last
_collecting: list[list] = []


class ConversionWarning(UserWarning):
    """A part of a Matplotlib figure that has no Plotly counterpart here and is left out."""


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


def set_math(mode: str) -> str:
    """Set how the formulas of labels (Matplotlib's ``$...$`` mathtext) reach Plotly figures.

    With ``"unicode"`` (the default) a formula becomes Unicode text with sub- and superscripts,
    which every Plotly front end shows. With ``"latex"`` a label with a formula is kept as LaTeX,
    one ``$...$`` formula per label (the text around it in ``\\text{...}``), which plotly.js
    typesets with MathJax: on the max-models docs sites (the theme's ``PlotlyFigure`` loads
    MathJax for such figures), in the pictures kaleido draws, and in the HTML pages
    :meth:`~plasma_plots.plotting.PlotResult.save` writes (which load MathJax from a CDN). Hover
    labels, which plotly.js does not typeset, keep the Unicode form. JupyterLab may show the LaTeX
    as written. The mode applies when a figure is converted, so set it before plotting.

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

    See Also
    --------
    get_math : The current mode.
    plotly_text : The conversion of one label.

    Examples
    --------
    >>> plasma_plots.set_backend("plotly")
    >>> plasma_plots.set_math("latex")  # e.g. in the first cell of a docs notebook
    """
    global _math_mode
    if mode not in MATH_MODES:
        raise ValueError(f"unknown math mode {mode!r}; expected one of {MATH_MODES}")
    previous, _math_mode = _math_mode, mode
    return previous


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
    return _math_mode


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
            'backend="plotly" needs plotly: uv pip install "plasma-plots[plotly]" (or uv pip install plotly)'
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
    Without maxplotlib it is the plain JSON.
    """
    import json

    import plotly.io as pio

    plain = json.loads(pio.to_json(figure, validate=False))
    try:
        web = web_figure(plain, title=title)
    except ImportError:
        return plain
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


def mathjax_source(figure) -> str | bool:
    """``"cdn"`` for a figure with a LaTeX label (see :func:`set_math`), else ``False``.

    The ``include_mathjax`` of Plotly's HTML export: a page of the figure loads MathJax from a CDN
    only when the figure has a formula to typeset.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure
        The figure.

    Returns
    -------
    str or bool
        ``"cdn"`` or ``False``.
    """
    import plotly.io as pio

    return "cdn" if '"$' in pio.to_json(figure, validate=False) else False


def display_bundle(figure, *, title: str | None = None):
    """The notebook output of a Plotly figure: its JSON, an HTML copy and a text line.

    ``application/vnd.plotly.v1+json`` is what JupyterLab renders and what docs sites built from
    the notebook embed as an interactive chart (the output's metadata has the key
    ``"plotly-figure"``); ``text/html`` loads plotly.js from its CDN for other front ends. With
    maxplotlib installed the JSON also carries the palette slots and hints of a web figure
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
            include_mathjax=mathjax_source(figure),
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


# ---------------------------------------------------------------------------------------------
# Text, colors and styles
# ---------------------------------------------------------------------------------------------
_SYMBOLS = {
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "vartheta": "ϑ",
    "iota": "ι",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "pi": "π",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "upsilon": "υ",
    "phi": "φ",
    "varphi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Xi": "Ξ",
    "Pi": "Π",
    "Sigma": "Σ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
    "parallel": "∥",
    "perp": "⊥",
    "nabla": "∇",
    "partial": "∂",
    "infty": "∞",
    "cdot": "·",
    "times": "×",
    "pm": "±",
    "mp": "∓",
    "sqrt": "√",
    "approx": "≈",
    "sim": "∼",
    "leq": "≤",
    "le": "≤",
    "geq": "≥",
    "ge": "≥",
    "neq": "≠",
    "propto": "∝",
    "langle": "⟨",
    "rangle": "⟩",
    "degree": "°",
    "circ": "°",
    "ell": "ℓ",
    "hbar": "ℏ",
    "int": "∫",
    "sum": "∑",
    "rightarrow": "→",
    "to": "→",
    "leftarrow": "←",
    "prime": "′",
    "odot": "⊙",
    "otimes": "⊗",
    "vert": "|",
    "|": "‖",
}
_SPACES = {",": " ", ";": " ", ":": " ", "!": "", " ": " ", "quad": " ", "qquad": "  "}
_FONTS = (
    "mathrm",
    "mathit",
    "mathbf",
    "mathcal",
    "mathsf",
    "mathtt",
    "text",
    "textrm",
    "operatorname",
    "boldsymbol",
    "vec",
    "hat",
    "bar",
    "tilde",
    "dot",
    "overline",
    "left",
    "right",
)


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _group(math: str, i: int) -> tuple[str, int]:
    """The argument starting at ``math[i]``: a ``{...}`` group or one character (or command)."""
    if i >= len(math):
        return "", i
    if math[i] == "{":
        depth, j = 1, i + 1
        while j < len(math) and depth:
            depth += {"{": 1, "}": -1}.get(math[j], 0)
            j += 1
        return math[i + 1 : j - 1], j
    if math[i] == "\\":
        match = re.match(r"\\([A-Za-z]+|.)", math[i:])
        return match.group(0), i + len(match.group(0))
    return math[i], i + 1


def _math(math: str) -> str:
    """Mathtext (the part between ``$``) as Plotly text: Unicode and <sub>/<sup>."""
    out, i = [], 0
    while i < len(math):
        char = math[i]
        if char in "_^":
            argument, i = _group(math, i + 1)
            tag = "sub" if char == "_" else "sup"
            out.append(f"<{tag}>{_math(argument)}</{tag}>")
        elif char == "\\":
            match = re.match(r"\\([A-Za-z]+|.)", math[i:])
            name = match.group(1)
            i += len(match.group(0))
            if name in _SYMBOLS:
                out.append(_SYMBOLS[name])
            elif name in _SPACES:
                out.append(_SPACES[name])
            elif name == "frac":
                numerator, i = _group(math, i)
                denominator, i = _group(math, i)
                out.append(f"{_math(numerator)}/{_math(denominator)}")
            elif name in _FONTS:
                if i < len(math) and math[i] == "{":
                    argument, i = _group(math, i)
                    out.append(_math(argument))
            else:
                out.append(_escape(name))
        elif char in "{}":
            i += 1
        else:
            out.append(_escape(char))
            i += 1
    return "".join(out)


# Characters of plain text that cannot go in \\text{...}, as math: braces, dollars and TeX's
# special characters, and < and > (which plotly.js would turn into \\lt and \\gt inside the text)
_LATEX_SPECIAL = {
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "%": r"\%",
    "#": r"\#",
    "&": r"\&",
    "<": r"\lt ",
    ">": r"\gt ",
    "\\": r"\backslash ",
}


def _latex_plain(text: str) -> str:
    """Plain text as LaTeX math: runs in \\text{...}, the special characters as math symbols."""
    out, run = [], []
    for char in text:
        if char in _LATEX_SPECIAL:
            if run:
                out.append(r"\text{" + "".join(run) + "}")
                run = []
            out.append(_LATEX_SPECIAL[char])
        else:
            run.append(char)
    if run:
        out.append(r"\text{" + "".join(run) + "}")
    return "".join(out)


def _latex_label(text: str) -> str | None:
    """A label with mathtext as one LaTeX formula, ``$...$``; None for a label without a formula."""
    if "\n" in text:
        return None  # a formula is one line; such a label stays Unicode
    parts = re.split(r"(?<!\\)\$", text)
    if len(parts) % 2 == 0 or len(parts) < 3:
        return None
    out = []
    for i, part in enumerate(parts):
        if i % 2:
            # Matplotlib's own font commands: the regular font, as in LaTeX
            part = part.replace(r"\mathdefault{", "{").replace(
                r"\mathregular{", r"\mathrm{"
            )
            out.append(part)
        elif part:
            out.append(_latex_plain(part.replace(r"\$", "$")))
    return "$" + "".join(out) + "$"


def plotly_text(text, *, math: str | None = None) -> str:
    """Turn a Matplotlib label into Plotly text.

    Mathtext (``$\\omega$``, ``$p_0$``) becomes Unicode and <sub>/<sup>; other ``<``, ``>`` and
    ``&`` are escaped, newlines become <br>. In the ``"latex"`` mode of :func:`set_math` a label
    with a formula becomes one LaTeX formula instead, the text around it in ``\\text{...}``, for
    plotly.js to typeset with MathJax.

    Parameters
    ----------
    text : str or None
        The label.
    math : {"unicode", "latex"}, optional
        How formulas are written. Default: the mode of :func:`set_math`.

    Returns
    -------
    str
        The Plotly text; ``""`` for ``None``.

    Examples
    --------
    >>> plotly_text(r"fit: $\\gamma$ = 0.1")
    'fit: γ = 0.1'
    >>> plotly_text("$p_0$")
    'p<sub>0</sub>'
    >>> plotly_text(r"$\\sigma_s$ [m$^2$]", math="latex")
    '$\\\\sigma_s\\\\text{ [m}^2\\\\text{]}$'
    """
    if not text:
        return ""
    if (math or _math_mode) == "latex":
        latex = _latex_label(str(text))
        if latex is not None:
            return latex
    parts = re.split(r"(?<!\\)\$", str(text))
    if len(parts) % 2 == 0:  # an unmatched $: not mathtext
        parts = [str(text)]
    out = [
        _math(part) if i % 2 else _escape(part.replace(r"\$", "$"))
        for i, part in enumerate(parts)
    ]
    return "".join(out).replace("\n", "<br>")


def _hover_label(text) -> str:
    """A label for hover templates: without tags, and without braces a template would read."""
    return re.sub(r"<[^>]+>", "", plotly_text(text, math="unicode")).replace(
        "%{", "% {"
    )


def _rgba(color, alpha=None) -> str:
    from matplotlib.colors import to_rgba

    r, g, b, a = to_rgba(color)
    if alpha is not None:
        a = alpha
    return f"rgba({round(255 * r)}, {round(255 * g)}, {round(255 * b)}, {a:.3g})"


def _colorscale(cmap, n=64):
    """A Matplotlib colormap sampled as a Plotly colorscale."""
    return [[i / (n - 1), _rgba(cmap(i / (n - 1)))] for i in range(n)]


_DASHES = {
    "-": "solid",
    "solid": "solid",
    "--": "dash",
    "dashed": "dash",
    ":": "dot",
    "dotted": "dot",
    "-.": "dashdot",
    "dashdot": "dashdot",
}


def _dash_pattern(offset_and_pattern):
    """A Matplotlib ``(offset, on-off sequence)`` in points as a Plotly dash in px."""
    if offset_and_pattern is None:
        return "solid"
    _, pattern = offset_and_pattern
    if not pattern:
        return "solid"
    return ",".join(f"{max(float(v) * PX_PER_PT, 0.5):.3g}px" for v in pattern)


def _line_dash(line):
    style = line.get_linestyle()
    if style in ("-", "solid"):
        return "solid"
    pattern = getattr(line, "_dash_pattern", None)
    if pattern is not None and pattern[1]:
        return _dash_pattern(pattern)
    return _DASHES.get(style, "solid")


_MARKERS = {
    "o": "circle",
    ".": "circle",
    ",": "square",
    "v": "triangle-down",
    "^": "triangle-up",
    "<": "triangle-left",
    ">": "triangle-right",
    "s": "square",
    "D": "diamond",
    "d": "diamond-tall",
    "x": "x-thin",
    "X": "x",
    "+": "cross-thin",
    "P": "cross",
    "*": "star",
    "p": "pentagon",
    "h": "hexagon",
    "H": "hexagon2",
    "8": "octagon",
    "|": "line-ns",
    "_": "line-ew",
    "1": "y-down",
    "2": "y-up",
    "3": "y-left",
    "4": "y-right",
}
_LINE_MARKERS = {
    "x-thin",
    "cross-thin",
    "line-ns",
    "line-ew",
    "y-down",
    "y-up",
    "y-left",
    "y-right",
}


@functools.lru_cache(maxsize=None)
def _marker_paths():
    from matplotlib.markers import MarkerStyle

    paths = []
    for name in _MARKERS:
        style = MarkerStyle(name)
        path = style.get_path().transformed(style.get_transform())
        paths.append((name, path.vertices, style.is_filled()))
    return paths


def _collection_marker(collection):
    """The Matplotlib marker of a scatter collection, found by comparing its path."""
    paths = collection.get_paths()
    if not paths:
        return "o"
    vertices = paths[0].vertices
    for name, candidate, _ in _marker_paths():
        if candidate.shape == vertices.shape and np.allclose(
            candidate, vertices, atol=1e-6
        ):
            return name
    return "o"


def _values(array):
    """A float array with masked or invalid values as NaN."""
    return np.ma.filled(np.ma.asarray(array, dtype=float), np.nan)


def _polygons(path, closed_only):
    """The lines or rings of a path with all their points.

    Matplotlib leaves out points that are closer than 1/9 to a straight line, meant as pixels. Here
    the units are those of the data, where 1/9 can be most of the plot.
    """
    path = path.deepcopy()
    path.should_simplify = False
    return path.to_polygons(closed_only=closed_only)


def _filled(view, corners, cells):
    """The part of an axis' limits ``view``, in their order, that the ``cells`` of a mesh fill."""
    around = np.zeros(corners.shape, bool)
    for rows in (slice(None, -1), slice(1, None)):
        for columns in (slice(None, -1), slice(1, None)):
            around[rows, columns] |= cells
    around &= np.isfinite(corners)
    if not around.any():
        return view
    low, high = sorted(view)
    first = max(low, float(corners[around].min()))
    last = min(high, float(corners[around].max()))
    if first >= last:  # outside the view
        return view
    return (first, last) if view[0] < view[1] else (last, first)


def _nan_joined(pieces):
    """Concatenate 1-D arrays with NaN between them, so Plotly draws them as separate lines."""
    pieces = [np.asarray(p, dtype=float) for p in pieces if len(p)]
    if not pieces:
        return np.array([], dtype=float)
    out = []
    for piece in pieces:
        out += [piece, [np.nan]]
    return np.concatenate(out[:-1])


class _Axes:
    """How one Matplotlib axes appears in the Plotly figure."""

    def __init__(self, ax, index, kind="2d", parent=None):
        self.ax, self.index, self.kind, self.parent = ax, index, kind, parent
        suffix = "" if index == 1 else str(index)
        if kind == "3d":
            self.scene = f"scene{suffix}"
        self.xaxis = parent.xaxis if parent is not None else f"xaxis{suffix}"
        self.yaxis = f"yaxis{suffix}"
        self.legend = None  # the Plotly legend name, if this axes has a legend

    @property
    def xref(self):
        return self.xaxis.replace("axis", "")

    @property
    def yref(self):
        return self.yaxis.replace("axis", "")


def _grid(axis) -> bool:
    return any(line.get_visible() for line in axis.get_gridlines())


def _has_fixed_labels(axis) -> bool:
    """Whether the major ticks have given names: set_ticks(..., labels) or a categorical axis."""
    from matplotlib.category import StrCategoryFormatter
    from matplotlib.ticker import FixedFormatter, FuncFormatter

    formatter = axis.get_major_formatter()
    if isinstance(formatter, FuncFormatter):
        # set_ticklabels on fixed ticks installs a partial of this function, not a FixedFormatter
        func = getattr(formatter.func, "func", None)
        return getattr(func, "__name__", None) == "_format_with_dict"
    return isinstance(formatter, (FixedFormatter, StrCategoryFormatter))


def _clip(interval):
    lo, hi = (float(min(max(v, 0.0), 1.0)) for v in interval)
    return [lo, max(hi, lo + 1e-3)]


def _float(value):
    return None if value is None else float(value)


class _FigureConverter:
    _BINS = 32

    def __init__(self, figure):
        self.figure = figure
        figure.draw_without_rendering()  # runs the layout engine; quivers autoscale here too
        width, height = figure.get_size_inches()
        self.width, self.height = width * PX_PER_INCH, height * PX_PER_INCH
        self.data, self.shapes, self.annotations, self.images = [], [], [], []
        self.layout = {}
        self.coloraxes = []  # (key, mappable, colorbar or None)
        self._plain_names = {}  # LaTeX legend name -> its Unicode form, for the hover labels

    # --- the layout ---------------------------------------------------------------------------
    def _classify(self):
        axes, colorbars = [], []
        for ax in self.figure.axes:
            if getattr(ax, "_colorbar", None) is not None:
                colorbars.append(ax._colorbar)
            elif ax.get_visible() and ax.get_navigate():
                axes.append(ax)
        converted, index = [], 0
        for ax in axes:
            twin_of = next(
                (
                    c
                    for c in converted
                    if c.kind == "2d"
                    and c.parent is None
                    and c.ax.get_shared_x_axes().joined(c.ax, ax)
                    and np.allclose(
                        c.ax.get_position().bounds, ax.get_position().bounds
                    )
                ),
                None,
            )
            index += 1
            kind = "3d" if ax.name == "3d" else "2d"
            converted.append(_Axes(ax, index, kind, parent=twin_of))
        return converted, colorbars

    def _paper(self, bounds):
        """Figure fractions ``(x0, y0, w, h)`` as Plotly paper fractions inside the margins."""
        m = self.margin
        x0, y0, w, h = bounds
        left = (x0 * self.width - m["l"]) / (self.width - m["l"] - m["r"])
        right = ((x0 + w) * self.width - m["l"]) / (self.width - m["l"] - m["r"])
        bottom = (y0 * self.height - m["b"]) / (self.height - m["t"] - m["b"])
        top = ((y0 + h) * self.height - m["b"]) / (self.height - m["t"] - m["b"])
        return [left, right], [bottom, top]

    @staticmethod
    def _scale(ax, which):
        from matplotlib.ticker import FixedLocator

        scale = ax.get_xscale() if which == "x" else ax.get_yscale()
        lo, hi = ax.get_xlim() if which == "x" else ax.get_ylim()
        out = {"exponentformat": "power"}  # 10⁻⁶, not Plotly's SI prefixes (1µ)
        if scale == "log":
            out["type"] = "log"
            if lo > 0 and hi > 0:
                out["range"] = [float(np.log10(lo)), float(np.log10(hi))]
                if (
                    abs(out["range"][1] - out["range"][0]) >= 1
                ):  # label the decades only, as Matplotlib
                    out["dtick"] = 1
        else:
            if scale != "linear":
                warnings.warn(
                    f"a {scale!r} axis scale is drawn linear in Plotly",
                    ConversionWarning,
                    stacklevel=4,
                )
            out["range"] = [float(lo), float(hi)]
        axis = ax.xaxis if which == "x" else ax.yaxis
        if _has_fixed_labels(axis):
            locs = axis.get_majorticklocs()
            labels = axis.get_major_formatter().format_ticks(locs)
            out["tickvals"] = [float(v) for v in locs]
            out["ticktext"] = [plotly_text(label) for label in labels]
        elif isinstance(axis.get_major_locator(), FixedLocator):
            out["tickvals"] = [float(v) for v in axis.get_major_locator().locs]
        return out

    def _axes_layout(self, axes):
        ax = axes.ax
        if axes.kind == "3d":
            domain_x, domain_y = (
                self._paper(ax.get_position().bounds)
                if not self.native
                else ([0, 1], [0, 1])
            )
            self.layout[axes.scene] = {
                "domain": {"x": _clip(domain_x), "y": _clip(domain_y)},
                "xaxis": {"title": {"text": plotly_text(ax.get_xlabel())}},
                "yaxis": {"title": {"text": plotly_text(ax.get_ylabel())}},
                "zaxis": {"title": {"text": plotly_text(ax.get_zlabel())}},
                "aspectmode": "cube",  # Matplotlib's 3-D box, whatever the data's proportions
            }
            return
        common = dict(
            showline=True,
            mirror=True,
            linecolor="black",
            linewidth=1,
            ticks="outside",
            zeroline=False,
        )
        y = dict(
            common, title={"text": plotly_text(ax.get_ylabel())}, **self._scale(ax, "y")
        )
        y["showgrid"] = _grid(ax.yaxis)
        if (
            axes.parent is not None
        ):  # a twin: its own y axis on the right, over the parent's
            y.update(
                overlaying=axes.parent.yref,
                side="right",
                anchor=axes.xref,
                mirror=False,
                showgrid=False,
                # its own ticks, not synced to the parent's grid
                tickmode="array" if "ticktext" in y else "auto",
            )
            self.layout[axes.yaxis] = y
            return
        x = dict(
            common, title={"text": plotly_text(ax.get_xlabel())}, **self._scale(ax, "x")
        )
        x["showgrid"] = _grid(ax.xaxis)
        twin = any(a.parent is axes for a in self.axes)
        if twin:
            x["mirror"] = False
            y["mirror"] = False
        x["anchor"], y["anchor"] = axes.yref, axes.xref
        if not self.native:
            domain_x, domain_y = self._paper(ax.get_position().bounds)
            x["domain"], y["domain"] = _clip(domain_x), _clip(domain_y)
        if ax.get_aspect() == 1.0:
            y.update(scaleanchor=axes.xref, scaleratio=1)
            x["constrain"] = y["constrain"] = "domain"
        # sharex/sharey: zooming one panel zooms the others
        for other in self.axes:
            if (
                other.index >= axes.index
                or other.parent is not None
                or other.kind != "2d"
            ):
                continue
            if "matches" not in x and ax.get_shared_x_axes().joined(ax, other.ax):
                x["matches"] = other.xref
            if "matches" not in y and ax.get_shared_y_axes().joined(ax, other.ax):
                y["matches"] = other.yref
        # a shared axis without tick labels (e.g. the upper panels of sharex=True) keeps them off
        if not any(label.get_visible() for label in ax.get_xticklabels()):
            x["showticklabels"] = False
        if not any(label.get_visible() for label in ax.get_yticklabels()):
            y["showticklabels"] = False
        if not ax.axison:  # ax.axis("off"), e.g. a drawing with its own dimension lines
            x["visible"] = y["visible"] = False
            x["showgrid"] = y["showgrid"] = False
        self.layout[axes.xaxis], self.layout[axes.yaxis] = x, y

    def _titles(self, suptitle):
        title = ""
        main = [a for a in self.axes if a.parent is None]
        if self.native and main:
            title = main[0].ax.get_title() or main[0].ax.get_title("left")
            if suptitle:
                self.layout["title"] = {
                    "text": plotly_text(title) or plotly_text(suptitle),
                    "x": 0.5,
                    "xanchor": "center",
                }
                if title:
                    self.layout["title"]["subtitle"] = {"text": plotly_text(suptitle)}
            elif title:
                self.layout["title"] = {
                    "text": plotly_text(title),
                    "x": 0.5,
                    "xanchor": "center",
                }
            return
        for axes in main:
            text = axes.ax.get_title() or axes.ax.get_title("left")
            if not text:
                continue
            if axes.kind == "3d":
                domain = self.layout[axes.scene]["domain"]
                x, y = sum(domain["x"]) / 2, domain["y"][1]
            else:
                x = sum(self.layout[axes.xaxis]["domain"]) / 2
                y = self.layout[axes.yaxis]["domain"][1]
            self.annotations.append(
                dict(
                    text=plotly_text(text),
                    x=x,
                    y=y,
                    xref="paper",
                    yref="paper",
                    xanchor="center",
                    yanchor="bottom",
                    yshift=4,
                    showarrow=False,
                    font={"size": 13},
                )
            )
        if suptitle:  # Matplotlib's layout left room for it at the top
            self.layout["title"] = {
                "text": plotly_text(suptitle),
                "x": 0.5,
                "xanchor": "center",
                "y": 0.995,
                "yanchor": "top",
                "yref": "container",
                "font": {"size": 14},
            }

    # --- colors -------------------------------------------------------------------------------
    def _coloraxis(self, mappable, colorbar=None):
        """The Plotly coloraxis of a mappable: shared by every mappable with the same colormap and
        limits as one with a colorbar (e.g. the panels of one shared colorbar)."""
        norm, cmap = mappable.norm, mappable.get_cmap()
        key = (
            getattr(cmap, "name", id(cmap)),
            type(norm).__name__,
            _float(norm.vmin),
            _float(norm.vmax),
        )
        for name, other, _, _ in self.coloraxes:  # its own colorbar's first
            if other is mappable:
                return name
        for name, _, other_colorbar, other_key in self.coloraxes:
            if colorbar is None and other_key == key and other_colorbar is not None:
                return name
        name = (
            "coloraxis" if not self.coloraxes else f"coloraxis{len(self.coloraxes) + 1}"
        )
        self.coloraxes.append((name, mappable, colorbar, key))
        return name

    @staticmethod
    def _is_log(mappable) -> bool:
        from matplotlib.colors import LogNorm

        return isinstance(getattr(mappable, "norm", None), LogNorm)

    def _color_values(self, mappable, values):
        """The values on the color scale: their logarithm for a ``LogNorm``, which Plotly lacks."""
        values = np.asarray(values, dtype=float)
        if not self._is_log(mappable):
            return values
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(values > 0, np.log10(values), np.nan)

    def _coloraxis_layout(self):
        from matplotlib.colors import Normalize

        for position, (name, mappable, colorbar, _) in enumerate(self.coloraxes):
            norm = mappable.norm
            log = self._is_log(mappable)
            if type(norm) is not Normalize and not log:
                warnings.warn(
                    f"a {type(norm).__name__} color scale is drawn linear",
                    ConversionWarning,
                    stacklevel=3,
                )
            axis = {
                "colorscale": _colorscale(mappable.get_cmap()),
                "showscale": colorbar is not None,
            }
            scale = np.log10 if log else float
            if (
                norm.vmin is not None
                and np.isfinite(norm.vmin)
                and norm.vmin > (0 if log else -np.inf)
            ):
                axis["cmin"] = float(scale(norm.vmin))
            if (
                norm.vmax is not None
                and np.isfinite(norm.vmax)
                and norm.vmax > (0 if log else -np.inf)
            ):
                axis["cmax"] = float(scale(norm.vmax))
            if colorbar is not None:
                horizontal = colorbar.orientation == "horizontal"
                label = (
                    colorbar.ax.get_xlabel() if horizontal else colorbar.ax.get_ylabel()
                )
                bar = {
                    "title": {"text": plotly_text(label), "side": "right"},
                    "thickness": 14,
                    "exponentformat": "power",
                }
                if log and "cmin" in axis and "cmax" in axis:
                    # a log scale: the colors are drawn in log10, the ticks name the decades
                    decades = np.arange(
                        np.ceil(axis["cmin"] - 1e-9), np.floor(axis["cmax"] + 1e-9) + 1
                    )
                    if len(decades) < 2:
                        decades = np.linspace(axis["cmin"], axis["cmax"], 3)
                    bar["tickvals"] = [float(d) for d in decades]
                    bar["ticktext"] = [
                        plotly_text(f"$10^{{{int(d)}}}$")
                        if float(d).is_integer()
                        else f"{10**d:.3g}"
                        for d in decades
                    ]
                if not self.native:
                    xs, ys = self._paper(colorbar.ax.get_position().bounds)
                    bar.update(
                        x=xs[0],
                        xanchor="left",
                        y=sum(ys) / 2,
                        yanchor="middle",
                        len=ys[1] - ys[0],
                        lenmode="fraction",
                        xref="paper",
                        yref="paper",
                    )
                else:
                    bar.update(
                        x=1.02
                        + 0.14
                        * sum(1 for c in self.coloraxes[:position] if c[2] is not None)
                    )
                axis["colorbar"] = bar
            self.layout[name] = axis

    def _legend(self, axes):
        """One Plotly legend per Matplotlib legend: beside a lone axes, else inside its axes."""
        owner = axes.parent or axes
        if owner.legend is not None:  # a twin shares its parent's legend
            axes.legend = owner.legend
            return
        count = sum(1 for a in self.axes if a.parent is None and a.legend is not None)
        name = "legend" if count == 0 else f"legend{count + 1}"
        owner.legend = axes.legend = name
        colorbars = any(colorbar is not None for _, _, colorbar, _ in self.coloraxes)
        twins = any(a.parent is owner for a in self.axes)
        if self.native and not colorbars and not twins:
            self.layout[name] = {
                "bgcolor": "rgba(255, 255, 255, 0.8)"
            }  # Plotly's place, right of the axes
            return
        if self.native:
            x, y = 0.99, 0.99
        elif owner.kind == "3d":
            domain_x, domain_y = self._paper(owner.ax.get_position().bounds)
            x, y = _clip(domain_x)[1], _clip(domain_y)[1]
        else:
            domain_x, domain_y = self._paper(owner.ax.get_position().bounds)
            x, y = _clip(domain_x)[1] - 0.005, _clip(domain_y)[1] - 0.005
        self.layout[name] = {
            "x": x,
            "y": y,
            "xanchor": "right",
            "yanchor": "top",
            "xref": "paper",
            "yref": "paper",
            "bgcolor": "rgba(255, 255, 255, 0.75)",
            "bordercolor": "rgba(0, 0, 0, 0.2)",
            "borderwidth": 1,
            "font": {"size": 10},
        }
        if getattr(owner.ax.get_legend(), "_plasma_above", False):
            top = 1 if self.native else _clip(domain_y)[1]
            self.layout[name].update(y=top, yanchor="bottom", borderwidth=0)
            self.layout[name]["bgcolor"] = "rgba(255, 255, 255, 0)"

    def _shown(self, axes, label) -> dict:
        """The legend options of a trace with this Matplotlib label."""
        label = label or ""
        visible = (
            bool(label) and not label.startswith("_") and label in self._legend_labels
        )
        name = plotly_text(label) if label and not label.startswith("_") else ""
        if name.startswith(
            "$"
        ):  # LaTeX (set_math("latex")): hover labels are not typeset
            self._plain_names[name] = plotly_text(label, math="unicode")
        out = {"name": name, "showlegend": visible}
        if visible and axes.legend not in (None, "legend"):
            out["legend"] = axes.legend
        return out

    def _refs(self, axes):
        return {"xaxis": axes.xref, "yaxis": axes.yref}

    def _branches(self, axes, artist):
        """Whether x and y of an artist are in data coordinates (else in axes fractions)."""
        return artist.get_transform().contains_branch_seperately(axes.ax.transData)

    @staticmethod
    def _line_style(line, color, width, dash):
        linestyle = line.get_linestyle()
        has_line = (
            linestyle not in ("None", "", " ", "none") and line.get_linewidth() > 0
        )
        marker = line.get_marker()
        has_marker = marker not in (None, "None", "", " ", "none")
        mode = (
            "+".join(
                m for m, on in (("lines", has_line), ("markers", has_marker)) if on
            )
            or "lines"
        )
        trace = {"mode": mode}
        if has_line:
            trace["line"] = {"color": color, "width": width, "dash": dash}
        if has_marker:
            symbol = (
                _MARKERS.get(marker, "circle") if isinstance(marker, str) else "circle"
            )
            size = line.get_markersize() * PX_PER_PT * (0.5 if marker == "." else 1.0)
            face = line.get_markerfacecolor()
            edge = _rgba(line.get_markeredgecolor(), line.get_alpha())
            open_face = isinstance(face, str) and face.lower() == "none"
            if symbol in _LINE_MARKERS:
                trace["marker"] = {
                    "symbol": symbol,
                    "size": size,
                    "color": edge,
                    "line": {
                        "color": edge,
                        "width": max(line.get_markeredgewidth() * PX_PER_PT, 1),
                    },
                }
            elif open_face:
                trace["marker"] = {
                    "symbol": f"{symbol}-open",
                    "size": size,
                    "color": edge,
                    "line": {
                        "color": edge,
                        "width": max(line.get_markeredgewidth() * PX_PER_PT, 1),
                    },
                }
            else:
                trace["marker"] = {
                    "symbol": symbol,
                    "size": size,
                    "color": _rgba(face, line.get_alpha()),
                    "line": {
                        "color": edge,
                        "width": line.get_markeredgewidth() * PX_PER_PT * 0.5,
                    },
                }
        return trace

    def _line(self, axes, line):
        x_data, y_data = self._branches(axes, line)
        color = _rgba(line.get_color(), line.get_alpha())
        width = line.get_linewidth() * PX_PER_PT
        dash = _line_dash(line)
        shown = self._shown(axes, line.get_label())
        if not (x_data and y_data):
            if not (x_data or y_data):
                # wholly in axes coordinates (transform=ax.transAxes): a path in the axes' domain
                points = line.get_transform().transform(
                    np.column_stack([line.get_xdata(), line.get_ydata()]).astype(float)
                )
                inside = axes.ax.transAxes.inverted().transform(points)
                if len(inside) < 2 or not np.all(np.isfinite(inside)):
                    warnings.warn(
                        "a line in axes coordinates is not converted",
                        ConversionWarning,
                        stacklevel=4,
                    )
                    return
                path = "M " + " L ".join(f"{x:.5g},{y:.5g}" for x, y in inside)
                self.shapes.append(
                    dict(
                        type="path",
                        path=path,
                        xref=f"{axes.xref} domain",
                        yref=f"{axes.yref} domain",
                        line={"color": color, "width": width, "dash": dash},
                        layer="above",
                    )
                )
                return
            # axhline / axvline: a shape spanning the axes, whatever the zoom
            xs, ys = (
                np.asarray(line.get_xdata(), float),
                np.asarray(line.get_ydata(), float),
            )
            if y_data:  # horizontal
                shape = dict(
                    type="line",
                    xref=f"{axes.xref} domain",
                    yref=axes.yref,
                    x0=float(xs.min()),
                    x1=float(xs.max()),
                    y0=float(ys[0]),
                    y1=float(ys[-1]),
                )
            else:
                shape = dict(
                    type="line",
                    xref=axes.xref,
                    yref=f"{axes.yref} domain",
                    x0=float(xs[0]),
                    x1=float(xs[-1]),
                    y0=float(ys.min()),
                    y1=float(ys.max()),
                )
            shape["line"] = {"color": color, "width": width, "dash": dash}
            shape["layer"] = "above"
            if shown["showlegend"]:
                shape.update(
                    showlegend=True,
                    name=shown["name"],
                    **({"legend": shown["legend"]} if "legend" in shown else {}),
                )
            self.shapes.append(shape)
            return
        trace = self._line_style(line, color, width, dash)
        trace.update(
            type="scatter",
            x=_values(line.get_xdata()),
            y=_values(line.get_ydata()),
            **shown,
            **self._refs(axes),
        )
        self.data.append(trace)

    def _hover_template(self, axes, mappable, coloraxis, value):
        ax = axes.ax
        colorbar = next(
            (c for name, _, c, _ in self.coloraxes if name == coloraxis), None
        )
        label = ""
        if colorbar is not None:
            label = (
                colorbar.ax.get_xlabel()
                if colorbar.orientation == "horizontal"
                else colorbar.ax.get_ylabel()
            )
        else:  # a layer without a colorbar
            label = getattr(mappable, "_plasma_label", "")
        xlabel, ylabel = (
            _hover_label(ax.get_xlabel()) or "x",
            _hover_label(ax.get_ylabel()) or "y",
        )
        return f"{xlabel} = %{{x:.4g}}<br>{ylabel} = %{{y:.4g}}<br>{_hover_label(label) or 'value'} = {value}<extra></extra>"

    def _curvilinear_mesh(self, axes, mesh, X, Y, values, coloraxis):
        """A mesh on a mapped grid: an image of it rendered by Matplotlib, under invisible markers at
        the cell centers that show the values on hover and carry the colorbar."""
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        ax = axes.ax
        x_view, y_view = ax.get_xlim(), ax.get_ylim()
        # only the part of the axes that the mesh fills, with all the pixels
        cells = np.isfinite(values)
        x0, x1 = _filled(x_view, X, cells)
        y0, y1 = _filled(y_view, Y, cells)
        box = ax.get_window_extent()
        wide = box.width * abs(x1 - x0) / abs(x_view[1] - x_view[0])
        high = box.height * abs(y1 - y0) / abs(y_view[1] - y_view[0])
        scale = min(IMAGE_PIXELS / max(wide, high, 1.0), 3.0)
        width, height = max(wide * scale, 8.0), max(high * scale, 8.0)
        raster = Figure(figsize=(width / 100.0, height / 100.0), dpi=100)
        FigureCanvasAgg(raster)
        target = raster.add_axes((0, 0, 1, 1))
        target.set_axis_off()
        target.pcolormesh(
            X,
            Y,
            np.ma.masked_invalid(values),
            cmap=mesh.get_cmap(),
            norm=mesh.norm,
            shading="flat",
            antialiased=False,
            alpha=mesh.get_alpha(),
        )
        target.set_xlim(x0, x1)
        target.set_ylim(y0, y1)
        buffer = io.BytesIO()
        raster.savefig(buffer, format="png", transparent=True, dpi=100)
        source = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(
            "ascii"
        )
        place = dict(
            xref=axes.xref,
            yref=axes.yref,
            x=min(x0, x1),
            y=max(y0, y1),
            sizex=abs(x1 - x0),
            sizey=abs(y1 - y0),
        )
        # plotly.js tells images apart by their place alone and draws one of those that share it
        while any(place.items() <= other.items() for other in self.images):
            place["sizex"] *= 1 + 1e-6
        self.images.append(
            dict(
                source=source,
                **place,
                xanchor="left",
                yanchor="top",
                sizing="stretch",
                layer="below",
            )
        )
        cx = 0.25 * (X[:-1, :-1] + X[1:, :-1] + X[:-1, 1:] + X[1:, 1:])
        cy = 0.25 * (Y[:-1, :-1] + Y[1:, :-1] + Y[:-1, 1:] + Y[1:, 1:])
        keep = np.isfinite(values)
        self.data.append(
            dict(
                type="scattergl" if keep.sum() > 20000 else "scatter",
                mode="markers",
                x=cx[keep],
                y=cy[keep],
                marker={
                    "color": self._color_values(mesh, values[keep]).astype(np.float32),
                    "coloraxis": coloraxis,
                    "opacity": 0,
                    "size": 6,
                },
                customdata=values[keep].astype(np.float32),
                hovertemplate=self._hover_template(
                    axes, mesh, coloraxis, value="%{customdata:.4g}"
                ),
                showlegend=False,
                name="",
                **self._refs(axes),
            )
        )

    def _colorbar_holder(self, axes, coloraxis):
        """An invisible trace that shows a coloraxis' colorbar when no visible trace uses it."""
        self.data.append(
            dict(
                type="scatter",
                x=[None],
                y=[None],
                mode="markers",
                showlegend=False,
                name="",
                hoverinfo="skip",
                marker={"color": [0], "coloraxis": coloraxis, "opacity": 0},
                **self._refs(axes),
            )
        )

    def _mesh(self, axes, mesh):
        coordinates = np.asarray(
            mesh.get_coordinates(), dtype=float
        )  # (M + 1, N + 1, 2) corners
        values = _values(mesh.get_array())
        if values.ndim == 1:
            values = values.reshape(coordinates.shape[0] - 1, coordinates.shape[1] - 1)
        alpha = mesh.get_alpha()
        coloraxis = self._coloraxis(mesh)
        if (
            alpha is not None and alpha == 0
        ):  # fill=False: only its colorbar (and contour lines) show
            self._colorbar_holder(axes, coloraxis)
            return
        X, Y = coordinates[..., 0], coordinates[..., 1]
        log = self._is_log(mesh)
        hover = self._hover_template(
            axes, mesh, coloraxis, value="%{customdata:.4g}" if log else "%{z:.4g}"
        )
        if np.allclose(X, X[:, :1]) and np.allclose(
            Y, Y[:1, :]
        ):  # x along rows: the "ij" grids of plot_slice
            x_edges, y_edges, z = X[:, 0], Y[0, :], values.T
        elif np.allclose(X, X[:1, :]) and np.allclose(Y, Y[:, :1]):
            x_edges, y_edges, z = X[0, :], Y[:, 0], values
        else:
            self._curvilinear_mesh(axes, mesh, X, Y, values, coloraxis)
            return
        trace = dict(
            type="heatmap",
            x=x_edges,
            y=y_edges,
            z=self._color_values(mesh, z),
            coloraxis=coloraxis,
            hovertemplate=hover,
            zsmooth=False,
            **self._refs(axes),
        )
        if log:
            trace["customdata"] = np.asarray(z, dtype=float)
        if alpha is not None and alpha < 1:
            trace["opacity"] = float(alpha)
        self.data.append(trace)

    def _image(self, axes, image):
        """An image of values (``imshow`` with a colormap) as a heatmap over its extent.

        An RGB(A) image has no color scale to convert and is reported instead.
        """
        values = _values(image.get_array())
        if values.ndim != 2:
            warnings.warn(
                "an RGB(A) image is not converted to Plotly",
                ConversionWarning,
                stacklevel=4,
            )
            return
        rows, columns = values.shape
        left, right, bottom, top = (float(v) for v in image.get_extent())
        # the edges in the order of the array's rows and columns: row 0 is at the top of the
        # extent for origin="upper", at its bottom for origin="lower"
        y = (
            np.linspace(top, bottom, rows + 1)
            if image.origin == "upper"
            else np.linspace(bottom, top, rows + 1)
        )
        x = np.linspace(left, right, columns + 1)
        if y[0] > y[-1]:
            y, values = y[::-1], values[::-1]
        if x[0] > x[-1]:
            x, values = x[::-1], values[:, ::-1]
        coloraxis = self._coloraxis(image)
        log = self._is_log(image)
        trace = dict(
            type="heatmap",
            x=x,
            y=y,
            z=self._color_values(image, values),
            coloraxis=coloraxis,
            hovertemplate=self._hover_template(
                axes, image, coloraxis, value="%{customdata:.4g}" if log else "%{z:.4g}"
            ),
            zsmooth=False,
            **self._refs(axes),
        )
        if log:
            trace["customdata"] = np.asarray(values, dtype=float)
        alpha = image.get_alpha()
        if alpha is not None and alpha < 1:
            trace["opacity"] = float(alpha)
        self.data.append(trace)

    def _filled_contours(self, axes, contours):
        """Filled contours: one filled polygon trace per band, in the band's color.

        Each band's path is split into its rings; Plotly fills every ring of a trace on its own
        (``fill="toself"``), so a hole is drawn over by the band inside it, which comes later.
        """
        colors = contours.get_facecolor()
        coloraxis = self._coloraxis(contours)
        levels = np.asarray(contours.levels, dtype=float)
        for i, path in enumerate(contours.get_paths()):
            if not len(path.vertices):
                continue
            rings = _polygons(path, closed_only=True)
            if not rings:
                continue
            low, high = levels[i], levels[min(i + 1, len(levels) - 1)]
            self.data.append(
                dict(
                    type="scatter",
                    mode="lines",
                    x=_nan_joined([r[:, 0] for r in rings]).astype(np.float32),
                    y=_nan_joined([r[:, 1] for r in rings]).astype(np.float32),
                    fill="toself",
                    fillcolor=_rgba(colors[i % len(colors)], contours.get_alpha())
                    if len(colors)
                    else None,
                    line={"width": 0},
                    hoveron="fills",
                    showlegend=False,
                    name=f"{low:.4g} to {high:.4g}",
                    hovertemplate=f"{low:.4g} to {high:.4g}<extra></extra>",
                    **self._refs(axes),
                )
            )
        self._colorbar_holder(axes, coloraxis)

    def _contours(self, axes, contours):
        if contours.filled:
            self._filled_contours(axes, contours)
            return
        colors = contours.get_edgecolor()
        widths = np.atleast_1d(contours.get_linewidth())
        styles = contours.get_linestyle()
        paths = contours.get_paths()
        for i, (level, path) in enumerate(zip(contours.levels, paths)):
            xs, ys = [], []
            if len(path.vertices):
                for segment in _polygons(path, closed_only=False):
                    xs.append(segment[:, 0])
                    ys.append(segment[:, 1])
            color = _rgba(colors[i % len(colors)]) if len(colors) else "black"
            style = styles[i % len(styles)] if len(styles) else None
            dash = (
                _dash_pattern(style)
                if isinstance(style, tuple)
                else _DASHES.get(style, "solid")
            )
            self.data.append(
                dict(
                    type="scatter",
                    mode="lines",
                    x=_nan_joined(xs).astype(np.float32),
                    y=_nan_joined(ys).astype(np.float32),
                    showlegend=False,
                    name=f"level {level:.4g}",
                    line={
                        "color": color,
                        "width": widths[i % len(widths)] * PX_PER_PT,
                        "dash": dash,
                    },
                    hovertemplate=f"level = {level:.4g}<extra></extra>",
                    **self._refs(axes),
                )
            )

    def _scatter_marker(self, axes, collection):
        symbol_name = _collection_marker(collection)
        symbol = _MARKERS[symbol_name]
        sizes = np.sqrt(np.asarray(collection.get_sizes(), dtype=float)) * PX_PER_PT
        size = float(sizes[0]) if sizes.size == 1 else sizes
        widths = np.atleast_1d(collection.get_linewidths())
        marker = {"symbol": symbol, "size": size}
        alpha = collection.get_alpha()
        array = collection.get_array()
        faces = collection.get_facecolors()
        edges = collection.get_edgecolors()
        if array is not None:
            marker.update(
                color=self._color_values(collection, _values(array).ravel()),
                coloraxis=self._coloraxis(collection),
            )
            if alpha is not None:
                marker["opacity"] = float(alpha)
        else:
            colors = faces if len(faces) else edges
            marker["color"] = (
                _rgba(colors[0]) if len(colors) == 1 else [_rgba(c) for c in colors]
            )
        if symbol in _LINE_MARKERS:
            line_colors = edges if len(edges) else faces
            marker["line"] = {
                "color": (
                    _rgba(line_colors[0])
                    if len(line_colors)
                    else marker.get("color", "black")
                ),
                "width": max(float(widths[0]) * PX_PER_PT, 1.0),
            }
            if array is not None:
                marker["line"].pop("color")
        elif len(edges) and float(widths[0]) > 0:
            marker["line"] = {
                "color": _rgba(edges[0]),
                "width": float(widths[0]) * PX_PER_PT * 0.5,
            }
        else:
            marker["line"] = {"width": 0}
        return marker

    def _scatter(self, axes, collection):
        if not all(
            collection.get_offset_transform().contains_branch_seperately(
                axes.ax.transData
            )
        ):
            warnings.warn(
                "a scatter outside data coordinates is not converted",
                ConversionWarning,
                stacklevel=4,
            )
            return
        offsets = np.asarray(collection.get_offsets(), dtype=float)
        marker = self._scatter_marker(axes, collection)
        trace = dict(
            type="scattergl" if len(offsets) > 20000 else "scatter",
            mode="markers",
            x=offsets[:, 0] if len(offsets) else [None],
            y=(
                offsets[:, 1] if len(offsets) else [None]
            ),  # a legend-only entry needs a point
            marker=marker,
            **self._shown(axes, collection.get_label()),
            **self._refs(axes),
        )
        self.data.append(trace)

    def _line_collection(self, axes, collection):
        """Segments, colored by a value (e.g. orbits colored by time). A Plotly line has one color,
        so the segments of every such collection in the axes are pooled into 32 colors.
        """
        segments = collection.get_segments()
        array = collection.get_array()
        if array is None:
            colors = collection.get_colors()
            color = _rgba(colors[0]) if len(colors) else "black"
            width = float(np.atleast_1d(collection.get_linewidths())[0]) * PX_PER_PT
            silent = not getattr(collection, "_plasma_hover", True)
            self.data.append(
                dict(
                    type="scatter",
                    mode="lines",
                    x=_nan_joined([s[:, 0] for s in segments]),
                    y=_nan_joined([s[:, 1] for s in segments]),
                    line={"color": color, "width": width},
                    **({"hoverinfo": "skip"} if silent else {}),
                    **self._shown(axes, collection.get_label()),
                    **self._refs(axes),
                )
            )
            return
        values = _values(array).ravel()
        coloraxis = self._coloraxis(collection)
        pool = self._bins.setdefault(
            coloraxis,
            {
                # where the pool's traces go: at its first collection, so that artists drawn
                # later (a higher zorder) stay on top
                "at": len(self.data),
                "cmap": collection.get_cmap(),
                "width": float(np.atleast_1d(collection.get_linewidths())[0])
                * PX_PER_PT,
                "segments": [[] for _ in range(self._BINS)],
            },
        )
        scaled = np.clip(np.nan_to_num(collection.norm(values), nan=0.0), 0, 1)
        which = np.minimum((scaled * self._BINS).astype(int), self._BINS - 1)
        for i, b in enumerate(which):
            pool["segments"][b].append(segments[i])

    def _flush_bins(self, axes):
        # the last pool first, so that the earlier positions stay valid
        for coloraxis, pool in sorted(
            self._bins.items(), key=lambda item: -item[1]["at"]
        ):
            traces = []
            for b, chosen in enumerate(pool["segments"]):
                traces.append(
                    dict(
                        type="scatter",
                        mode="lines",
                        x=_nan_joined([s[:, 0] for s in chosen]),
                        y=_nan_joined([s[:, 1] for s in chosen]),
                        line={
                            "color": _rgba(pool["cmap"]((b + 0.5) / self._BINS)),
                            "width": pool["width"],
                        },
                        showlegend=False,
                        name="",
                        hoverinfo="x+y",
                        **self._refs(axes),
                    )
                )
            self.data[pool["at"] : pool["at"]] = traces
            self._colorbar_holder(axes, coloraxis)
        self._bins = {}

    def _quiver(self, axes, quiver):
        """Arrows drawn as in Matplotlib: lengths from its autoscaled ``scale``, directions in screen
        space (``angles="uv"``), converted to data units of the current view."""
        ax = axes.ax
        box = ax.get_window_extent()
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        X, Y = np.ravel(quiver.X), np.ravel(quiver.Y)
        U, V = _values(quiver.U).ravel(), _values(quiver.V).ravel()
        scale = quiver.scale or 1.0
        reference = box.width if quiver.units in ("width", None) else box.height
        du, dv = U / scale * reference, V / scale * reference  # screen pixels
        to_x, to_y = (x1 - x0) / box.width, (y1 - y0) / box.height
        tips_x, tips_y = X + du * to_x, Y + dv * to_y
        length = np.hypot(du, dv)
        angle = np.arctan2(dv, du)
        head = 0.3 * length
        xs, ys = [], []
        for side in (1, -1):
            a = angle + np.pi - side * np.radians(22)
            xs.append(tips_x + head * np.cos(a) * to_x)
            ys.append(tips_y + head * np.sin(a) * to_y)
        nan = np.full_like(X, np.nan)
        px = np.stack([X, tips_x, nan, xs[0], tips_x, xs[1], nan], axis=1).ravel()
        py = np.stack([Y, tips_y, nan, ys[0], tips_y, ys[1], nan], axis=1).ravel()
        color = quiver.get_facecolor()
        color = _rgba(color[0]) if len(color) else "black"
        self.data.append(
            dict(
                type="scatter",
                mode="lines",
                x=px,
                y=py,
                line={"color": color, "width": 1.2},
                hoverinfo="skip",
                **self._shown(axes, quiver.get_label()),
                **self._refs(axes),
            )
        )
        self.data.append(
            dict(
                type="scatter",
                mode="markers",
                x=X,
                y=Y,
                marker={"size": 6, "opacity": 0},
                customdata=np.stack([U, V], axis=1),
                showlegend=False,
                name="",
                hovertemplate="x = %{x:.4g}, y = %{y:.4g}<br>(%{customdata[0]:.4g}, "
                "%{customdata[1]:.4g})<extra></extra>",
                **self._refs(axes),
            )
        )

    def _bars(self, axes) -> set:
        """Bar traces for the bar containers of the axes (``ax.bar``, ``ax.barh``, histograms).

        Returns the rectangles drawn this way, so that they are not converted as patches too.
        """
        from matplotlib.container import BarContainer

        drawn = set()
        for container in axes.ax.containers:
            if not isinstance(container, BarContainer) or not len(container):
                continue
            rectangles = [patch for patch in container if patch.get_visible()]
            if not rectangles:
                continue
            vertical = getattr(container, "orientation", "vertical") != "horizontal"
            first = rectangles[0]
            if vertical:  # position along x, length along y
                positions = [r.get_x() + 0.5 * r.get_width() for r in rectangles]
                lengths = [r.get_height() for r in rectangles]
                thickness = [r.get_width() for r in rectangles]
                bases = [r.get_y() for r in rectangles]
            else:
                positions = [r.get_y() + 0.5 * r.get_height() for r in rectangles]
                lengths = [r.get_width() for r in rectangles]
                thickness = [r.get_height() for r in rectangles]
                bases = [r.get_x() for r in rectangles]
            colors = {tuple(np.round(r.get_facecolor(), 3)) for r in rectangles}
            marker = {
                "color": (
                    _rgba(first.get_facecolor(), first.get_alpha())
                    if len(colors) == 1
                    else [_rgba(r.get_facecolor(), r.get_alpha()) for r in rectangles]
                )
            }
            if first.get_linewidth() > 0 and first.get_edgecolor()[3] > 0:
                marker["line"] = {
                    "color": _rgba(first.get_edgecolor()),
                    "width": first.get_linewidth() * PX_PER_PT,
                }
            trace = dict(
                type="bar",
                orientation="v" if vertical else "h",
                x=_values(positions) if vertical else _values(lengths),
                y=_values(lengths) if vertical else _values(positions),
                width=_values(thickness),
                marker=marker,
                **self._shown(axes, container.get_label()),
                **self._refs(axes),
            )
            if any(base != 0 for base in bases):
                trace["base"] = _values(bases)
            self.data.append(trace)
            drawn |= set(container)
        if drawn:
            # Matplotlib draws bars edge to edge, with no gap, in overlapping groups
            self.layout["bargap"] = 0
            self.layout["barmode"] = "overlay"
        return drawn

    def _arrow(self, axes, patch):
        """A ``FancyArrowPatch`` between two data points (a dimension line, an arrow): an annotation
        arrow with heads at the ends its style names, or a plain line for ``"-"``."""
        ends = getattr(patch, "_posA_posB", None)
        if ends is None or not all(self._branches(axes, patch)):
            warnings.warn(
                "an arrow along a path or outside the data coordinates is not converted",
                ConversionWarning,
                stacklevel=5,
            )
            return
        (x0, y0), (x1, y1) = ends
        style = type(
            patch.get_arrowstyle()
        ).__name__  # CurveAB, CurveB, CurveA, Curve, ...
        side = {"CurveAB": "end+start", "CurveB": "end", "CurveA": "start"}.get(style)
        color = _rgba(patch.get_edgecolor())
        width = max(patch.get_linewidth() * PX_PER_PT, 0.5)
        xscale, yscale = axes.ax.get_xscale(), axes.ax.get_yscale()

        def scaled(value, scale):
            return (
                float(np.log10(value)) if scale == "log" and value > 0 else float(value)
            )

        x0, x1 = scaled(x0, xscale), scaled(x1, xscale)
        y0, y1 = scaled(y0, yscale), scaled(y1, yscale)
        if side is None:
            self.shapes.append(
                dict(
                    type="line",
                    xref=axes.xref,
                    yref=axes.yref,
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    line={"color": color, "width": width},
                )
            )
            return
        self.annotations.append(
            dict(
                x=x1,
                y=y1,
                ax=x0,
                ay=y0,
                xref=axes.xref,
                yref=axes.yref,
                axref=axes.xref,
                ayref=axes.yref,
                text="",
                showarrow=True,
                arrowhead=2,
                arrowside=side,
                arrowsize=1,
                arrowwidth=width,
                arrowcolor=color,
                standoff=0,
                startstandoff=0,
            )
        )

    def _patch(self, axes, patch):
        from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

        if isinstance(patch, FancyArrowPatch):
            return self._arrow(axes, patch)
        x_data, y_data = self._branches(axes, patch)
        face = patch.get_facecolor()
        fill = _rgba(face) if patch.get_fill() else "rgba(0, 0, 0, 0)"
        shown = self._shown(axes, patch.get_label())
        if isinstance(patch, Rectangle) and (x_data or y_data):
            x, y = patch.get_x(), patch.get_y()
            shape = dict(
                type="rect",
                xref=axes.xref if x_data else f"{axes.xref} domain",
                yref=axes.yref if y_data else f"{axes.yref} domain",
                x0=x,
                x1=x + patch.get_width(),
                y0=y,
                y1=y + patch.get_height(),
                fillcolor=fill,
                line={"width": 0},
                layer="below",
            )
            if shown["showlegend"]:
                shape.update(
                    showlegend=True,
                    name=shown["name"],
                    **({"legend": shown["legend"]} if "legend" in shown else {}),
                )
            self.shapes.append(shape)
            return
        if isinstance(patch, Polygon) and x_data and y_data:
            xy = np.asarray(patch.get_xy(), dtype=float)
            edge = patch.get_edgecolor()
            filled = patch.get_fill() and face[3] > 0
            # an outline where it shows: a step histogram (not filled), or an edge in another
            # colour than the face (a filled polygon's default edge is its own colour)
            outlined = (
                patch.get_linewidth() > 0
                and edge[3] > 0
                and (not filled or tuple(edge) != tuple(face))
            )
            line = (
                {
                    "color": _rgba(edge, patch.get_alpha()),
                    "width": patch.get_linewidth() * PX_PER_PT,
                    "dash": _line_dash(patch),
                }
                if outlined
                else {"width": 0}
            )
            self.data.append(
                dict(
                    type="scatter",
                    mode="lines",
                    x=xy[:, 0],
                    y=xy[:, 1],
                    fill="toself" if filled else "none",
                    fillcolor=fill,
                    line=line,
                    **shown,
                    **self._refs(axes),
                )
            )
            return
        warnings.warn(
            f"a {type(patch).__name__} is not converted to Plotly",
            ConversionWarning,
            stacklevel=4,
        )

    def _text(self, axes, text):
        from matplotlib.text import Annotation

        ax = axes.ax
        offset = (0.0, 0.0)
        if isinstance(text, Annotation):
            x, y = text.xy
            coords = {"data": (True, True), "axes fraction": (False, False)}
            if text.xycoords not in coords:
                warnings.warn(
                    f"an annotation at {text.xycoords!r} is not converted",
                    ConversionWarning,
                    stacklevel=4,
                )
                return
            x_data, y_data = coords[text.xycoords]
            if text.anncoords == "offset points":
                offset = np.asarray(text.xyann, dtype=float) * PX_PER_PT
            elif text.anncoords != text.xycoords or text.xyann != text.xy:
                warnings.warn(
                    f"annotation text at {text.anncoords!r} is placed at its point",
                    ConversionWarning,
                    stacklevel=4,
                )
        else:
            x, y = text.get_position()
            x_data, y_data = text.get_transform().contains_branch_seperately(
                ax.transData
            )
        yref = axes.yref
        ha = {"left": "left", "center": "center", "right": "right"}.get(
            text.get_horizontalalignment(), "left"
        )
        va = {
            "top": "top",
            "center": "middle",
            "center_baseline": "middle",
            "bottom": "bottom",
            "baseline": "bottom",
        }.get(text.get_verticalalignment(), "bottom")
        xscale, yscale = ax.get_xscale(), ax.get_yscale()
        xv = float(np.log10(x)) if x_data and xscale == "log" and x > 0 else float(x)
        yv = float(np.log10(y)) if y_data and yscale == "log" and y > 0 else float(y)
        self.annotations.append(
            dict(
                text=plotly_text(text.get_text()),
                x=xv,
                y=yv,
                xref=axes.xref if x_data else f"{axes.xref} domain",
                yref=yref if y_data else f"{yref} domain",
                xanchor=ha,
                yanchor=va,
                xshift=float(offset[0]),
                yshift=float(offset[1]),
                showarrow=False,
                # Matplotlib turns text counterclockwise, Plotly clockwise
                **(
                    {"textangle": -float(text.get_rotation())}
                    if text.get_rotation()
                    else {}
                ),
                font={
                    "size": text.get_fontsize() * PX_PER_PT * 0.95,
                    "color": _rgba(text.get_color()),
                },
            )
        )

    def _artist_3d(self, axes, artist):
        from mpl_toolkits.mplot3d.art3d import Line3D, Path3DCollection

        scene = axes.scene
        if isinstance(artist, Line3D):
            xs, ys, zs = (np.asarray(v, dtype=float) for v in artist.get_data_3d())
            self.data.append(
                dict(
                    type="scatter3d",
                    mode="lines",
                    x=xs,
                    y=ys,
                    z=zs,
                    scene=scene,
                    line={
                        "color": _rgba(artist.get_color(), artist.get_alpha()),
                        "width": max(artist.get_linewidth() * PX_PER_PT, 2.0),
                    },
                    **self._shown(axes, artist.get_label()),
                )
            )
        elif isinstance(artist, Path3DCollection):
            xs, ys, zs = (np.asarray(v, dtype=float) for v in artist._offsets3d)
            marker = self._scatter_marker(axes, artist)
            marker.pop("line", None)
            marker["size"] = (
                marker["size"] * 0.6
                if np.isscalar(marker["size"])
                else marker["size"] * 0.6
            )
            self.data.append(
                dict(
                    type="scatter3d",
                    mode="markers",
                    x=xs,
                    y=ys,
                    z=zs,
                    scene=scene,
                    marker=marker,
                    **self._shown(axes, artist.get_label()),
                )
            )
        elif getattr(artist, "get_text", None) is not None and not artist.get_text():
            return
        else:
            warnings.warn(
                f"a {type(artist).__name__} in a 3-D axes is not converted",
                ConversionWarning,
                stacklevel=4,
            )

    # --- artists ------------------------------------------------------------------------------
    def _artists(self, axes):
        from matplotlib.collections import LineCollection, PathCollection, QuadMesh
        from matplotlib.contour import ContourSet
        from matplotlib.image import AxesImage
        from matplotlib.legend import Legend
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        from matplotlib.quiver import Quiver
        from matplotlib.text import Annotation, Text

        ax = axes.ax
        legend = ax.get_legend()
        self._legend_labels = (
            {t.get_text() for t in legend.get_texts()} if legend is not None else set()
        )
        if legend is not None and self._legend_labels:
            self._legend(axes)
        skip = {
            ax.patch,
            ax.title,
            ax._left_title,
            ax._right_title,
            legend,
            *ax.spines.values(),
            ax.xaxis,
            ax.yaxis,
        }
        if axes.kind == "3d":
            skip |= {ax.zaxis}
        if axes.kind != "3d":
            skip |= self._bars(
                axes
            )  # the rectangles of ax.bar/barh, drawn as bar traces
        children = [c for c in ax.get_children() if c not in skip and c.get_visible()]
        children.sort(
            key=lambda c: c.get_zorder()
        )  # stable: equal zorders keep their order
        self._bins = {}  # colored line collections of this axes, pooled per coloraxis
        for artist in children:
            if axes.kind == "3d":
                self._artist_3d(axes, artist)
            elif isinstance(artist, QuadMesh):
                self._mesh(axes, artist)
            elif isinstance(artist, AxesImage):
                self._image(axes, artist)
            elif isinstance(artist, ContourSet):
                self._contours(axes, artist)
            elif isinstance(artist, Quiver):
                self._quiver(axes, artist)
            elif isinstance(artist, Line2D):
                self._line(axes, artist)
            elif isinstance(artist, PathCollection):
                self._scatter(axes, artist)
            elif isinstance(artist, LineCollection):
                self._line_collection(axes, artist)
            elif isinstance(artist, Patch):
                self._patch(axes, artist)
            elif isinstance(artist, Annotation):
                self._text(axes, artist)
            elif isinstance(artist, Text):
                if artist.get_text():
                    self._text(axes, artist)
            elif isinstance(artist, Legend):
                continue
            else:
                warnings.warn(
                    f"a {type(artist).__name__} is not converted to Plotly",
                    ConversionWarning,
                    stacklevel=3,
                )
        self._flush_bins(axes)

    def _plain_hover_names(self):
        """Hover labels with the Unicode form of a LaTeX legend name, which plotly.js shows as written."""
        for trace in self.data:
            plain = self._plain_names.get(trace.get("name"))
            if plain is None or trace.get("hovertemplate") is not None:
                continue
            if trace.get("hoverinfo") in ("skip", "none"):
                continue
            if trace.get("type") in ("scatter", "bar"):
                trace["hovertemplate"] = f"(%{{x}}, %{{y}})<extra>{plain}</extra>"
            else:
                trace["hoverlabel"] = {**trace.get("hoverlabel", {}), "namelength": 0}

    def convert(self, artists=True):
        """The data and the layout; without ``artists`` only the axes, titles and color bars."""
        self.axes, colorbars = self._classify()
        self.native = (
            sum(1 for a in self.axes if a.parent is None) == 1
            and self.axes[0].kind == "2d"
            if self.axes
            else True
        )
        self.margin = (
            {"l": 70, "r": 30, "t": 60, "b": 55}
            if self.native
            else {"l": 8, "r": 8, "t": 8, "b": 8}
        )
        if not self.native and any(
            a.parent is None
            and (a.ax.get_title() or a.ax.get_title("left"))
            and a.ax.get_position().y1 > 0.8
            for a in self.axes
        ):
            # room for the titles of the top row of panels, whatever the figure's height on the
            # page (Matplotlib's room above them is a fraction of the height, Plotly's margin is
            # in pixels)
            self.margin["t"] = 30
        # left to right, as Matplotlib placed them (Plotly stacks a lone axes' colorbars in this order)
        for colorbar in sorted(colorbars, key=lambda c: c.ax.get_position().x0):
            self._coloraxis(colorbar.mappable, colorbar)
        suptitle = (
            self.figure.get_suptitle() if hasattr(self.figure, "get_suptitle") else ""
        )
        for axes in self.axes:
            self._axes_layout(axes)
            if artists:
                self._artists(axes)
        self._coloraxis_layout()
        self._titles(suptitle)
        layout = self.layout
        layout.update(
            width=round(self.width),
            height=round(self.height),
            margin=self.margin,
            template="plotly_white",
            plot_bgcolor="white",
            hovermode="closest",
            showlegend=any(t.get("showlegend") for t in self.data)
            or any(s.get("showlegend") for s in self.shapes),
            meta={
                "converted_from": "matplotlib",
                # the caption a figure carries (plasma_plots.figure(caption=...), maxplotlib)
                **(
                    {"caption": self.figure.caption}
                    if getattr(self.figure, "caption", None)
                    else {}
                ),
            },
        )
        if self.shapes:
            layout["shapes"] = self.shapes
        if self.annotations:
            layout["annotations"] = self.annotations
        if self.images:
            layout["images"] = self.images
        self._plain_hover_names()
        return {"data": self.data, "layout": layout}


# ---------------------------------------------------------------------------------------------
# Converting one figure
# ---------------------------------------------------------------------------------------------
def bare(figure):
    """Strip a Plotly figure to its data, for a header picture or a front page.

    The axes, ticks, grid, titles, legend, color bars, sliders and buttons go, the background
    becomes transparent and the margins zero: the counterpart of the ``"bare"`` Matplotlib style
    (see :mod:`plasma_plots.styles`). An animation keeps its frames.

    Parameters
    ----------
    figure : plotly.graph_objects.Figure
        The figure; changed in place.

    Returns
    -------
    plotly.graph_objects.Figure
        The same figure.

    Examples
    --------
    >>> result = phi.plasma.plot.animation(x="x", y="y", backend="plotly")
    >>> bare(result.fig).write_json("docs/public/plotly/hero.json")
    """
    hidden = dict(visible=False, showgrid=False, zeroline=False)
    figure.update_layout(
        title=None,
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=0, b=0),
        sliders=[],
        updatemenus=[],
        annotations=[],
    )
    figure.update_xaxes(**hidden)
    figure.update_yaxes(**hidden)
    for trace in figure.data:
        if "showscale" in trace:
            trace.showscale = False
    figure.update_coloraxes(showscale=False)
    figure.update_scenes(xaxis_visible=False, yaxis_visible=False, zaxis_visible=False)
    return figure


def to_plotly(figure, *, strict: bool = False):
    """Convert a drawn Matplotlib figure into an interactive Plotly figure.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        A figure drawn by one of the plotting functions (or any figure with the artists they
        use, see :mod:`plasma_plots.plotly_backend`).
    strict : bool, optional
        Raise instead of warning when a part of the figure cannot be converted. Default:
        ``False``.

    Returns
    -------
    plotly.graph_objects.Figure
        The same content: traces for the data, shapes for lines and bands spanning an axes,
        annotations for text, a colorbar per Matplotlib colorbar.

    Raises
    ------
    ImportError
        If plotly is not installed.

    See Also
    --------
    animation_to_plotly : The same for an animation.
    plasma_plots.plotting.PlotResult.to_plotly : The same for a plot result.

    Examples
    --------
    >>> result = plot_slice(phi.isel(t=-1, eta3=0))
    >>> to_plotly(result.fig).write_html("phi.html")
    """
    go = _plotly()
    with warnings.catch_warnings():
        if strict:
            warnings.simplefilter("error", ConversionWarning)
        converted = _FigureConverter(figure).convert()
    return go.Figure(data=converted["data"], layout=converted["layout"])


# ---------------------------------------------------------------------------------------------
# Animations and viewers
# ---------------------------------------------------------------------------------------------
_FRAME_LAYOUT = ("title", "annotations", "images", "shapes")


def _signature(trace):
    return (
        trace.get("type"),
        trace.get("name", ""),
        trace.get("mode", ""),
        trace.get("xaxis"),
        trace.get("yaxis"),
    )


def _aligned(snapshots):
    """The traces of every frame, aligned: a trace missing from some frames (e.g. a contour level the
    field reaches only later) is kept in every frame, hidden where it is missing."""
    import difflib

    union = [_signature(t) for t in snapshots[0]["data"]]
    for snapshot in snapshots[1:]:
        signatures = [_signature(t) for t in snapshot["data"]]
        merged = []
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            None, union, signatures, autojunk=False
        ).get_opcodes():
            if tag == "equal":
                merged += union[i1:i2]
            else:  # keep both sides, in order: the union only grows
                merged += union[i1:i2] + signatures[j1:j2]
        union = merged
    frames, example = [], {}
    for snapshot in snapshots:
        signatures = [_signature(t) for t in snapshot["data"]]
        row, position = [None] * len(union), 0
        for trace, signature in zip(snapshot["data"], signatures):
            while union[position] != signature:
                position += 1
            row[position] = trace
            example.setdefault(position, trace)
            position += 1
        frames.append(row)
    sometimes = {j for row in frames for j, trace in enumerate(row) if trace is None}
    for row in frames:
        for j in sometimes:
            if row[j] is None:  # the same kind of trace, hidden, with nothing to show
                hidden = {
                    k: v
                    for k, v in example[j].items()
                    if k
                    in (
                        "type",
                        "name",
                        "mode",
                        "xaxis",
                        "yaxis",
                        "showlegend",
                        "legend",
                        "line",
                        "marker",
                    )
                }
                row[j] = {**hidden, "x": [], "y": [], "visible": False}
            else:
                row[j] = {**row[j], "visible": True}
    return frames


def _same(a, b) -> bool:
    """Whether two converted traces (nested dicts, lists and arrays) are equal."""
    if a is b:
        return True
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (np.ndarray, list, tuple)) or isinstance(
        b, (np.ndarray, list, tuple)
    ):
        try:
            x, y = np.asarray(a), np.asarray(b)
        except ValueError:
            return False
        if x.shape != y.shape:
            return False
        if x.dtype.kind in "fc" or y.dtype.kind in "fc":
            return bool(
                np.array_equal(x.astype(float), y.astype(float), equal_nan=True)
            )
        return bool(np.array_equal(x, y))
    return a == b


def _hide_unseen(frames, layouts, smallest=1 / 200):
    """Hide the heatmaps of a zoom that a frame does not show: a browser redraws every visible one.

    Those are the ones behind a finer heatmap that fills the axes, and those of a pixel or two
    (``smallest`` of the axes). The first one stays, for a reader who zooms out.
    """
    boxes = {}  # trace index -> its extent and whether it has no gaps
    for j, trace in enumerate(frames[0]):
        if trace.get("type") == "heatmap":
            x, y = np.asarray(trace["x"]), np.asarray(trace["y"])
            if x.dtype.kind == y.dtype.kind == "f":
                box = (x.min(), x.max(), y.min(), y.max())
                full = trace.get("opacity", 1) == 1 and np.isfinite(trace["z"]).all()
                boxes[j] = box, bool(full)
    for frame, layout in zip(frames, layouts):
        covered = set()  # the axes that a heatmap drawn later fills
        for j in reversed(boxes):
            (x0, x1, y0, y1), full = boxes[j]
            names = frame[j].get("xaxis", "x"), frame[j].get("yaxis", "y")
            axes = [layout.get(f"{name[0]}axis{name[1:]}", {}) for name in names]
            if any("range" not in a or a.get("type") == "log" for a in axes):
                continue
            (left, right), (low, high) = (sorted(a["range"]) for a in axes)
            size = min((x1 - x0) / (right - left), (y1 - y0) / (high - low))
            seen = j == min(boxes) or (names not in covered and size >= smallest)
            frame[j] = {**frame[j], "visible": bool(seen)}
            dx, dy = 1e-3 * (right - left), 1e-3 * (high - low)
            if (
                full
                and x0 <= left + dx
                and x1 >= right - dx
                and y0 <= low + dy
                and y1 >= high - dy
            ):
                covered.add(names)


def _constant_keys(frames):
    """``(trace index, key)`` of the coordinates that are the same in every frame."""
    constant = set()
    for i, trace in enumerate(frames[0]):
        for key in ("x", "y", "z"):
            if key in trace and all(
                key in frame[i] and _same(frame[i][key], trace[key])
                for frame in frames[1:]
            ):
                constant.add((i, key))
    return constant


def _round_digits(values, precision):
    """Values rounded to a relative precision, to a few bits of each number."""
    mantissa, exponent = np.frexp(values)
    scale = 2.0 ** np.ceil(-np.log2(precision))
    return np.ldexp(np.rint(mantissa * scale) / scale, exponent)


def _compact(frames, layout):
    """Round the heatmaps of an animation to ``FRAME_PRECISION`` and store them in single precision.

    The values are rounded to multiples of a power of two, which leaves most bits of a number
    zero: several times fewer bytes in a compressed page.
    """
    if not FRAME_PRECISION:
        return
    for j, trace in enumerate(frames[0]):
        if trace.get("type") != "heatmap":
            continue
        axis = layout.get(trace.get("coloraxis"), {})
        for key in ("z", "customdata"):
            rows = [frame[j] for frame in frames if key in frame[j]]
            # frames may share the values of a field that never changes
            shared = {id(row[key]): row[key] for row in rows}
            arrays = {i: np.asarray(v, dtype=float) for i, v in shared.items()}
            finite = [a[np.isfinite(a)] for a in arrays.values()]
            low = min((a.min() for a in finite if a.size), default=0.0)
            high = max((a.max() for a in finite if a.size), default=0.0)
            largest = max(abs(low), abs(high))
            if (
                key == "customdata"
            ):  # on a logarithmic scale: so many digits of each value
                rounded = {
                    i: _round_digits(a, FRAME_PRECISION) for i, a in arrays.items()
                }
            else:
                span = high - low
                if "cmin" in axis and "cmax" in axis:
                    span = min(span, axis["cmax"] - axis["cmin"]) or span
                # values that differ little from a large mean need double precision
                if not span > 0 or FRAME_PRECISION * span < 2.0**-22 * largest:
                    continue
                step = 2.0 ** np.floor(np.log2(FRAME_PRECISION * span))
                rounded = {i: np.rint(a / step) * step for i, a in arrays.items()}
            if largest > np.finfo(np.float32).max:
                continue
            single = {i: values.astype(np.float32) for i, values in rounded.items()}
            for row in rows:
                row[key] = single[id(row[key])]


def animation_to_plotly(
    animation,
    *,
    labels=None,
    prefix: str | None = None,
    play: bool = True,
    strict: bool = False,
):
    """Convert a Matplotlib animation of the plotting functions into a Plotly figure with frames.

    Every frame is drawn by the animation's own update function and converted like a figure, so
    the frames show what the Matplotlib animation shows; a slider (and Play/Pause buttons)
    steps through them. The values of heatmaps are rounded to a thousandth of their range
    (:data:`FRAME_PRECISION`), which makes the page several times smaller.

    Parameters
    ----------
    animation : matplotlib.animation.FuncAnimation
        The animation, e.g. from :func:`~plasma_plots.plotting.animate_slices`.
    labels : sequence of str, optional
        One slider label per frame. Default: the sweep values the animation was made for (for the
        animations of this package), else the frame numbers.
    prefix : str, optional
        Shown before the current label, e.g. ``"t = "``. Default: the sweep's name.
    play : bool, optional
        Add Play and Pause buttons. Default: ``True``.
    strict : bool, optional
        Raise instead of warning when a part of a frame cannot be converted. Default: ``False``.

    Returns
    -------
    plotly.graph_objects.Figure
        The first frame, with every frame in ``figure.frames``.

    Raises
    ------
    ValueError
        If the frames do not all have the same kinds of traces.

    See Also
    --------
    to_plotly : The conversion of one figure.

    Examples
    --------
    >>> animation = animate_slices(phi.isel(eta3=0), step=2)
    >>> animation_to_plotly(animation).write_html("phi.html")
    """
    go = _plotly()
    frames = list(animation.new_frame_seq())
    if not frames:
        raise ValueError("the animation has no frames")
    sweep = getattr(animation, "_plasma_sweep", None)
    if labels is None:
        labels = (
            [f"{v:.4g}" for v in sweep[1]]
            if sweep is not None and len(sweep[1]) == len(frames)
            else [str(i) for i in range(len(frames))]
        )
    if prefix is None:
        prefix = (
            f"{plotly_text(sweep[0], math='unicode')} = " if sweep is not None else ""
        )
    if len(labels) != len(frames):
        raise ValueError(f"got {len(labels)} labels for {len(frames)} frames")
    snapshots = []
    with warnings.catch_warnings():
        if strict:
            warnings.simplefilter("error", ConversionWarning)
        for frame in frames:
            animation._func(frame, *animation._args)
            if snapshots and getattr(animation, "_plasma_still", False):
                # only the view moves: the drawn fields are those of the first frame
                first = snapshots[0]
                layout = _FigureConverter(animation._fig).convert(artists=False)[
                    "layout"
                ]
                snapshots.append(
                    {
                        "data": first["data"],
                        "layout": {
                            key: layout.get(key, value)
                            if key == "title" or re.fullmatch(r"[xy]axis\d*", key)
                            else value
                            for key, value in first["layout"].items()
                        },
                    }
                )
                continue
            snapshots.append(_FigureConverter(animation._fig).convert())
    animation._draw_was_started = (
        True  # it was drawn, frame by frame: no "deleted without rendering" warning
    )
    traces = _aligned(snapshots)  # one list per frame, the same traces in every one
    if getattr(animation, "_plasma_still", False):
        _hide_unseen(traces, [snapshot["layout"] for snapshot in snapshots])
    first = snapshots[0]
    _compact(traces, first["layout"])
    # axes whose limits change, e.g. a zoom
    moving = [
        key
        for key, axis in first["layout"].items()
        if re.fullmatch(r"[xy]axis\d*", key)
        and any(s["layout"][key].get("range") != axis.get("range") for s in snapshots)
    ]
    # color scales that change, e.g. with limits of their own in every frame
    scales = [
        key
        for key in {
            k for s in snapshots for k in s["layout"] if k.startswith("coloraxis")
        }
        if not all(
            _same(s["layout"].get(key, []), first["layout"].get(key, []))
            for s in snapshots
        )
    ]
    figure = go.Figure(data=traces[0], layout=first["layout"])
    # a frame names only what changes: traces that are the same in every frame (a static contour,
    # the domain's boundary, a fixed background) and the coordinates every frame shares (a mesh's
    # grid) are stored once, in the figure itself
    static = [
        j
        for j in range(len(traces[0]))
        if all(_same(frame[j], traces[0][j]) for frame in traces[1:])
    ]
    changing = [j for j in range(len(traces[0])) if j not in static]
    constant = _constant_keys(traces)
    figure.frames = [
        go.Frame(
            data=[
                {k: v for k, v in frame[j].items() if (j, k) not in constant}
                for j in changing
            ],
            traces=changing,
            name=str(i),
            layout={
                **{
                    key: snapshot["layout"].get(
                        key, [] if key != "title" else {"text": ""}
                    )
                    for key in (*_FRAME_LAYOUT, *sorted(scales))
                },
                **{
                    key: {"range": snapshot["layout"][key].get("range")}
                    for key in moving
                },
            },
        )
        for i, (frame, snapshot) in enumerate(zip(traces, snapshots))
    ]
    duration = int(getattr(animation, "_interval", 100))
    steps = [
        dict(
            method="animate",
            label=label,
            args=[
                [str(i)],
                {
                    "mode": "immediate",
                    "frame": {"duration": 0, "redraw": True},
                    "transition": {"duration": 0},
                },
            ],
        )
        for i, label in enumerate(labels)
    ]
    extra = 90 if play else 70
    figure.update_layout(
        height=figure.layout.height + extra,
        margin={
            **figure.layout.margin.to_plotly_json(),
            "b": figure.layout.margin.b + extra,
        },
        sliders=[
            dict(
                active=0,
                steps=steps,
                x=0.0,
                len=1.0,
                y=0,
                yanchor="top",
                # beside the buttons, which keep their width on a small figure
                pad={"t": 45, "l": 110} if play else {"t": 35},
                currentvalue={"prefix": prefix, "xanchor": "right"},
            )
        ],
    )
    if play:
        figure.update_layout(
            updatemenus=[
                dict(
                    type="buttons",
                    direction="left",
                    showactive=False,
                    x=0.0,
                    y=0,
                    xanchor="left",
                    yanchor="top",
                    pad={"t": 50, "r": 10},
                    buttons=[
                        dict(
                            label="▶",
                            method="animate",
                            args=[
                                None,
                                {
                                    "frame": {"duration": duration, "redraw": True},
                                    "fromcurrent": True,
                                    "transition": {"duration": 0},
                                },
                            ],
                        ),
                        dict(
                            label="❚❚",
                            method="animate",
                            args=[
                                [None],
                                {
                                    "frame": {"duration": 0, "redraw": False},
                                    "mode": "immediate",
                                    "transition": {"duration": 0},
                                },
                            ],
                        ),
                    ],
                )
            ]
        )
    return figure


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
    animation_to_plotly : The conversion behind this one.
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
        return _plotly_result(to_plotly(result.fig), result)
    sweep = controls[0]
    view = View(
        x=x,
        y=y,
        sweep=sweep,
        coordinates=viewer.view.coordinates,
        plane=viewer.view.plane,
    )
    animation = animate_slices(data, view=view, **options)
    figure = animation_to_plotly(animation, play=False)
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
            return _plotly_result(to_plotly(result.fig), result)
        if isinstance(result, InteractiveSliceViewer):
            return viewer_to_plotly(result)
        if _is_animation(result):
            figure = animation_to_plotly(result)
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
