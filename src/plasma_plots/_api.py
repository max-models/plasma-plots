"""A compact index of the whole API, for people and coding agents: ``python -m plasma_plots api``.

One line per accessor method and public function, with its signature and the first line of its
docstring, grouped by where it is reached (``array.plasma.plot``, ``out.plot``, ...), after the
conventions every method shares. It is generated from the code, so it cannot go stale; ``API.md``
in the repository and ``/llms-api.txt`` on the docs site are this text (``scripts/api_index.py``).
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import re

from ._docs import plain, summary

HEADER = """# plasma-plots API index

Plots and diagnostics of labeled xarray data from plasma simulations (Struphy, and any code
whose output follows the same conventions, e.g. GENE). Generated from the code by
`python -m plasma_plots api`: every accessor method and public function, with its signature
and one-line summary. `help()` on any of them shows every parameter; the guides with figures are
at https://max-models.github.io/plasma-plots.

## Conventions every method shares

- **Accessors, not functions.** `import plasma_plots` adds `.plasma` to every
  `xarray.DataArray` and `xarray.Dataset`: `array.plasma.plot.*`, `.analysis.*`, `.data.*`. A
  Struphy `Output` also gets `out.plot.*` and `out.analysis.*` (and loads plasma-plots itself).
- **Selection by keyword.** Name every dimension a plot does not draw: an integer is a position
  (`t=-1` the last, `t=0` the first), a float the nearest coordinate value (`t=0.35`).
  Unknown names, strings and bools raise `TypeError`.
- **Dimensions and attributes.** Time is `t`; logical space `eta1`, `eta2`, `eta3` (mapped
  coordinates `X`, `Y`, `Z` as 2-D/3-D coordinates); vector components `component`; markers
  `marker`. Labels come from `attrs["label"]` (mathtext), units from `attrs["units"]`,
  coordinate labels from their `label`/`long_name`/`units`; `attrs["run"]` titles a figure,
  `attrs["run_name"]` names a run in comparisons.
- **GVEC.** `.plasma` reads GVEC's evaluations (`state.evaluate(...)`) itself: the dimensions
  become `rho`, `theta`/`theta_B`/`theta_P`, `zeta`/`zeta_B` (angles in radians, with a
  `period`), `pos` the `X`, `Y`, `Z` coordinates, `xyz` the `component`; call
  `plasma_plots.from_gvec(ds)` once on the Dataset to give every variable its geometry.
- **DESC.** `plasma_plots.from_desc(eq, names, rho=, theta=, zeta=, sfl=None|"pest")` evaluates a
  DESC equilibrium into a Dataset over `rho`, `theta`/`theta_P`, `zeta` with `X`, `Y`, `Z`
  coordinates and Cartesian vectors; variables keep DESC's names (`ev["|B|"]`), `"sqrt(g)"` is
  the Jacobian.
- **Coils.** `plasma_plots.from_coilset(coilset, n_points=128)` expands a CoilStellaration
  coilset (dict, JSON, `Coilset`) or a DESC `CoilSet` of `FourierXYZCoil` into every coil, a Dataset
  over `coil`, `s` with `X`, `Y`, `Z`, `current`, `length`, `curvature`;
  `plasma_plots.from_boundary(boundary)` evaluates a ConStellaration `SurfaceRZFourier` over
  `rho=[1]`, `theta`, `zeta` (attrs `minor_radius`, `major_radius`);
  `coils.plasma.plot.coils_3d(color_by=, surface=)` draws them.
- **plasma-data.** `plasma_plots.from_plasma_data(ds_or_path)` reads the max-models output format, field
  maps and beam markers (recognised by `Conventions`; `.plasma` does it too); a run has
  `run.plasma.plot.overview()` (and `.density()`, `.fields()`, `.scalars()`), and
  `run.plasma.data.markers()` brings marker samples into the marker layout.
- **Return values.** Plots return a `PlotResult` (`.fig`, `.ax`, `.artists`, `.fit_results`,
  `.data`, `.save(path)`, `.show()`, `.to_plotly()`, `.to_tikz()`, `.to_canvas()`);
  Matplotlib animations a `FuncAnimation`;
  PyVista views a `pyvista.Plotter`; analysis methods labeled xarray objects (which have
  `.plasma` again) or small result dataclasses (`FitResult`, `OscillationFit`, ...).
  `array.plasma.data.<plot>(...)` returns the data a plot would draw, without drawing it.
- **Backends.** Every Matplotlib plot takes `backend="plotly"` for an interactive Plotly figure
  (in a `PlotResult`; animations get a slider), or `backend="tikz"` for TikZ/pgfplots code with
  LaTeX text (`result.save("fig.tex")`, `.tikz`, `.pdf`; still figures only);
  `plasma_plots.set_backend("plotly")` sets the default. `ax=` draws into your own axes
  (Matplotlib only); `plasma_plots.figure(rows, cols)` composes several plots into one figure,
  with any backend.
- **MPI.** Under `mpirun`, plots draw and save on rank 0 only; other ranks get a `SkippedPlot`
  whose methods do nothing. Analysis runs on every rank.
- **Theory.** `plasma_plots.theory.*` are plain functions (complex ω for dispersion relations)
  that go straight into `branches=`, `reference=` and `theory=` of the plots.

## Parameters that mean the same everywhere

- **2-D slices** (`slice`, `panels`, `animation`, `viewer`, `frames`, `view`) draw the two
  dimensions `x=` and `y=` (logical, e.g. `x="eta1", y="eta2"`, or `x="eta1", y="t"` for a
  space-time map), or with `coords="physical", plane="XY"` the mapped coordinates; `plane` is
  one of `"XY"`, `"XZ"`, `"YZ"`, `"RZ"` (`"RZ"`: R = √(X² + Y²), the poloidal plane of a torus).
  `symmetric=True` centres the colours on zero, `robust=True` clips outliers, `levels=` adds
  contour lines, `overlays={...}` a second field's contours, the boundary, lines and points;
  `xlabel=`, `ylabel=`, `colorbar_label=` replace the labels.
- **Fits on plots** take a time window, not a fit: `plot.timeseries(fit=(t0, t1))` (or `fit=True`
  for all), `fit_amplitude=True` for a squared quantity such as an energy; the fit is then in
  `result.fit_results[0]`. **Fits in analysis** take `window=(t0, t1)`:
  `analysis.growth_rate(window=(t0, t1)).rate`.
- **References and theory:** `reference=` (a function of `t` or `x`, or of `x` and `t`, an array,
  an `(x, y)` pair, or a dict of labels to these), `branches={"label": omega_of_k}`,
  `theory=` of `against_theory`.
- **Animations:** `step=n` keeps every n-th frame, `max_frames=n` at most n evenly spaced ones;
  `interval=` is the delay in ms. With `backend="plotly"` they return a `PlotResult` with a slider;
  `result.save("movie.png", frame=k)` saves frame k as the image.
- **Markers** (`dataset.plasma.plot.*` of orbits or particles): `x=`/`y=` name variables of the
  Dataset (`x="R"` is √(x² + y²) if not a variable), `color=` a variable name or
  `"classification"` (passing/trapped/lost, needs `v_par`); animations take `trail=n`,
  `paths=True`, `background=` a field.
- **Composing:** `with plasma_plots.figure(2, 1, sharex=True) as fig:` then `ax=fig[0]`,
  `ax=fig[1]` (flat index, or `fig[row, col]`); `fig.save(...)` after the block (inside it,
  it saves the panels drawn so far).
"""

# (heading, how it is reached, class path)
ACCESSORS = [
    ("array.plasma.plot", "array.plasma.plot", "accessors.ArrayPlots"),
    ("array.plasma.plot.view(...)", "view", "accessors.SliceView"),
    ("array.plasma.analysis", "array.plasma.analysis", "accessors.ArrayAnalysis"),
    ("array.plasma.data", "array.plasma.data", "accessors.ArrayData"),
    ("dataset.plasma.plot", "dataset.plasma.plot", "accessors.DatasetPlots"),
    ("dataset.plasma.analysis", "dataset.plasma.analysis", "accessors.DatasetAnalysis"),
    ("dataset.plasma.data", "dataset.plasma.data", "accessors.DatasetData"),
    ("out.plot (a Struphy Output)", "out.plot", "output_accessors.OutputPlots"),
    ("out.plot.profile", "out.plot.profile", "output_accessors.ProfilePlots"),
    (
        "out.analysis (a Struphy Output)",
        "out.analysis",
        "output_accessors.OutputAnalysis",
    ),
]
TOP_LEVEL = [
    "plasma_plots.figure",
    "plasma_plots.plot_domain",
    "plasma_plots.plot_quadtree",
    "plasma_plots.animate_quadtree",
    "plasma_plots.amr_cells",
    "plasma_plots.plot_amr",
    "plasma_plots.animate_amr",
    "plasma_plots.amr_to_grid",
    "plasma_plots.Movie",
    "plasma_plots.Movie.add",
    "plasma_plots.Movie.dataset",
    "plasma_plots.Movie.play",
    "plasma_plots.Movie.picture",
    "plasma_plots.set_backend",
    "plasma_plots.get_backend",
    "plasma_plots.set_style",
    "plasma_plots.style",
    "plasma_plots.get_style",
    "plasma_plots.mpi_rank",
    "plasma_plots.is_plotting_rank",
    "plasma_plots.scene",
    "plasma_plots.pyvista_plots.Scene.save_html",
    "plasma_plots.pyvista_plots.Scene.save_png",
    "plasma_plots.plotting.PlotResult.save",
    "plasma_plots.plotting.PlotResult.show",
    "plasma_plots.plotting.PlotResult.to_plotly",
    "plasma_plots.plotting.PlotResult.to_json",
    "plasma_plots.plotting.PlotResult.to_html",
    "plasma_plots.plotly_backend.bare",
    "plasma_plots.plotly_backend.web_figure",
    "plasma_plots.labels.format_number",
    "plasma_plots.plotly_backend.save_posters",
    "plasma_plots.styles.to_dark",
    "plasma_plots.hero.from_array",
    "plasma_plots.plotly_backend.to_plotly",
    "plasma_plots.plotly_backend.animation_to_plotly",
    "plasma_plots.plotting.PlotResult.to_tikz",
    "plasma_plots.plotting.PlotResult.to_canvas",
    "plasma_plots.tikz_backend.to_tikz",
]
RESULTS = [
    "plasma_plots.plotting.PlotResult",
    "plasma_plots.analysis.FitResult",
    "plasma_plots.analysis.OscillationFit",
    "plasma_plots.analysis.ConvergenceFit",
    "plasma_plots.analysis.BranchFit",
    "plasma_plots.analysis.GrowthPhase",
    "plasma_plots.analysis.ModeFit",
    "plasma_plots.analysis.PenroseResult",
    "plasma_plots.spectral.TimeFilterResult",
    "plasma_plots.distributions.EnergyDistributionFit",
    "plasma_plots.amr.AMRCells",
    "plasma_plots.analysis.GrowthFit",
    "plasma_plots.plotting.View",
]
# the modules of plain functions behind the accessors, for arrays from anywhere
MODULES = [
    "plotting",
    "charts",
    "phase_space",
    "geometry",
    "mapped_domains",
    "trees",
    "amr",
    "distributions",
    "balance",
    "spectral_plots",
    "fieldline_plots",
    "analysis",
    "spectral",
    "fieldlines",
    "arrays",
    "gvec",
    "desc",
    "coils",
    "plasma_data",
    "run_plots",
    "pyvista_plots",
]
THEORY = [
    "kinetic",
    "slab",
    "waves",
    "parameters",
    "orbits",
    "exact",
    "numerics",
    "special",
]


def _default(value) -> str:
    if inspect.isfunction(value):
        return value.__name__
    text = repr(value)
    return text if len(text) <= 24 else text[:21] + "..."


def signature(function) -> str:
    """The parameters of ``function`` as compact text: names and defaults, no annotations."""
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return "(...)"
    parts, keyword_only = [], False
    for p in parameters:
        if p.name in ("self", "cls"):
            continue
        if p.kind is p.VAR_POSITIONAL:
            parts.append(f"*{p.name}")
            keyword_only = True
            continue
        if p.kind is p.KEYWORD_ONLY and not keyword_only:
            parts.append("*")
            keyword_only = True
        if p.kind is p.VAR_KEYWORD:
            parts.append(f"**{p.name}")
        elif p.default is p.empty:
            parts.append(p.name)
        else:
            parts.append(f"{p.name}={_default(p.default)}")
    return "(" + ", ".join(parts) + ")"


def _line(name, function) -> str:
    return f"- `{name}{signature(function)}`: {summary(function)}"


def _one_line(lines: list[str]) -> str:
    """A statement formatted over several lines, on one: ``f(\\n    x=1,\\n)`` as ``f(x=1)``."""
    code = lines[0]
    for line in lines[1:]:
        if line.startswith((")", "]", "}")):
            code = code.removesuffix(",") + line  # the formatter's trailing comma
        else:
            code += ("" if code.endswith(("(", "[", "{")) else " ") + line
    return code


def examples(function, limit=2) -> list[str]:
    """The first ``limit`` statements of the Examples section of a docstring."""
    doc = inspect.getdoc(function) or ""
    match = re.search(r"^Examples\n-+\n(.*?)(?=^\S[^\n]*\n-{3,}|\Z)", doc, re.S | re.M)
    if not match:
        return []
    statements = []  # each a list of lines: the ">>>" line and its "..." lines
    for line in match.group(1).splitlines():
        stripped = line.strip()
        if stripped.startswith(">>> "):
            statements.append([stripped[4:]])
        elif stripped.startswith("... ") and statements:
            statements[-1].append(stripped[4:].strip())
    found, comment = [], None
    for lines in statements:
        if lines[0].startswith(
            "#"
        ):  # a comment of its own line belongs to the next statement
            comment = lines[0]
            continue
        if not lines[0].startswith(("import ", "from ")):
            found.append(_one_line(lines) + (f"  {comment}" if comment else ""))
        comment = None
    return found[:limit]


def _with_examples(name, function) -> list[str]:
    return [_line(name, function)] + [
        f"  - e.g. `{code}`" for code in examples(function)
    ]


def _resolve(path):
    module, _, rest = path.partition(".")
    obj = (
        importlib.import_module(f"plasma_plots.{module}")
        if module != "plasma_plots"
        else None
    )
    if obj is None:
        import plasma_plots as obj
    for part in rest.split("."):
        if not hasattr(obj, part) and inspect.ismodule(obj):
            # a submodule the package does not import itself (e.g. tikz_backend)
            importlib.import_module(f"{obj.__name__}.{part}")
        obj = getattr(obj, part)
    return obj


def _public_functions(module):
    return [
        (name, obj)
        for name, obj in vars(module).items()
        if not name.startswith("_")
        and inspect.isfunction(obj)
        and obj.__module__ == module.__name__
    ]


def api_index() -> str:
    """The API index as Markdown: the shared conventions, then one line per method and function.

    Returns
    -------
    str
        The index; ``python -m plasma_plots api`` prints it.
    """
    import plasma_plots  # noqa: F401  (registers the accessors)

    out = [HEADER]
    out.append("## Accessor methods\n")
    for heading, reached, path in ACCESSORS:
        cls = _resolve(path)
        doc = plain(inspect.getdoc(cls) or "").split("\n\n")[0].replace("\n", " ")
        out.append(f"### {heading}\n\n{doc}\n")
        for name, member in vars(cls).items():
            if name.startswith("_") and name != "__call__":
                continue
            if isinstance(member, property):
                out.append(f"- `{reached}.{name}`: {summary(member.fget)}")
            elif inspect.isfunction(member):
                shown = reached if name == "__call__" else f"{reached}.{name}"
                out += _with_examples(shown, member)
        out.append("")
    out.append("## Top level\n")
    for path in TOP_LEVEL:
        out += _with_examples(path, _resolve(path))
    out.append("")
    out.append("## Result types\n")
    out.append(
        "What the methods return, with their fields (`help()` on the class explains each).\n"
    )
    for path in RESULTS:
        cls = _resolve(path)
        fields = [f.name for f in dataclasses.fields(cls) if not f.name.startswith("_")]
        out.append(f"- `{cls.__name__}({', '.join(fields)})`: {summary(cls)}")
    out.append("")
    out.append("## Plain functions behind the accessors\n")
    out.append(
        "The same plots and diagnostics as functions of arrays, e.g. `plot_slice(phi.isel(t=-1))`; each "
        "accessor method names its function first under See Also, and `help()` shows the parameters.\n"
    )
    for name in MODULES:
        module = importlib.import_module(f"plasma_plots.{name}")
        names = [fname for fname, _ in _public_functions(module)]
        if names:
            out.append(
                f"- `plasma_plots.{name}`: " + ", ".join(f"`{n}`" for n in names)
            )
    out.append("")
    out.append("## Command line: plasma-plots\n")
    out.append(
        "`plasma-plots info PATH`, `plot PATH PRODUCT METHOD key=value ... -o FILE` (any plot method above), "
        "`movie PATH PRODUCT ... -o FILE` and `quicklook PATH -o DIR`, on a Struphy run folder or a file "
        "xarray reads; `key=value` values: `t=-1` a position, `t=0.35` a value, `other=@name` another "
        "product. `plasma-plots COMMAND --help` for details. The same from Python, in `plasma_plots.cli`:\n"
    )
    from . import cli

    out += [_line(fname, function) for fname, function in _public_functions(cli)]
    out.append("")
    out.append("## Theory: plasma_plots.theory\n")
    out.append(
        "Analytic results to compare with, plain numpy; complex ω for dispersion relations.\n"
    )
    for name in THEORY:
        module = importlib.import_module(f"plasma_plots.theory.{name}")
        out.append(f"### plasma_plots.theory.{name}\n")
        out += [_line(fname, function) for fname, function in _public_functions(module)]
        out.append("")
    return "\n".join(out).rstrip() + "\n"
