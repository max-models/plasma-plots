"""The figures of a run of any code, and the command ``picnic plot`` made of them."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import xarray as xr
from matplotlib import pyplot as plt

from plasma_plots.run_plots import RunPlots, default_figures, plot_command

T = np.linspace(0.0, 4e-9, 5)
X = np.linspace(0.0, 1.0, 6)
Y = np.linspace(0.0, 2.0, 7)
SPECIES = ["e-", "H 1+"]


def product(*dims, units="V", **attrs):
    """An array over ``dims`` that grows along each of them."""
    coords = {
        "t": ("t", T, {"units": "s"}),
        "x": X,
        "y": Y,
        "z": np.linspace(0, 1, 4),
        "species": SPECIES,
        "target": ["x_min", "x_max", "wall"],
    }
    coords = {d: coords[d] for d in dims}
    array = xr.DataArray(0.0, coords=coords, dims=dims)
    sizes = [len(c[1]) if isinstance(c, tuple) else len(c) for c in coords.values()]
    return array.copy(data=1.0 + np.indices(sizes).sum(axis=0)).assign_attrs(
        units=units, **attrs
    )


class Run:
    """The output of a code."""

    def __init__(self, **products):
        self.products = products or {
            "potential": product("t", "x", "y"),
            "density": product("t", "x", "species", long_name="number density"),
            "current": product("t", "species", "target"),
            "energy": product("t", units="J"),
            "count": product(),
        }

    def keys(self):
        return tuple(sorted(self.products))

    def evaluate(self, name):
        return self.products[name].rename(name)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize(
    ("dims", "method", "options"),
    [
        (("t",), "timeseries", {}),
        (("t", "species"), "profiles", {"x": "t", "over": "species"}),
        (("t", "x"), "lineout", {"x": "x", "t": -1}),
        (("x",), "lineout", {"x": "x"}),
        (
            ("t", "x", "species"),
            "profiles",
            {"x": "x", "over": "species", "t": -1},
        ),
        (("t", "x", "y"), "slice", {"x": "x", "y": "y", "t": -1}),
        (("t", "x", "y", "z"), "slice", {"x": "x", "y": "y", "t": -1, "z": 2}),
    ],
)
def test_the_default_figure(dims, method, options):
    assert default_figures(product(*dims)) == [(method, options, {})]


def test_named_dimensions_are_curves_or_figures():
    figures = default_figures(product("t", "species", "target"))
    assert [f.selection for f in figures] == [
        {"target": each} for each in ("x_min", "x_max", "wall")
    ]
    assert all(f.options == {"x": "t", "over": "species"} for f in figures)
    maps = default_figures(product("t", "x", "y", "species"))
    assert [f.selection for f in maps] == [{"species": each} for each in SPECIES]


@pytest.mark.parametrize(
    ("dims", "methods"),
    [
        (("t", "x"), ["line_animation"]),
        (("t", "x", "species"), ["line_animation"] * 2),
        (("t", "x", "y"), ["animation"]),
        (("t",), []),
        (("x",), []),
    ],
)
def test_the_movies(dims, methods):
    assert [f.method for f in default_figures(product(*dims), movie=True)] == methods


def test_a_number_has_no_figure():
    assert default_figures(product()) == []
    with pytest.raises(ValueError, match="no figure with no dimension left: 1"):
        RunPlots(Run()).figures("count")


def test_the_table_has_every_product():
    rows = repr(RunPlots(Run())).splitlines()[2:]
    assert [" ".join(row.split()) for row in rows] == [
        "count - V a single value",
        "current t, species, target V time series (3)",
        "density t, x, species V profile, movie",
        "energy t J time series",
        "potential t, x, y V map, movie",
    ]


def test_the_curves_are_the_species():
    lines = RunPlots(Run())("density").fig.axes[0].lines
    assert [line.get_label() for line in lines] == SPECIES
    np.testing.assert_allclose(lines[1].get_ydata(), 1.0 + 4 + np.arange(6) + 1)


@pytest.mark.parametrize(
    ("options", "first"),
    [({"t": 0}, 1.0), ({"t": 1.1e-9}, 2.0), ({"t": -1}, 5.0)],
)
def test_a_time_is_a_position_or_a_value(options, first):
    (line,) = RunPlots(Run())("density", species="e-", **options).fig.axes[0].lines
    assert line.get_ydata()[0] == first


def test_a_place_leaves_a_line_of_a_map():
    (line,) = RunPlots(Run())("potential", y=0.0).fig.axes[0].lines
    assert line.get_ydata().size == X.size


def test_an_axis_is_not_a_place():
    drawn = RunPlots(Run()).figures("potential", x="y", y="x")[""]
    assert drawn.fig.axes[0].get_xlabel().startswith(("$y$", "y"))


def test_titles_say_what_is_shown():
    plots = RunPlots(Run())
    title = plots("density").fig.axes[0].get_title()
    assert title == "number density, t = 4e-09 s"
    drawn = plots("current")
    assert list(drawn) == ["x_min", "x_max", "wall"]
    assert "x_max" in drawn["x_max"].fig.axes[0].get_title()
    assert plots("density", title="mine").fig.axes[0].get_title() == "mine"


def test_a_sentence_is_no_label():
    run = Run(energy_budget=product("t", long_name="what " * 20))
    assert "energy budget" in RunPlots(run)("energy_budget").fig.axes[0].get_ylabel()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"species": "Xe"}, "species has no 'Xe'; it has e-, H 1"),
        ({"t": 9}, "t has 5 entries"),
    ],
)
def test_a_missing_entry_is_named(options, message):
    with pytest.raises(ValueError, match=message):
        RunPlots(Run())("density", **options)


class Known(Run):
    """A code that adds what it alone knows."""

    def plot_overlays(self, array):
        assert "t" in array.coords or "t" in array.dims
        return {"points": {"probe": (0.5, 1.0)}}

    def plot_extras(self):
        return {"matrix": lambda: plt.figure()}


def test_a_code_adds_overlays_and_figures(tmp_path):
    plots = RunPlots(Known())
    assert plots("potential").fig.axes[0].get_legend_handles_labels()[1] == ["probe"]
    assert plots.names()[-1] == "matrix" and "matrix" in plots.table()
    (file,) = plots.save("matrix", tmp_path / "m.png")
    assert (tmp_path / "m.png").stat().st_size and file.endswith("m.png")
    with pytest.raises(ValueError, match="no options"):
        plots("matrix", t=0)


def test_everything_is_saved_and_a_failure_is_skipped(tmp_path):
    lines = []
    files = RunPlots(Run()).save_all(tmp_path / "new", log=lines.append)
    assert sorted(p.name for p in (tmp_path / "new").iterdir()) == [
        "current-wall.png",
        "current-x_max.png",
        "current-x_min.png",
        "density.png",
        "energy.png",
        "potential.png",
    ]
    assert len(files) == 6
    assert [x for x in lines if x.startswith("skipped")] == [
        "skipped count: count has no figure with no dimension left: 1"
    ]


def plot(*arguments):
    opened = []
    status = plot_command(
        arguments, prog="mycode plot", open_run=lambda p: opened.append(p) or Run()
    )
    return status


def test_the_command_lists(capsys):
    assert plot("runs/a") == 0
    text = capsys.readouterr().out
    assert "potential  t, x, y" in text and "mycode plot runs/a --all" in text


def test_the_command_writes_into_the_run(tmp_path, capsys):
    assert plot(str(tmp_path), "energy") == 0
    assert (tmp_path / "figures" / "energy.png").exists()
    assert capsys.readouterr().out == f"wrote {tmp_path}/figures/energy.png\n"
    assert plot(str(tmp_path), "potential", "y=0.5", "-o", str(tmp_path / "a.pdf")) == 0
    assert (tmp_path / "a.pdf").exists()
    assert plot(str(tmp_path), "--all") == 0
    assert (tmp_path / "figures" / "density.png").exists()


def test_the_command_makes_a_movie(tmp_path):
    assert plot(str(tmp_path), "density", "species=e-", "--movie") == 0
    assert (tmp_path / "figures" / "density.gif").exists()


def test_other_figures_are_listed_explained_and_drawn(tmp_path, capsys):
    assert plot("a", "potential", "--list") == 0
    assert "\nslice\n" in capsys.readouterr().out
    assert plot("--about", "slice") == 0
    assert "mycode plot RUN PRODUCT --as slice" in capsys.readouterr().out
    out = str(tmp_path / "b.png")
    options = ["--as", "profiles", "x=x", "over=t", "y=0", "-o", out]
    assert plot("a", "potential", *options) == 0


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["a", "potentil"], "did you mean 'potential'"),
        (["a", "energy", "--movie"], "energy has no movie"),
        (["a", "energy", "t"], "key=value"),
        (["a", "potential", "--as", "slise"], "did you mean 'slice'"),
        (["--about", "slise"], "did you mean 'slice'"),
        (["a", "potential", "nothing=3"], "mycode plot --about slice"),
    ],
)
def test_what_is_wrong_is_one_message(arguments, message, capsys):
    assert plot(*arguments) == 2
    error = capsys.readouterr().err
    assert error.startswith("mycode plot: error: ") and message in error
    assert "plasma-plots" not in error


@pytest.mark.parametrize(
    "arguments",
    [[], ["a", "--movie"], ["a", "b", "--all"], ["a", "b", "--movie", "--as", "c"]],
)
def test_arguments_that_do_not_fit(arguments, capsys):
    with pytest.raises(SystemExit) as stop:
        plot(*arguments)
    assert stop.value.code == 2
