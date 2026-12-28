"""plasma_plots.Movie: frames of a refined mesh or of xarray data, played and drawn."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import xarray as xr

import plasma_plots

BOXES = [[0.0, 0.0, 2.0, 1.0], [0.5, 0.25, 1.0, 0.75]]


class Mesh:
    """What a Movie needs of patchwork's AMRHierarchy: a patch that drifts along x."""

    def __init__(self, time):
        self.time = time

    def to_xarray(self, *, level, fields, composite):
        assert composite
        x = (np.arange(8 * 2**level) + 0.5) / (4 * 2**level)
        y = (np.arange(4 * 2**level) + 0.5) / (4 * 2**level)
        density = np.exp(-((x[:, None] - self.time) ** 2) - y**2)
        data = {"density": (("x", "y"), density), "light": (("x", "y"), density / 2)}
        return xr.Dataset(data, coords={"x": x, "y": y})[fields or list(data)]

    def corners(self):
        return np.array(BOXES) + [[0.0] * 4, [self.time, 0.0, self.time, 0.0]]


def movie_of(*fields, **options):
    movie = plasma_plots.Movie(*fields, **options)
    for time in (0.0, 0.5, 1.0):
        movie.add(time, Mesh(time))
    return movie


def test_a_movie_keeps_the_fields_and_the_patches():
    movie = movie_of("density", level=1)
    assert len(movie) == 3 and repr(movie) == "Movie(density: 3 frames)"
    data = movie.dataset()
    assert list(data.data_vars) == ["density"]
    assert dict(data.sizes) == {"t": 3, "x": 16, "y": 8}
    assert data.t.values.tolist() == [0.0, 0.5, 1.0]
    assert movie.patches[1][1].tolist() == [1.0, 0.25, 1.5, 0.75]
    assert set(movie_of(level=0).dataset().data_vars) == {"density", "light"}


def test_the_animation_outlines_the_patches_of_each_frame():
    pytest.importorskip("plotly")
    movie = movie_of("density", level=1)
    figure = movie.play(title="Density", backend="plotly").fig
    assert len(figure.frames) == 3
    assert figure.layout.xaxis.title.text == "x"
    assert figure.layout.yaxis.scaleanchor == "x"
    (outlines,) = [trace for trace in figure.data if trace.name == "patches"]
    assert np.nanmax(outlines.x) == 2.0
    moved = [np.asarray(frame.data[-1].x, dtype=float) for frame in figure.frames]
    assert not np.array_equal(moved[0], moved[1], equal_nan=True)


def test_the_overlays_replace_or_leave_out_the_patches():
    pytest.importorskip("plotly")
    movie = movie_of("density", level=1)

    def names(**overlays):
        figure = movie.play(overlays=overlays, backend="plotly").fig
        return [trace.name for trace in figure.data if trace.type == "scatter"]

    assert names(cells=[patches[1:] for patches in movie.patches]) == ["patches"]
    assert names(cells=movie.patches, cell_label="blocks") == ["blocks"]
    assert names(cells=None) == []


def test_several_fields_need_a_name_or_an_array():
    movie = movie_of("density", "light", level=1)
    with pytest.raises(ValueError, match="name one of the fields"):
        movie.play()
    data = movie.dataset()
    for shown in ("light", data.light / data.density):
        assert movie.play(shown) is not None


def test_a_picture_is_the_field_without_its_axes():
    import io

    import matplotlib.pyplot as plt

    movie = movie_of("density", level=1)
    before = plt.get_fignums()
    look = {"cmap": "gray", "vmin": 0, "vmax": 1, "overlays": {"cells": None}}
    first, last = [
        plt.imread(io.BytesIO(movie.picture(number=n, **look).data)) for n in (0, -1)
    ]
    assert plt.get_fignums() == before
    height, width = first.shape[:2]
    assert width / height == pytest.approx(2, rel=0.02)  # no margin around the axes
    # the density is largest at y = 0, first on the left, then at x = 1
    row = height - 10
    inside = slice(5, -5)
    assert np.argmax(first[row, inside, 0]) < 0.1 * width
    assert np.argmax(last[row, inside, 0]) == pytest.approx(width / 2, abs=0.1 * width)


def test_a_movie_of_xarray_data_has_no_patches():
    movie = plasma_plots.Movie("light")
    data = Mesh(0.0).to_xarray(level=0, fields=None, composite=True)
    movie.add(0, data)
    data["light"] += 1  # the simulation goes on in the same arrays
    movie.add(1, data)
    assert movie.patches == []
    light = movie.dataset().light
    assert np.allclose(light[1] - light[0], 1)
    assert movie.play() is not None
    named = plasma_plots.Movie()
    named.add(0, data.light)
    assert list(named.dataset().data_vars) == ["light"]


def test_wrong_movies_are_refused():
    with pytest.raises(ValueError, match="no frames"):
        plasma_plots.Movie("density", level=1).dataset()
    with pytest.raises(ValueError, match="needs a level"):
        plasma_plots.Movie("density").add(0, Mesh(0))
    movie = movie_of("density", level=0)
    with pytest.raises(ValueError, match="not of both"):
        movie.add(2, movie.frames[0])
    plain = plasma_plots.Movie(level=0)
    plain.add(0, movie.frames[0])
    with pytest.raises(ValueError, match="not of both"):
        plain.add(1, Mesh(1))
