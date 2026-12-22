"""Ring plots of a 2-D field on a polar grid."""

import matplotlib
import numpy as np
import pytest
import xarray as xr

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

from plasma_plots.plotting import plot_ring  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def ring_data(*, open_theta=False):
    r = np.linspace(0.01, 1.0, 5)
    theta = np.linspace(0.0, 2 * np.pi, 9, endpoint=not open_theta)
    values = np.arange(45, dtype=float).reshape(5, 9)
    return xr.DataArray(
        values,
        dims=("r", "theta"),
        coords={"r": r, "theta": theta},
        name="n",
        attrs={"label": "density", "units": "m^-3"},
    )


def test_plot_ring_draws_an_annulus_and_returns_the_mesh():
    result = plot_ring(ring_data(), inner=0.4)
    assert len(result.artists) == 1
    mesh = result.artists[0]
    assert mesh.get_array().size == 40  # the duplicated endpoint is dropped
    assert result.ax.get_aspect() == 1.0
    assert not result.ax.axison
    assert result.ax.get_title() == "density"
    # the four quadrants surround a hole: no point lies inside inner radius 0.4
    coords = mesh.get_coordinates()
    assert np.isclose(np.hypot(coords[..., 0], coords[..., 1]).min(), 0.4)


def test_ring_accessor_selects_a_time_and_draws_a_disk():
    data = ring_data().expand_dims(t=[0.0, 1.0])
    result = data.plasma.plot.ring(t=-1, inner=0.0)
    assert len(result.artists) == 1
    assert np.hypot(*result.artists[0].get_coordinates().T).min() == pytest.approx(0.0)
    assert data.plasma.data.ring(t=-1).dims == ("r", "theta")


def test_the_open_periodic_seam_is_closed():
    result = plot_ring(ring_data(open_theta=True))
    # nine angles leave out the seam: nine cells cover the full period
    assert result.artists[0].get_array().size == 45


def test_ring_checks_its_inputs():
    data = ring_data()
    with pytest.raises(ValueError, match="two-dimensional"):
        plot_ring(data.expand_dims(t=[0.0, 1.0]))
    with pytest.raises(ValueError, match="inner"):
        plot_ring(data, inner=1.0)
    with pytest.raises(ValueError, match="coordinate"):
        plot_ring(data.drop_vars("r"))
    with pytest.raises(ValueError, match="increasing"):
        plot_ring(data.isel(theta=slice(None, None, -1)))
    with pytest.raises(ValueError, match="period"):
        plot_ring(data, period=0.0)
    with pytest.raises(ValueError, match="radial and azimuthal"):
        data.plasma.plot.ring(radial="r")
    assert data.plasma.plot.ring(radial="r", azimuthal="theta", levels=3).artists
    assert data.plasma.plot.ring(
        radial="r", azimuthal="theta", fill=False, levels=[1.0]
    ).artists


def test_ring_animation_updates_frames_and_keeps_the_mesh():
    from plasma_plots.plotting import animate_ring

    data = ring_data(open_theta=True).expand_dims(t=[0.0, 1.0, 2.0])
    anim = animate_ring(data, inner=0.0, interval=10)
    assert anim._plasma_sweep[0] == "t"
    assert anim._plasma_sweep[1] == [0.0, 1.0, 2.0]
    # the mesh is updated, not recreated
    artist = anim._func(1)[0]
    assert artist is not None
    assert anim._func(2)[0] is artist
    assert data.plasma.plot.ring_animation(
        inner=0.4, step=2, max_frames=2
    )._plasma_sweep[1] == [0.0, 2.0]


def test_ring_animation_checks_its_inputs():
    data = ring_data().expand_dims(t=[0.0, 1.0])
    with pytest.raises(ValueError, match="two dimensions"):
        data.expand_dims(d=[0, 1]).plasma.plot.ring_animation()
    with pytest.raises(ValueError, match="sweep"):
        ring_data().plasma.plot.ring_animation()
    with pytest.raises(ValueError, match="step"):
        data.plasma.plot.ring_animation(step=0)
