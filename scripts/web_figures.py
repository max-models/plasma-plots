"""Save the docs' interactive charts with the pictures shown until they have loaded."""

from __future__ import annotations

import atexit
from pathlib import Path

from plasma_plots.plotting import save_figure

PLOTLY_OUT = Path(__file__).resolve().parents[1] / "docs" / "public" / "plotly"

_browser_started = False


def _start_browser():
    """One browser for all pictures of a script: starting it for each takes ten times as long."""
    global _browser_started
    if _browser_started:
        return
    import kaleido

    kaleido.start_sync_server()
    atexit.register(kaleido.stop_sync_server)
    _browser_started = True


def save_web_figure(result, name):
    """A web figure for the theme's <PlotlyFigure>, ``public/plotly/<name>.plotly.json``, and its
    posters for light and dark mode, ``<name>.png`` and ``<name>.dark.png`` (kaleido)."""
    PLOTLY_OUT.mkdir(parents=True, exist_ok=True)
    print(f"wrote {result.save(PLOTLY_OUT / f'{name}.plotly.json')}")
    try:
        _start_browser()
        posters = save_figure(
            result, PLOTLY_OUT / name, formats=(), posters=True
        )
    except Exception as error:
        # no kaleido or no browser for it: fine for a local preview; for the site the docs
        # workflow checks that every poster exists
        print(f"skipped the posters of {name}: {error}")
        return
    for poster in posters:
        print(f"wrote {poster}")
