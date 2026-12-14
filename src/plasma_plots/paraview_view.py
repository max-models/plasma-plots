"""Open the VTK files of an AMR dump in ParaView, with the view already set up.

ParaView's defaults suit an AMR file badly: it draws the ``.vth`` with its AMR-specific display,
and a script that builds its own view with ``CreateView`` draws into a view the GUI never shows.
:func:`open_in_paraview` writes a short ``pvpython`` script next to the data and starts ParaView
with it: the field as a colored surface (from the flat ``.vti``), the leaves as a wireframe over
it (from the ``.vtu``), a camera looking down ``z`` and a color bar. The script is kept, so it can
be edited and run again with ``paraview --script=<file>``.

Examples
--------
>>> files = plasma_plots.save_amr_vtk(
...     run, "run.vth", flat_level=4, leaves=True
... )
>>> plasma_plots.open_in_paraview("run.vth", field="phi")
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

_TEMPLATE = '''\
"""Show {stem} in ParaView (written by plasma_plots.open_in_paraview)."""

import os
from pathlib import Path

from paraview.simple import (
    ColorBy,
    GetActiveViewOrCreate,
    GetColorTransferFunction,
    OpenDataFile,
    Render,
    SaveScreenshot,
    Show,
)

here = Path({here!r})
# GetActiveViewOrCreate: CreateView would make a view the GUI does not show
view = GetActiveViewOrCreate("RenderView")
view.OrientationAxesVisibility = 1

flat = OpenDataFile(str(here / {flat!r}))
field = {field!r} or flat.CellData.keys()[0]
surface = Show(flat, view)
surface.SetRepresentationType("Surface")
ColorBy(surface, ("CELLS", field))
GetColorTransferFunction(field)
surface.RescaleTransferFunctionToDataRange(True, False)
surface.SetScalarBarVisibility(view, True)
flat.UpdatePipeline()  # load the data now, or ResetCamera frames empty bounds
{leaves}
view.CameraPosition = [0.0, 0.0, 1.0]
view.CameraFocalPoint = [0.0, 0.0, 0.0]
view.CameraViewUp = [0.0, 1.0, 0.0]
view.CameraParallelProjection = 1
view.ResetCamera()  # last: showing a source re-frames the camera
Render(view)
if os.environ.get("PLASMA_PLOTS_SCREENSHOT"):
    SaveScreenshot(os.environ["PLASMA_PLOTS_SCREENSHOT"], view, ImageResolution=[1200, 1000])
'''

_LEAVES = """
leaves = OpenDataFile(str(here / {leaves!r}))
grid = Show(leaves, view)
grid.SetRepresentationType("Wireframe")
grid.ColorArrayName = ["POINTS", ""]
grid.AmbientColor = grid.DiffuseColor = [0.1, 0.1, 0.1]
grid.Opacity = 0.6
"""


def _siblings(path: Path) -> tuple[Path, Path | None]:
    stem = path.with_suffix("")
    flat = stem.with_name(f"{stem.name}_flat.vti")
    if not flat.exists():
        raise FileNotFoundError(
            f"{flat} is missing: write it with save_amr_vtk(dump, path, flat_level=...)"
        )
    leaves = stem.with_name(f"{stem.name}_leaves.vtu")
    return flat, leaves if leaves.exists() else None


def paraview_script(path: str | Path, field: str | None = None) -> str:
    """The ParaView script that shows a dump's files.

    Parameters
    ----------
    path : str or pathlib.Path
        The ``.vth`` written by :func:`~plasma_plots.save_amr_vtk`; the script reads the
        ``<stem>_flat.vti`` and, if there, the ``<stem>_leaves.vtu`` next to it.
    field : str, optional
        The field to color by. Default: the first one in the file.

    Returns
    -------
    str
        The script. Run with ``PLASMA_PLOTS_SCREENSHOT=<png>`` set it also writes that image.

    Raises
    ------
    FileNotFoundError
        If the flat ``.vti`` is missing.

    Examples
    --------
    >>> print(plasma_plots.paraview_script("run.vth", field="phi"))
    """
    path = Path(path).resolve()
    flat, leaves = _siblings(path)
    return _TEMPLATE.format(
        stem=path.stem,
        here=str(path.parent),
        flat=flat.name,
        field=field,
        leaves=_LEAVES.format(leaves=leaves.name) if leaves else "",
    )


def open_in_paraview(
    path: str | Path,
    field: str | None = None,
    *,
    screenshot: str | Path | None = None,
    executable: str | None = None,
):
    """Write the view script next to the files and open it in ParaView.

    Parameters
    ----------
    path : str or pathlib.Path
        The ``.vth`` written by :func:`~plasma_plots.save_amr_vtk` (with ``flat_level`` and,
        for the mesh, ``leaves=True``).
    field : str, optional
        The field to color by. Default: the first one in the file.
    screenshot : str or pathlib.Path, optional
        Render this image offscreen with ``pvbatch`` and wait for it, instead of opening the
        GUI. Default: open the GUI.
    executable : str, optional
        The ParaView program (``paraview``, or ``pvbatch`` with ``screenshot``). Default: found
        on the ``PATH``.

    Returns
    -------
    pathlib.Path or subprocess.Popen
        The screenshot's path, or the running GUI process (not waited for).

    Raises
    ------
    FileNotFoundError
        If ParaView is not installed or the flat ``.vti`` is missing.
    RuntimeError
        If ``pvbatch`` fails or writes no image.

    Examples
    --------
    >>> plasma_plots.open_in_paraview("run.vth", field="phi")
    >>> plasma_plots.open_in_paraview("run.vth", field="phi", screenshot="run.png")
    """
    path = Path(path).resolve()
    script = path.with_name(f"{path.stem}_paraview.py")
    script.write_text(paraview_script(path, field))
    program = executable or shutil.which("pvbatch" if screenshot else "paraview")
    if program is None:
        raise FileNotFoundError(
            f"{'pvbatch' if screenshot else 'paraview'} is not on the PATH; the script is {script}"
        )
    if screenshot is None:
        return subprocess.Popen([program, f"--script={script}"])
    image = Path(screenshot).resolve()
    env = {**os.environ, "PLASMA_PLOTS_SCREENSHOT": str(image)}
    done = subprocess.run(
        [program, str(script)], env=env, capture_output=True, text=True
    )
    if done.returncode != 0 or not image.exists():
        raise RuntimeError(f"pvbatch failed:\n{done.stderr[-2000:]}")
    return image
