"""The ParaView script of an AMR dump and the call that opens it."""

import shutil
import subprocess

import pytest

import plasma_plots
from plasma_plots import paraview_view

vtk = pytest.importorskip("vtk")


@pytest.fixture
def files(tmp_path):
    from test_amr_hdf5 import _dump_from_arrays

    run, *_ = _dump_from_arrays()
    plasma_plots.save_amr_vtk(run, tmp_path / "run.vth", flat_level=2, leaves=True)
    return tmp_path / "run.vth"


def test_the_script_shows_the_field_and_the_leaves(files):
    script = plasma_plots.paraview_script(files, field="phi")

    compile(script, "script", "exec")  # valid Python
    assert "run_flat.vti" in script and "run_leaves.vtu" in script
    assert (
        "GetActiveViewOrCreate" in script
    )  # not CreateView: the GUI would not show it
    assert "'phi'" in script and '"Wireframe"' in script


def test_the_script_without_leaves_or_field(files):
    files.with_name("run_leaves.vtu").unlink()
    script = plasma_plots.paraview_script(files)

    assert "run_leaves.vtu" not in script
    assert "CellData.keys()[0]" in script  # the first field, found at run time


def test_a_missing_flat_file_says_how_to_write_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="flat_level"):
        plasma_plots.paraview_script(tmp_path / "run.vth")


def test_open_in_paraview_starts_the_gui_with_the_script(files, monkeypatch):
    started = []
    monkeypatch.setattr(
        subprocess, "Popen", lambda command: started.append(command) or "process"
    )
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")

    assert plasma_plots.open_in_paraview(files, field="phi") == "process"

    script = files.with_name("run_paraview.py")
    assert script.exists()  # kept, so it can be run again
    assert started == [["/usr/bin/paraview", f"--script={script}"]]


def test_open_in_paraview_needs_paraview(files, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)

    with pytest.raises(FileNotFoundError, match="not on the PATH"):
        paraview_view.open_in_paraview(files)


@pytest.mark.skipif(shutil.which("pvbatch") is None, reason="pvbatch is not installed")
def test_the_screenshot_shows_the_field(files, tmp_path):
    image = plasma_plots.open_in_paraview(
        files, field="phi", screenshot=tmp_path / "run.png"
    )

    reader = vtk.vtkPNGReader()
    reader.SetFileName(str(image))
    reader.Update()
    colors = reader.GetOutput().GetPointData().GetScalars()
    values = {
        tuple(colors.GetTuple(i)) for i in range(0, colors.GetNumberOfTuples(), 997)
    }
    assert len(values) > 20  # a colored field, not an empty view
