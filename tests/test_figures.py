"""docs/make_figures.py draws the animation of a search; the test runs it on a small synthetic search and is skipped where matplotlib or Pillow is not installed."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("PIL")

import planetes  # noqa: E402
from synthetic import field  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "docs" / "make_figures.py"


def load():
    spec = importlib.util.spec_from_file_location("make_figures", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_animation_has_three_panels_one_palette_and_holds_its_last_image(tmp_path):
    from PIL import Image

    module = load()
    module.HERE = tmp_path
    frames = field(sources=[(32.0, 32.0, 1.5, -1.0, 150.0)], seed=100, frames=12, side=64)
    trials = planetes.Trials.grid(2.0, 0.5, floor=0.5)
    taken = planetes.remove(frames, trials, device="cpu", keep_maps=True, stop_removals=1)
    found = {"frames": frames, "trials": trials, "taken": taken, "bright": None}
    final, valid, first, shape = module.render(found, taken[0]["fitted"], "synthetic", (32.0, 32.0), "z map", 21.0, 300.0, "5 arcmin")
    assert (tmp_path / "synthetic.gif").exists()
    assert shape[1] == 1050 and shape[0] == 360
    assert final > 10 and valid == 12 and first == 0
    image = Image.open(tmp_path / "synthetic.gif")
    assert image.n_frames == 12
    durations = []
    for k in range(image.n_frames):
        image.seek(k)
        durations.append(image.info["duration"])
    assert durations[:-1] == [120] * 11 and durations[-1] == 2120


def test_the_first_panel_is_one_fixed_square_window_that_holds_the_whole_track():
    module = load()
    frames = field(sources=[(32.0, 32.0, 1.5, -1.0, 150.0)], seed=100, frames=12, side=64)
    trials = planetes.Trials.grid(2.0, 0.5, floor=0.5)
    taken = planetes.remove(frames, trials, device="cpu", keep_maps=True, stop_removals=1)
    found = {"frames": frames, "trials": trials, "taken": taken, "bright": None}
    sky, corner, xs, ys = module.sky_frames(found, taken[0]["fitted"], margin=6)
    assert sky.shape[0] == 12 and sky.shape[1] == sky.shape[2] and sky.shape[1] <= 64
    assert xs.min() >= 6 - 1e-9 or corner[0] == 0
    assert (xs >= 0).all() and (xs <= sky.shape[2] - 1).all() and (ys >= 0).all() and (ys <= sky.shape[1] - 1).all()
    assert abs((xs[-1] - xs[0]) / (frames.times[-1] - frames.times[0])) > 0.1  # the target moves across the window, which does not
