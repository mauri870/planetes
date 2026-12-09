"""The search: a planted mover is the highest peak with its motion and shape, coverage counts frames, and a bright mover is found as often as a faint one."""
import numpy as np
import pytest

from planetes import Trials, peaks, prepare, search
from synthetic import field


def run(frames, trials, bright=None):
    return search(prepare(frames, bright), trials, device="cpu")


def test_a_planted_mover_is_the_highest_peak_at_its_start_pixel_and_motion():
    frames = field(sources=[(30.0, 28.0, 1.5, -1.0, 25.0)], seed=1)
    trials = Trials.grid(2.0, 0.5, floor=0.5)
    top = peaks(run(frames, trials), count=1)[0]
    assert (top["x"], top["y"]) == (30, 28)
    assert (top["vx"], top["vy"]) == (1.5, -1.0)
    assert top["z"] > 8


def test_the_peaks_are_apart_and_ordered_by_z():
    frames = field(sources=[(30.0, 28.0, 1.5, -1.0, 25.0), (12.0, 45.0, -1.0, 1.0, 25.0)], seed=2)
    found = peaks(run(frames, Trials.grid(2.0, 0.5, floor=0.5)), apart=5, count=2)
    assert len(found) == 2 and found[0]["z"] >= found[1]["z"]
    assert np.hypot(found[0]["x"] - found[1]["x"], found[0]["y"] - found[1]["y"]) > 5


def test_a_curved_shape_is_found_by_its_index_when_the_straight_line_cannot_follow_it():
    frames_count = 16
    t = np.arange(frames_count) - (frames_count - 1) / 2
    shapes = np.stack([np.zeros((frames_count, 2)), np.stack([3.0 * np.sin(t / 2.5), 3.0 * np.cos(t / 2.5) - 3.0], axis=1)])
    frames = field(sources=[(30.0, 30.0, 1.0, 0.0, 40.0, 1)], seed=3, shape_offsets=shapes)
    trials = Trials.grid(2.0, 0.5, floor=0.0, shape_offsets=shapes)
    top = peaks(run(frames, trials), count=1)[0]
    assert top["shape"] == 1
    assert (top["x"], top["y"]) == (30, 30)


def test_a_track_with_data_in_under_half_of_the_frames_is_not_scored():
    frames = field(frames=8, seed=4)
    frames.weights[:5] = 0.0  # frames 0 to 4 have no data anywhere: only 3 of 8 frames can cover any track
    result = run(frames, Trials.grid(1.0, 1.0, floor=0.0))
    assert not np.isfinite(result.z).any()


def test_a_track_is_scored_while_half_of_the_frames_have_data_on_it_and_not_after():
    frames = field(frames=16, seed=5, stars=())
    slow = run(frames, Trials([[3.0, 0.0]])).z  # a start pixel at the middle stays on the image in all 16 frames
    fast = run(frames, Trials([[10.0, 0.0]])).z  # 10 pixels a frame: a start pixel at the middle is on the image in 6 frames of 16
    assert np.isfinite(slow[32, 32]) and not np.isfinite(fast[32, 32])


@pytest.mark.parametrize("seed", [10, 11, 12, 13, 14, 15])
def test_a_bright_mover_is_found_as_often_as_a_faint_one(seed):
    """Regression: a rule that dropped the tracks of bright sources. Each seed puts a faint and a very bright mover on a field."""
    trials = Trials.grid(2.0, 0.5, floor=0.5)
    faint = peaks(run(field(sources=[(32.0, 20.0, 1.5, 0.5, 30.0)], seed=seed), trials), count=1)[0]
    bright = peaks(run(field(sources=[(32.0, 20.0, 1.5, 0.5, 30000.0)], seed=seed), trials), count=1)[0]
    assert (bright["x"], bright["y"]) == (32, 20) and (faint["x"], faint["y"]) == (32, 20)
    assert bright["z"] >= faint["z"]


def test_the_weight_along_a_bright_movers_path_is_the_weight_along_a_faint_ones():
    """Regression, its cause: the noise of a pixel was estimated from its own residuals over time, so a bright mover raised the noise along its path and its weight fell from 0.88 of a typical pixel's to 0.46. The noise here is one value for each frame."""
    faint = prepare(field(sources=[(32.0, 20.0, 1.5, 0.5, 30.0)], seed=40))
    bright = prepare(field(sources=[(32.0, 20.0, 1.5, 0.5, 30000.0)], seed=40))
    t = np.arange(16) - 7.5
    for e in range(16):
        x, y = int(round(32 + 1.5 * t[e])), int(round(20 + 0.5 * t[e]))
        assert bright.denominator[e, y, x] == pytest.approx(faint.denominator[e, y, x], rel=0.1)  # the old rule took half


def test_the_margin_of_the_maps_does_not_change_the_result_for_tracks_that_leave_the_image():
    """Tracks of 10 pixels a frame leave a 64 pixel image within a few frames; the margin of zeros that they read after that is memory, not part of the answer."""
    frames = field(sources=[(32.0, 32.0, 6.0, -2.0, 150.0)], seed=50)
    trials = Trials.grid(8.0, 2.0, floor=1.0)
    prepared = prepare(frames)
    small = search(prepared, trials, device="cpu")
    large = search(prepared, trials, device="cpu", pad=int(np.ceil(trials.reach(prepared.times, prepared.reference_time))) + 2)
    assert np.array_equal(small.z, large.z) and np.array_equal(small.trial, large.trial)


def test_a_margin_under_two_pixels_is_refused():
    with pytest.raises(ValueError, match="pad"):
        search(prepare(field(frames=4)), Trials([[1.0, 0.0]]), device="cpu", pad=1)
