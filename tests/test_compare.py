"""compare_track: the whole fitted track against a reference, not the start pixel alone."""
import numpy as np

from planetes import Trials, compare_track

TIMES = np.linspace(0.0, 10.0, 21)
REFERENCE_TIME = TIMES.mean()
CURVE = 2.0 * (1.0 - 4.0 * ((TIMES - REFERENCE_TIME) / 10.0) ** 2)  # 2 pixels at the reference time, 0 at the ends
SHAPES = np.stack([np.zeros((len(TIMES), 2)), np.stack([CURVE, np.zeros_like(CURVE)], axis=1)])
TRIALS = Trials([[0.0, 0.0]], shape_offsets=SHAPES)


def reference(start, vx, vy, shape):
    return np.array(start) + TRIALS.path(vx, vy, shape, TIMES, REFERENCE_TIME)


def test_a_source_on_the_reference_track_has_no_offset_in_any_measure():
    track = reference((30.0, 40.0), 1.0, -0.5, 1)
    found = compare_track({"x": 30.0, "y": 40.0, "vx": 1.0, "vy": -0.5, "shape": 1}, TRIALS, TIMES, REFERENCE_TIME, track, rate=(1.0, -0.5))
    assert max(found["rms"], found["maximum"], found["rate"]) < 1e-9


def test_the_start_pixel_alone_is_over_a_pixel_away_where_the_whole_track_agrees():
    """The reference is the straight line plus a shape that is 2 pixels at the reference time: its position there is 2 pixels from the start pixel, and the fitted track, which has the same shape, follows it exactly."""
    track = reference((30.0, 40.0), 1.0, -0.5, 1)
    found = compare_track({"x": 30.0, "y": 40.0, "vx": 1.0, "vy": -0.5, "shape": 1}, TRIALS, TIMES, REFERENCE_TIME, track)
    assert found["start"] > 1.9
    assert found["rms"] < 1.0


def test_a_neighbouring_shape_gives_an_rms_under_the_tolerance_and_a_maximum_over_it():
    """The blind spot of a comparison of the start pixel alone: a distance step away, the track differs by a pixel or so at its ends and agrees in the middle."""
    track = reference((30.0, 40.0), 1.0, -0.5, 1)
    found = compare_track({"x": 30.0, "y": 40.0, "vx": 1.0, "vy": -0.5, "shape": 0}, TRIALS, TIMES, REFERENCE_TIME, track)
    assert 0.5 < found["rms"] < 1.5 and found["maximum"] > found["rms"]


def test_a_track_three_pixels_off_is_reported_as_over_a_pixel_in_every_measure():
    track = reference((33.0, 40.0), 1.0, -0.5, 1)
    found = compare_track({"x": 30.0, "y": 40.0, "vx": 1.0, "vy": -0.5, "shape": 1}, TRIALS, TIMES, REFERENCE_TIME, track, rate=(1.0, -0.5))
    assert found["rms"] > 2.9 and found["start"] > 2.9 and found["rate"] < 1e-9


def test_the_rate_is_the_distance_of_the_fitted_motion_from_the_reference_rate():
    track = reference((30.0, 40.0), 1.0, -0.5, 0)
    found = compare_track({"x": 30.0, "y": 40.0, "vx": 1.03, "vy": -0.46, "shape": 0}, TRIALS, TIMES, REFERENCE_TIME, track, rate=(1.0, -0.5))
    assert abs(found["rate"] - 0.05) < 1e-9
