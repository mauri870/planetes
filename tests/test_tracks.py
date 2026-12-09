"""Tracks: the displacement of a source in each frame, and the grid of motions."""
import numpy as np
import pytest

from planetes import Trials


def test_a_straight_track_is_motion_times_the_time_from_the_reference():
    trials = Trials([[1.0, -2.0]])
    offsets = trials.offsets(np.array([0.0, 1.0, 4.0]), 1.0)
    assert offsets.shape == (1, 3, 2)
    assert np.allclose(offsets[0], [[-1.0, 2.0], [0.0, 0.0], [3.0, -6.0]])


def test_a_shape_is_added_to_the_straight_line_of_the_tracks_that_name_it():
    shapes = np.array([[[0.0, 0.0]] * 3, [[0.5, 0.25]] * 3])
    trials = Trials([[0.0, 0.0], [0.0, 0.0]], shape=[0, 1], shape_offsets=shapes)
    offsets = trials.offsets(np.arange(3.0), 1.0)
    assert np.allclose(offsets[0], 0.0) and np.allclose(offsets[1], [[0.5, 0.25]] * 3)


def test_the_grid_holds_the_motions_between_the_floor_and_the_limit_for_each_shape():
    shapes = np.zeros((3, 5, 2))
    trials = Trials.grid(2.0, 1.0, floor=1.0, shape_offsets=shapes)
    speeds = np.hypot(*trials.motion.T)
    assert speeds.min() >= 1.0 - 1e-9 and speeds.max() <= 2.0 + 1e-9
    assert len(trials) == 3 * 12  # the 5 x 5 grid has 12 points with 1 <= |v| <= 2 (4 at 1, 4 at sqrt 2, 4 at 2)
    assert sorted(set(trials.shape)) == [0, 1, 2]


def test_a_shape_index_without_shapes_is_refused():
    with pytest.raises(ValueError, match="shape_offsets"):
        Trials([[0.0, 0.0]], shape=[1])


def test_a_shape_index_beyond_the_shapes_is_refused():
    with pytest.raises(ValueError, match="shape indices"):
        Trials([[0.0, 0.0]], shape=[2], shape_offsets=np.zeros((2, 3, 2)))


def test_the_reach_bounds_the_displacement_of_every_track():
    trials = Trials.grid(3.0, 1.0, shape_offsets=np.full((1, 2, 2), 0.5))
    times = np.array([0.0, 10.0])
    reach = trials.reach(times, 5.0)
    assert reach >= np.abs(trials.offsets(times, 5.0)).max()


def test_a_path_off_the_grid_is_the_line_of_its_motion_plus_its_shape():
    shapes = np.array([[[0.0, 0.0]] * 3, [[0.5, 0.25]] * 3])
    trials = Trials([[0.0, 0.0]], shape_offsets=shapes)
    path = trials.path(2.0, -1.0, 1, np.array([0.0, 1.0, 2.0]), 1.0)
    assert np.allclose(path, [[-1.5, 1.25], [0.5, 0.25], [2.5, -0.75]])
