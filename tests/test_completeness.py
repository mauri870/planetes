"""The completeness helper: recovery of planted sources against flux and rate."""
import numpy as np
import pytest

from planetes import Trials, completeness
from planetes.completeness import Completeness
from synthetic import field

TRIALS = Trials.grid(2.0, 0.5, floor=0.5)


def quiet(seed=0):
    return field(stars=(), seed=seed)


def table(fluxes, planted, recovered):
    fluxes = np.asarray(fluxes, float)
    return Completeness(fluxes, np.array([1.0]), np.array(planted).reshape(-1, 1), np.array(recovered).reshape(-1, 1), floor=8.0)


def test_a_bright_source_is_recovered_every_time_and_no_source_is_recovered_on_a_quiet_field():
    result = completeness(quiet(), TRIALS, fluxes=[60.0], speeds=[1.0], floor=8.0, count=6, per_run=3, seed=1, device="cpu")
    assert result.fluxes.tolist() == [0.0, 60.0]
    assert result.planted.tolist() == [[6], [6]]
    assert result.recovered.tolist() == [[0], [6]]


def test_recovery_does_not_fall_as_the_flux_rises():
    result = completeness(quiet(2), TRIALS, fluxes=[5.0, 25.0, 60.0], speeds=[1.0], floor=8.0, count=8, per_run=4, seed=2, device="cpu")
    assert (np.diff(result.recovery[:, 0]) >= 0).all(), result.recovery


def test_the_zero_flux_row_is_always_present_and_the_fluxes_are_sorted():
    result = completeness(quiet(), TRIALS, fluxes=[30.0, 10.0, 0.0], speeds=[1.0], floor=8.0, count=2, per_run=2, seed=3, device="cpu")
    assert result.fluxes.tolist() == [0.0, 10.0, 30.0]


def test_the_frames_given_are_not_changed():
    frames = quiet()
    before = frames.images.copy()
    completeness(frames, TRIALS, fluxes=[60.0], speeds=[1.0], floor=8.0, count=3, per_run=3, seed=4, device="cpu")
    np.testing.assert_array_equal(frames.images, before)


def test_the_same_seed_gives_the_same_table():
    a, b = (completeness(quiet(5), TRIALS, fluxes=[8.0, 20.0], speeds=[0.5, 1.5], floor=6.0, count=4, per_run=2, seed=7, device="cpu") for _ in range(2))
    np.testing.assert_array_equal(a.recovered, b.recovered)
    np.testing.assert_array_equal(a.planted, b.planted)


def test_the_floor_has_no_default():
    with pytest.raises(TypeError):
        completeness(quiet(), TRIALS, fluxes=[60.0], speeds=[1.0], count=2, device="cpu")


def test_a_track_longer_than_the_image_is_refused_and_not_planted_off_the_image():
    with pytest.raises(ValueError, match="track"):
        completeness(quiet(), TRIALS, fluxes=[60.0], speeds=[40.0], floor=8.0, count=2, device="cpu")


def test_a_grid_with_one_motion_is_refused_because_the_tolerance_is_in_grid_steps():
    with pytest.raises(ValueError, match="step"):
        completeness(quiet(), Trials(np.array([[1.0, 0.0]])), fluxes=[60.0], speeds=[1.0], floor=8.0, count=2, device="cpu")


def test_the_table_against_magnitude_skips_the_zero_flux_row():
    result = table([0.0, 10.0, 100.0], [10, 10, 10], [1, 4, 10])
    magnitude, recovery = result.magnitudes(zero_point=25.0)
    np.testing.assert_allclose(magnitude, [22.5, 20.0])
    np.testing.assert_allclose(recovery[:, 0], [0.4, 1.0])


def test_the_depth_is_interpolated_in_log_flux_and_is_nan_where_recovery_never_reaches_the_level():
    result = table([0.0, 10.0, 100.0, 1000.0], [10] * 4, [0, 1, 3, 10])
    np.testing.assert_allclose(result.depth(0.5), [10 ** (2 + 0.2 / 0.7)])
    assert np.isnan(table([0.0, 10.0, 100.0], [10] * 3, [0, 1, 2]).depth(0.5)).all()
    assert table([0.0, 10.0, 100.0], [10] * 3, [0, 8, 10]).depth(0.5)[0] == 10.0
