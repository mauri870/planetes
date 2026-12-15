"""Frames and their preparation: reference sets, the noise of a frame, the matched filter."""
import numpy as np
import pytest

from planetes import Frames, farthest, prepare, same_group, time_window
from synthetic import field, gaussian_psf


def test_same_group_marks_the_frames_of_a_group_including_the_frame():
    sets = same_group([0, 1, 0, 1])
    assert sets.tolist() == [[True, False, True, False], [False, True, False, True], [True, False, True, False], [False, True, False, True]]


def test_a_time_window_marks_the_frames_between_near_and_far_on_either_side_and_not_the_frame():
    sets = time_window(np.arange(10.0), 2.0, 3.0)
    assert np.flatnonzero(sets[5]).tolist() == [2, 3, 7, 8]
    assert not sets[0, 0]


def test_a_frame_with_no_reference_frame_is_left_out_of_the_search():
    frames = field(frames=6)
    frames.reference[3] = False
    prepared = prepare(frames)
    assert not prepared.denominator[3].any() and prepared.denominator[2].any()


def test_the_flux_of_a_moving_source_is_numerator_over_denominator_along_its_track():
    flux = 100.0
    frames = field(sources=[(32.0, 32.0, 2.0, 0.0, flux)], stars=(), noise=0.3, side=64, frames=9)
    prepared = prepare(frames)
    middle = 4  # the reference frame (time 4) has the source at its start pixel
    top = prepared.numerator[middle, 32, 32]
    bottom = prepared.denominator[middle, 32, 32]
    assert top / bottom == pytest.approx(flux, rel=0.15)


def test_bright_pixels_of_the_reference_are_left_out_with_the_bright_option():
    frames = field(stars=((20.0, 20.0, 5000.0),), frames=6, side=40)
    kept = prepare(frames, bright=None).denominator[0, 20, 20]
    left_out = prepare(frames, bright=30.0).denominator[0, 20, 20]
    assert kept > 0 and left_out == 0


def test_the_frames_are_checked_against_each_other():
    frames = field(frames=4)
    with pytest.raises(ValueError, match="times"):
        Frames(frames.images, frames.times[:3], frames.psf, frames.reference)
    with pytest.raises(ValueError, match="reference"):
        Frames(frames.images, frames.times, frames.psf, frames.reference[:3, :3])
    with pytest.raises(ValueError, match="odd"):
        Frames(frames.images, frames.times, gaussian_psf(size=8), frames.reference)


def test_pixels_that_are_not_numbers_get_no_weight_and_do_not_turn_the_fit_to_nan():
    """Roman's calibrated images hold NaN where a pixel is flagged. The median of a box that held one was NaN, so the fit of a source found at z of hundreds returned None."""
    from planetes import Trials, fit_peak, peaks, refine, search

    frames = field(sources=[(32.0, 32.0, 2.0, 0.0, 150.0)], seed=61, stars=())
    frames.images[:, 10, 10] = np.nan
    frames.images[3, 40:44, 40:44] = np.nan
    clean = Frames(frames.images, frames.times, frames.psf, frames.reference)
    assert np.isfinite(clean.images).all()
    assert clean.weights[:, 10, 10].max() == 0 and clean.weights[3, 41, 41] == 0 and clean.weights[0, 41, 41] == 1
    trials = Trials.grid(3.0, 0.5, floor=0.5)
    prepared = prepare(clean)
    peak = peaks(search(prepared, trials, device="cpu"), count=1)[0]
    fitted = refine(clean, trials, fit_peak(prepared, peak, trials))
    assert fitted is not None and abs(fitted["flux"] - 150.0) < 25.0


def test_pixels_over_the_clip_are_left_out_of_a_frame_and_two_of_them_do_not_make_a_track():
    """Two single-frame events of 80 sigma, 13 frames apart on a straight line, scored z of hundreds in a window of single calibrated exposures, where a track through both beat every faint source. With `clip` they have no weight."""
    from planetes import Trials, peaks, search

    frames = field(frames=16, seed=70, stars=())
    frames.images[2, 20, 20] += 80.0
    frames.images[11, 44, 38] += 80.0
    trials = Trials.grid(6.0, 1.0, floor=1.0)
    unclipped = peaks(search(prepare(frames), trials, device="cpu"), count=1)[0]["z"]
    clipped_prepared = prepare(frames, clip=30.0)
    assert clipped_prepared.denominator[2, 20, 20] == 0 and clipped_prepared.denominator[2, 40, 40] > 0
    clipped = peaks(search(clipped_prepared, trials, device="cpu"), count=1)[0]["z"]
    assert unclipped > 2 * clipped  # 15.4 against 6.2 on this seed


def test_a_pixel_with_no_weight_in_most_frames_does_not_make_the_reference_zero():
    """A bright star's core was flagged in 23 of 24 exposures of a calibrated image series and not in the 24th. Its masked values were counted as zeros in the median of the reference, so the one unflagged frame had a residual of 124 electrons a second (2,000 sigma) there, and two such pixels on a line made a peak of z 642."""
    frames = field(frames=24, seed=80, stars=())
    frames.images[:, 20, 20] = 100.0  # a constant, bright pixel
    frames.weights[:, 20, 20] = 0.0
    frames.weights[5, 20, 20] = 1.0  # the only frame in which it counts
    prepared = prepare(frames)
    assert abs(prepared.numerator[5, 20, 20]) < 30.0  # about 1,500 before the median left out the frames with no weight


def test_farthest_marks_the_frames_farthest_in_time_and_not_the_frame():
    times = np.arange(10.0)
    sets = farthest(times, 0.4)
    assert sets.sum(axis=1).tolist() == [4] * 10
    assert not sets.diagonal().any()
    for e in range(10):
        away = np.abs(times - times[e])
        assert away[sets[e]].min() >= away[~sets[e] & (np.arange(10) != e)].max()
    assert np.flatnonzero(sets[0]).tolist() == [6, 7, 8, 9]


def test_farthest_takes_at_least_the_minimum_number_of_frames():
    assert farthest(np.arange(5.0), 0.1, minimum=3).sum(axis=1).tolist() == [3] * 5


def test_farthest_of_a_run_shorter_than_the_minimum_never_holds_the_frame_itself():
    for count in (2, 3):
        sets = farthest(np.arange(float(count)), 0.5, minimum=3)
        assert sets.sum(axis=1).tolist() == [count - 1] * count
        assert not sets.diagonal().any()
    with pytest.raises(ValueError, match="two frames"):
        farthest([0.0], 0.5)


def test_a_slow_source_survives_the_farthest_reference_and_loses_flux_to_the_median():
    """At 0.2 pixel a frame a source with a point spread function 2.5 pixels wide is under it for about 12 of 27 frames: the median of every other frame is raised where the source is and subtracts part of it. The farthest frames of a run are not."""
    flux = 25.0
    frames = field(sources=[(32.0, 32.0, 0.2, 0.0, flux)], stars=(), noise=0.5, side=64, frames=27, seed=5)
    middle = 13  # the reference time: the source is at its start pixel
    median = prepare(frames)
    frames.reference = farthest(frames.times, 0.25)
    far = prepare(frames)
    recovered_median = median.numerator[middle, 32, 32] / median.denominator[middle, 32, 32]
    recovered_far = far.numerator[middle, 32, 32] / far.denominator[middle, 32, 32]
    assert recovered_far > 0.6 * flux
    assert recovered_median < 0.45 * flux


def _found_with(flux, **options):
    """The strongest peak of a search of one mover of `flux` over 9 frames in an empty field, and its fitted flux."""
    from planetes import Trials, fit_peak, peaks, refine, search

    frames = field(sources=[(32.0, 32.0, 2.0, 0.0, flux)], stars=(), noise=1.0, side=64, frames=9, seed=3)
    trials = Trials.grid(3.0, 0.5, floor=0.5)
    prepared = prepare(frames, **options)
    peak = peaks(search(prepared, trials, device="cpu"), count=1)[0]
    return prepared, peak, refine(frames, trials, fit_peak(prepared, peak, trials))


def test_a_bright_mover_keeps_its_weight_along_its_track_with_the_bright_option():
    """`bright` reads the reference, which the median of the other frames keeps free of a source that moves 2 pixels a frame, so the mover's own pixels keep their weight and the search is the same."""
    plain, plain_peak, _ = _found_with(3000.0)
    kept, kept_peak, _ = _found_with(3000.0, bright=30.0)
    along_track = [(e, 32, int(round(32 + 2 * (e - 4)))) for e in range(9)]
    assert all(kept.denominator[e, y, x] > 0 for e, y, x in along_track)
    assert kept_peak["z"] == pytest.approx(plain_peak["z"], rel=1e-6)


def test_a_bright_mover_is_still_the_strongest_peak_with_the_clip_option_at_its_core_clipped():
    """With `clip` 30 the core of a mover of flux 3,000 (its peak pixel over 500 sigma) has no weight in any frame. Its wings still make it the strongest peak of the search, at z 35 against 2,329 without `clip`, within 3 pixels, with the flux of the fit within 5 per cent."""
    clipped, peak, fitted = _found_with(3000.0, clip=30.0)
    assert all(clipped.denominator[e, 32, int(round(32 + 2 * (e - 4)))] == 0 for e in range(9))
    assert peak["z"] > 10.0 and abs(peak["x"] - 32) <= 3 and abs(peak["y"] - 32) <= 3
    assert fitted["flux"] == pytest.approx(3000.0, rel=0.05)


@pytest.mark.xfail(strict=True, reason="at flux 30,000 the wings are over clip 30 sigma too, so the strongest peak of the search is 2 to 3 pixels off the source and its fit starts from the wrong place: 4,289 recovered of 30,000 (z 38.3)")
def test_a_very_bright_mover_is_recovered_with_the_clip_option():
    _, _, fitted = _found_with(30000.0, clip=30.0)
    assert fitted["flux"] == pytest.approx(30000.0, rel=0.1)
