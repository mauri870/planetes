"""The fit of a point source and the iterative removal."""
import numpy as np

import planetes
from planetes import Trials, fit_peak, peaks, prepare, refine, remove, search
from synthetic import field, gaussian_psf

TRIALS = Trials.grid(2.0, 0.5, floor=0.5)


def top_source(frames):
    prepared = prepare(frames)
    peak = peaks(search(prepared, TRIALS, device="cpu"), count=1)[0]
    return peak, fit_peak(prepared, peak, TRIALS)


def test_the_fitted_source_has_the_position_motion_and_flux_that_were_planted():
    frames = field(sources=[(30.3, 27.6, 1.4, -0.9, 120.0)], seed=20)
    _, coarse = top_source(frames)
    fitted = refine(frames, TRIALS, coarse)
    np.testing.assert_allclose([fitted["x"], fitted["y"]], [30.3, 27.6], atol=0.15)
    np.testing.assert_allclose([fitted["vx"], fitted["vy"]], [1.4, -0.9], atol=0.05)
    np.testing.assert_allclose(fitted["flux"], 120.0, rtol=0.1)


def test_the_flux_of_a_fit_is_never_negative():
    """Regression: the fit had no bound and, on a static residual beside a bright star, returned a flux of -81,811. A negative hole beside a bright star is not a source: the fit returns None or a flux of zero or more."""
    frames = field(sources=[], stars=((20.0, 20.0, 20000.0),), seed=21)
    psf = gaussian_psf()
    hole = np.zeros((len(frames.times), 2))
    planetes.plant(frames.images, psf, frames.psf_index, -3000.0, (24.0, 21.0), hole)  # a negative static residual: the sign a bad reference leaves
    start = {"x": 24.0, "y": 21.0, "vx": 0.5, "vy": 0.0, "shape": 0}
    fitted = refine(frames, TRIALS, start)
    assert fitted is None or fitted["flux"] >= 0.0


def test_a_fit_that_starts_from_a_negative_flux_returns_none():
    frames = field(sources=[], stars=(), seed=22)
    planetes.plant(frames.images, gaussian_psf(), frames.psf_index, -500.0, (30.0, 30.0), np.zeros((len(frames.times), 2)))
    assert refine(frames, TRIALS, {"x": 30.0, "y": 30.0, "vx": 0.5, "vy": 0.0, "shape": 0}) is None


def test_the_removal_takes_two_sources_in_order_of_brightness_and_then_stops():
    frames = field(sources=[(30.0, 28.0, 1.5, -1.0, 150.0), (14.0, 44.0, -1.0, 1.0, 60.0)], seed=23)
    taken = remove(frames, TRIALS, device="cpu")
    assert len(taken) == 2
    assert (taken[0]["x"], taken[0]["y"]) == (30, 28) and (taken[1]["x"], taken[1]["y"]) == (14, 44)
    assert taken[0]["z"] > taken[1]["z"] > 8
    assert all(t["fitted"] is not None and t["fitted"]["flux"] > 0 for t in taken)


def test_the_removal_leaves_the_frames_it_was_given_unchanged():
    frames = field(sources=[(30.0, 28.0, 1.5, -1.0, 150.0)], seed=24)
    before = frames.images.copy()
    remove(frames, TRIALS, device="cpu")
    assert np.array_equal(before, frames.images)


def test_the_removal_of_an_empty_field_takes_nothing():
    assert remove(field(seed=25, stars=()), TRIALS, device="cpu") == []


def test_the_removal_stops_after_the_number_of_sources_it_is_given():
    frames = field(sources=[(30.0, 28.0, 1.5, -1.0, 150.0), (14.0, 44.0, -1.0, 1.0, 100.0)], seed=26)
    assert len(remove(frames, TRIALS, device="cpu", stop_removals=1)) == 1


def test_the_fit_asks_the_solver_for_a_flux_of_zero_or_more(monkeypatch):
    """A structure check of the bound that keeps the fitted flux physical; the behaviour is in the tests above."""
    import planetes.sources as sources

    seen = {}
    real = sources.least_squares

    def spy(function, start, **keywords):
        seen["bounds"] = keywords["bounds"]
        return real(function, start, **keywords)

    monkeypatch.setattr(sources, "least_squares", spy)
    frames = field(sources=[(30.0, 28.0, 1.5, -1.0, 120.0)], seed=27)
    _, coarse = top_source(frames)
    refine(frames, TRIALS, coarse)
    lower, upper = seen["bounds"]
    assert lower[4] == 0.0 and np.isinf(upper[4])


def test_the_removal_keeps_the_z_map_of_each_search_when_asked():
    frames = field(sources=[(30.0, 28.0, 1.5, -1.0, 150.0)], seed=28)
    kept = remove(frames, TRIALS, device="cpu", keep_maps=True)
    assert kept[0]["z_map"].shape == frames.images.shape[1:]
    assert kept[0]["z_map"][28, 30] == kept[0]["z"]
    assert "z_map" not in remove(frames, TRIALS, device="cpu")[0]


def test_the_removal_stops_when_a_removal_leaves_the_same_peak(monkeypatch):
    """A fitted source that the subtraction cannot reach (here, one that lies off the image) would be found again and again."""
    import planetes.sources as sources

    frames = field(sources=[(30.0, 28.0, 1.5, -1.0, 150.0)], seed=29)
    monkeypatch.setattr(sources, "refine", lambda frames, trials, source: {**source, "x": 500.0, "y": 500.0, "flux": 1.0})
    assert len(remove(frames, TRIALS, device="cpu")) == 1


def test_the_starting_flux_comes_from_the_reference_subtracted_data_not_the_raw_ones():
    """A sky gradient that is negative where a fast source crosses it gave a negative starting flux from the raw data, and the fit returned None for a source that the search had found at z of hundreds (a source crossing 480 pixels of a calibrated image of a space survey). The reference removes the gradient."""
    frames = field(sources=[(32.0, 32.0, 2.0, 0.0, 150.0)], seed=60, stars=())
    gradient = np.linspace(-40.0, 40.0, 64, dtype=np.float32)[None, None, :]
    frames.images += gradient  # a static sky gradient, the same in every frame
    trials = Trials.grid(3.0, 0.5, floor=0.5)
    peak, coarse = top_source(frames)
    fitted = refine(frames, trials, coarse)
    assert fitted is not None
    np.testing.assert_allclose(fitted["flux"], 150.0, rtol=0.15)


def test_a_peak_whose_fit_fails_is_set_aside_and_the_sequence_goes_on(monkeypatch):
    """A fit that returns nothing stopped the whole sequence (a window of calibrated space-survey images, at its first peak). The peak is listed as failed, skipped by the next searches, and the sources after it are found."""
    import planetes.sources as sources

    real = sources.refine
    calls = []

    def first_fails(frames, trials, source, margin=8):
        calls.append(source)
        return None if len(calls) == 1 else real(frames, trials, source, margin)

    monkeypatch.setattr(sources, "refine", first_fails)
    frames = field(sources=[(30.0, 28.0, 1.5, -1.0, 150.0), (14.0, 44.0, -1.0, 1.0, 100.0)], seed=62)
    taken = remove(frames, TRIALS, device="cpu")
    assert "failed" in taken[0] and taken[0]["fitted"] is None
    assert any(t["fitted"] and (t["x"], t["y"]) == (14, 44) for t in taken[1:])


def test_a_fit_that_comes_back_as_nan_is_a_failed_fit(monkeypatch):
    import planetes.sources as sources

    class Solved:
        x = np.array([np.nan, 1.0, 0.0, 0.0, 1.0])

    monkeypatch.setattr(sources, "least_squares", lambda *a, **k: Solved())
    frames = field(sources=[(30.0, 28.0, 1.5, -1.0, 150.0)], seed=63)
    _, coarse = top_source(frames)
    assert refine(frames, TRIALS, coarse) is None


def events_field(seed):
    """Two single-frame events of 80 sigma on one straight track, 9 frames apart, and a real source elsewhere."""
    frames = field(frames=16, sources=[(14.0, 44.0, -1.0, 1.0, 100.0)], seed=seed, stars=())
    frames.images[2, 20, 20] += 80.0
    frames.images[11, 44, 38] += 80.0
    return frames


def test_the_share_of_the_brightest_frame_tells_a_source_from_two_events():
    from planetes import frame_shares

    frames = events_field(64)
    prepared = prepare(frames)
    real = frame_shares(prepared, TRIALS, {"x": 14.0, "y": 44.0, "vx": -1.0, "vy": 1.0, "shape": 0})
    events = frame_shares(prepared, TRIALS, {"x": 20.0 + 24.0 / 2 - 24.0 * (2 - 7.5) / 9, "y": 20.0 + 18.0 / 2 - 18.0 * (2 - 7.5) / 9, "vx": 24.0 / 9, "vy": 18.0 / 9, "shape": 0})
    assert real["share"] < 0.2 and events["share"] > 0.4, (real["share"], events["share"])


def test_a_peak_of_two_events_is_set_aside_as_an_artefact_and_the_real_source_is_taken():
    frames = events_field(64)
    trials = Trials.grid(4.0, 0.5, floor=0.5)
    taken = remove(frames, trials, device="cpu", max_share=0.4, stop_removals=4)
    assert any("artefact" in t for t in taken)
    assert any(t["fitted"] and (t["x"], t["y"]) == (14, 44) for t in taken)
