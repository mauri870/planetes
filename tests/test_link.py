"""Linking: a source seen in several sets is one source, peaks that disagree in position or motion are not, and the shifted null removes the coincidence."""
import numpy as np

from planetes import link, radius, shifted_counts

FLOOR, RATE, TOLERANCE = 2.0, 0.5, 0.6


def peak(x, y, vx, vy, z):
    return {"x": x, "y": y, "vx": vx, "vy": vy, "z": z}


def source(x, y, vx, vy, times, z=10.0):
    """The peak of a source that moves straight at (vx, vy) in each set, its position at the set's time."""
    return [peak(x + vx * (t - times[0]), y + vy * (t - times[0]), vx, vy, z) for t in times]


def sets_from(tracks, times):
    return [{"time": t, "peaks": [track[i] for track in tracks]} for i, t in enumerate(times)]


def test_a_source_in_three_sets_is_linked_with_its_three_peaks():
    times = [0.0, 2.0, 5.0]
    found = link(sets_from([source(100.0, 100.0, 1.0, -0.5, times)], times), FLOOR, RATE, TOLERANCE)
    assert len(found) == 1 and found[0]["members"] == {0: 0, 1: 0, 2: 0}


def test_a_peak_that_leaves_the_error_radius_is_not_linked():
    times = [0.0, 2.0]
    tracks = [source(100.0, 100.0, 1.0, 0.0, times)]
    tracks[0][1]["x"] += radius(2.0, FLOOR, RATE) + 0.5
    assert link(sets_from(tracks, times), FLOOR, RATE, TOLERANCE) == []


def test_the_radius_grows_with_the_time_between_the_sets():
    times = [0.0, 20.0]
    tracks = [source(100.0, 100.0, 1.0, 0.0, times)]
    tracks[0][1]["x"] += radius(2.0, FLOOR, RATE) + 0.5  # outside the radius of sets 2 apart, inside that of sets 20 apart
    assert len(link(sets_from(tracks, times), FLOOR, RATE, TOLERANCE)) == 1


def test_peaks_whose_motions_disagree_are_not_linked_although_their_positions_match():
    times = [0.0, 2.0]
    tracks = [source(100.0, 100.0, 1.0, 0.0, times)]
    tracks[0][1]["vy"] = 0.0 + TOLERANCE + 0.2
    assert link(sets_from(tracks, times), FLOOR, RATE, TOLERANCE) == []


def test_a_peak_alone_in_one_set_is_not_a_source_and_a_pair_is_when_two_sets_are_enough():
    times = [0.0, 2.0, 5.0]
    sets = sets_from([source(100.0, 100.0, 1.0, 0.0, times)], times)
    sets[2]["peaks"] = []  # no peak in the third set
    assert len(link(sets, FLOOR, RATE, TOLERANCE, minimum=2)) == 1
    assert link(sets, FLOOR, RATE, TOLERANCE, minimum=3) == []


def test_two_sources_are_two_links_and_each_peak_is_used_once():
    times = [0.0, 3.0]
    tracks = [source(50.0, 50.0, 1.0, 0.0, times, 12.0), source(200.0, 80.0, -1.0, 1.0, times, 9.0)]
    found = link(sets_from(tracks, times), FLOOR, RATE, TOLERANCE)
    assert len(found) == 2 and found[0]["z"][0] == 12.0
    used = [(i, j) for f in found for i, j in f["members"].items()]
    assert len(used) == len(set(used))


def test_the_shifted_null_links_far_fewer_sources_than_the_data_and_is_seeded():
    times = [0.0, 3.0]
    tracks = [source(float(x), float(y), 1.0, 0.0, times) for x, y in [(20, 30), (150, 40), (60, 170), (190, 120), (110, 90), (30, 140)]]
    sets = sets_from(tracks, times)
    assert len(link(sets, FLOOR, RATE, TOLERANCE)) == 6
    counts = shifted_counts(sets, FLOOR, RATE, TOLERANCE, extent=(256, 256), minimum_shift=40.0, draws=50, seed=1)
    assert counts.mean() < 1.0 and (counts == shifted_counts(sets, FLOOR, RATE, TOLERANCE, (256, 256), 40.0, 50, seed=1)).all()
