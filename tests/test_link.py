"""Linking: a source seen in several sets is one source, peaks that disagree in position or motion are not, and the shifted null removes the coincidence."""
import numpy as np

from planetes import link, link_calibrate, radius, shifted_counts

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


def calibration_field(extra_noise=0, seed=0):
    """One field of 3 sets: six sources on straight tracks, plus `extra_noise` random peaks per set."""
    times = [0.0, 3.0, 7.0]
    tracks = [source(float(x), float(y), 1.0, 0.0, times, 9.0) for x, y in [(20, 30), (150, 40), (60, 170), (190, 120), (110, 90), (30, 140)]]
    sets = sets_from(tracks, times)
    rng = np.random.default_rng(seed)
    for s in sets:
        s["peaks"] += [peak(rng.uniform(0, 256), rng.uniform(0, 256), rng.normal(0, 3), rng.normal(0, 3), rng.uniform(6, 8)) for _ in range(extra_noise)]
    return {"sets": sets, "scale": 1.0, "seed": 4}


def test_link_calibrate_rows_equal_the_primitives_called_by_hand():
    field = calibration_field()
    rows = link_calibrate({"A": field}, z_grid=[6.0, 8.0], multipliers=[1.0], bar=5.0, draws=20, minimum_shift=40.0)["rows"]
    assert [r["z_low"] for r in rows] == [6.0, 8.0]
    floor, rate, tolerance = 2.2, 0.44, 1.4
    for row in rows:
        cut = [{"time": s["time"], "peaks": [p for p in s["peaks"] if p["z"] >= row["z_low"]]} for s in field["sets"]]
        assert row["linked"] == len(link(cut, floor, rate, tolerance)) == 6
        everything = [p for s in cut for p in s["peaks"]]
        low = (min(p["x"] for p in everything), min(p["y"] for p in everything))
        extent = (max(p["x"] for p in everything) - low[0] + 1, max(p["y"] for p in everything) - low[1] + 1)
        moved = [{"time": s["time"], "peaks": [{**p, "x": p["x"] - low[0], "y": p["y"] - low[1]} for p in s["peaks"]]} for s in cut]
        assert row["shifted mean"] == shifted_counts(moved, floor, rate, tolerance, extent, 40.0, 20, seed=4).mean()


def test_link_calibrate_negated_motion_links_nothing_and_a_shifted_set_does_not_link():
    rows = link_calibrate({"A": calibration_field()}, z_grid=[6.0], multipliers=[1.0], draws=20, minimum_shift=40.0)["rows"]
    assert rows[0]["negated"] == 0 and rows[0]["shifted mean"] < 1.0


def test_link_calibrate_threshold_is_the_lowest_z_low_whose_null_is_under_the_bar():
    """400 noise peaks of z 6 to 8 in each set link by chance in a field this dense, so the null of the shifted sets is over the bar at z 6 and 7 and under it from 8 up."""
    field = calibration_field(extra_noise=400, seed=2)
    result = link_calibrate({"A": field}, z_grid=[6.0, 7.0, 8.0, 9.0], multipliers=[1.0], bar=1.0, draws=20, minimum_shift=40.0, repeats=1)
    nulls = {r["z_low"]: r["program false 95th"] for r in result["rows"]}
    assert nulls[6.0] > 1.0 and nulls[7.0] > 1.0 and nulls[8.0] <= 1.0
    assert result["threshold"][1.0] == 8.0


def test_link_calibrate_threshold_is_none_when_no_z_low_passes():
    field = calibration_field(extra_noise=400, seed=2)
    assert link_calibrate({"A": field}, z_grid=[6.0], multipliers=[1.0], bar=0.0, draws=20, minimum_shift=40.0, repeats=1)["threshold"][1.0] is None


def test_link_calibrate_empty_and_single_sets():
    one = {"sets": [{"time": 0.0, "peaks": [peak(10.0, 10.0, 1.0, 0.0, 9.0)]}], "scale": 1.0, "seed": 1}
    empty = {"sets": [{"time": 0.0, "peaks": []}, {"time": 3.0, "peaks": []}], "scale": 1.0, "seed": 1}
    for field in (one, empty):
        result = link_calibrate({"A": field}, z_grid=[6.0], multipliers=[1.0], draws=5, minimum_shift=40.0, repeats=1)
        assert result["rows"][0]["linked"] == 0
    assert result["threshold"][1.0] == 6.0  # an empty field has a null count of 0, which is under the bar
