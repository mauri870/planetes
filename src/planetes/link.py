"""Linking detections of several sets of frames, taken at different times, into one source.

A set is searched on its own (`search` and `peaks`); a peak holds the source's position at the set's reference time and its motion. Two peaks of different sets are one source when the motion of the earlier one carries it to the position of the later one within an error radius that grows with the time between the sets, and the two motions agree. Positions and motions are in one plane and one unit of length (the caller converts each set's pixels to it, for example to arcseconds on the tangent plane), motions per unit of the time of the sets.
"""
import numpy as np


def radius(dt, floor, rate):
    """The error radius for sets `dt` apart: sqrt(floor^2 + (rate * dt)^2), the position error of a peak plus the error of its motion carried over `dt`."""
    return float(np.hypot(floor, rate * dt))


def link(sets, floor, rate, motion_tolerance, minimum=2):
    """Link the peaks of `sets` into sources.

    sets: a list of dicts {"time": reference time, "peaks": [{"x", "y", "vx", "vy", "z"}, ...]}.
    A source is built from the peaks in order of decreasing z: the peak and, in every other set, the highest unused peak that matches it (position carried by the motion of the earlier of the two within `radius(dt, floor, rate)`, and each motion component within `motion_tolerance`). A source needs peaks in at least `minimum` sets. Returns a list of {"members": {set index: peak index}, "z": [z of each member]} in decreasing order of the first member's z.
    """
    order = sorted(((peak["z"], i, j) for i, s in enumerate(sets) for j, peak in enumerate(s["peaks"])), reverse=True)
    used = set()
    found = []
    for z, i, j in order:
        if (i, j) in used:
            continue
        seed = sets[i]["peaks"][j]
        members = {i: j}
        for k, other in enumerate(sets):
            if k == i:
                continue
            dt = other["time"] - sets[i]["time"]
            for m, peak in sorted(enumerate(other["peaks"]), key=lambda item: -item[1]["z"]):
                if (k, m) in used:
                    continue
                first, second = (seed, peak) if dt > 0 else (peak, seed)
                span = abs(dt)
                if (abs(first["vx"] - second["vx"]) > motion_tolerance or abs(first["vy"] - second["vy"]) > motion_tolerance):
                    continue
                reach = np.hypot(first["x"] + first["vx"] * span - second["x"], first["y"] + first["vy"] * span - second["y"])
                if reach <= radius(span, floor, rate):
                    members[k] = m
                    break
        if len(members) >= minimum:
            used.update(members.items())
            found.append({"members": members, "z": [sets[a]["peaks"][b]["z"] for a, b in sorted(members.items())]})
    return found


def shifted_counts(sets, floor, rate, motion_tolerance, extent, minimum_shift, draws, seed=0, minimum=2):
    """The null of `link`: the number of sources linked after every set but the first has its peaks moved by one random offset, `draws` times.

    The offset of a draw and a set has a length of at least `minimum_shift` and a random direction, and positions wrap within `extent` = (width, height), so that each set keeps its peak density and its motions while the coincidence of positions across sets is destroyed. Returns an array of `draws` counts.
    """
    rng = np.random.default_rng(seed)
    width, height = extent
    counts = np.zeros(draws, int)
    for d in range(draws):
        moved = [sets[0]]
        for s in sets[1:]:
            length = minimum_shift * (1.0 + rng.random())
            angle = rng.uniform(0, 2 * np.pi)
            dx, dy = length * np.cos(angle), length * np.sin(angle)
            moved.append({"time": s["time"], "peaks": [{**p, "x": (p["x"] + dx) % width, "y": (p["y"] + dy) % height} for p in s["peaks"]]})
        counts[d] = len(link(moved, floor, rate, motion_tolerance, minimum))
    return counts
