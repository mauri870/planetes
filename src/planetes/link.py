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
    ranked = [np.argsort([-p["z"] for p in s["peaks"]], kind="stable") for s in sets]  # each set's peaks, highest z first
    table = [np.array([[s["peaks"][m][key] for m in r] for key in ("x", "y", "vx", "vy")], float).reshape(4, len(r)) for s, r in zip(sets, ranked)]
    free = [np.ones(len(r), bool) for r in ranked]
    place = [np.argsort(r) for r in ranked]  # where each peak of a set stands in its ranking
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
            x, y, vx, vy = table[k]
            span = abs(dt)
            if dt > 0:  # the seed is the earlier: its motion carries it to the peak
                reach = np.hypot(seed["x"] + seed["vx"] * span - x, seed["y"] + seed["vy"] * span - y)
            else:
                reach = np.hypot(x + vx * span - seed["x"], y + vy * span - seed["y"])
            match = free[k] & (np.abs(vx - seed["vx"]) <= motion_tolerance) & (np.abs(vy - seed["vy"]) <= motion_tolerance) & (reach <= radius(span, floor, rate))
            if match.any():
                members[k] = int(ranked[k][np.argmax(match)])
        if len(members) >= minimum:
            used.update(members.items())
            for k, m in members.items():
                free[k][place[k][m]] = False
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


def link_calibrate(fields, z_grid, multipliers, bar=5.0, draws=100, minimum_shift=90.0, repeats=6, floor_pixels=2.2, rate_pixels=0.44, step=0.7, resamples=10000, minimum=2):
    """Link the peaks of each field at each peak threshold `z_low` and radius `multiplier`, and the null count beside it.

    fields: a dict of name -> {"sets": as for `link`, "scale": length of a pixel in the unit of the positions, "seed": seed of its null}. The radius of a link is `multiplier` times `floor_pixels` of position error and `rate_pixels` of motion error per unit of time, the motion tolerance is 2 `step` pixels, all times `scale`.

    For each (z_low, multiplier), in order of z_low then multiplier, a row holds: "linked" (sources over all fields), "negated" (sources linked after the motions of every set but the first are reversed), "shifted mean" (the mean over `draws` of the sources linked after each field's later sets are moved by `shifted_counts`, summed over the fields), "program false 95th" (the 95th percentile of the sum of `repeats` draws of that null, over `resamples` resamples with seed 0) and "found" (each field's list from `link`). "threshold" gives, for each multiplier, the lowest z_low of `z_grid` whose "program false 95th" is at most `bar`, or None. A threshold cannot lie below the lowest peak that the sets hold.
    """
    rows, passing = [], {m: [] for m in multipliers}
    for z_low in sorted(z_grid):
        cut = {name: [{"time": s["time"], "peaks": [p for p in s["peaks"] if p["z"] >= z_low]} for s in field["sets"]] for name, field in fields.items()}
        for multiplier in multipliers:
            linked, negated, shifted, found_by_field = 0, 0, np.zeros(draws, int), {}
            for name, field in fields.items():
                scale, here = field["scale"], cut[name]
                floor, rate, tolerance = multiplier * floor_pixels * scale, multiplier * rate_pixels * scale, 2 * step * scale
                found = link(here, floor, rate, tolerance, minimum)
                found_by_field[name] = found
                linked += len(found)
                flipped = [here[0]] + [{"time": s["time"], "peaks": [{**p, "vx": -p["vx"], "vy": -p["vy"]} for p in s["peaks"]]} for s in here[1:]]
                negated += len(link(flipped, floor, rate, tolerance, minimum))
                everything = [p for s in here for p in s["peaks"]]
                if not everything:
                    continue
                low = (min(p["x"] for p in everything), min(p["y"] for p in everything))
                extent = (max(p["x"] for p in everything) - low[0] + 1, max(p["y"] for p in everything) - low[1] + 1)
                moved = [{"time": s["time"], "peaks": [{**p, "x": p["x"] - low[0], "y": p["y"] - low[1]} for p in s["peaks"]]} for s in here]
                shifted += shifted_counts(moved, floor, rate, tolerance, extent, minimum_shift, draws, seed=field["seed"], minimum=minimum)
            program = float(np.percentile(np.random.default_rng(0).choice(shifted, (resamples, repeats)).sum(axis=1), 95))
            rows.append({"z_low": z_low, "multiplier": multiplier, "linked": linked, "negated": negated, "shifted mean": float(shifted.mean()), "program false 95th": program, "found": found_by_field})
            if program <= bar:
                passing[multiplier].append(z_low)
    return {"rows": rows, "threshold": {m: (min(z) if z else None) for m, z in passing.items()}}
