"""Comparing a fitted source with a known track."""
import numpy as np


def compare_track(source, trials, times, reference_time, track, rate=None):
    """How far a fitted source (a dict of `remove` or `refine`: x, y, vx, vy, shape) lies from a reference `track`, the reference positions (frames, 2) at `times`.

    A track is its start pixel, which is its position at `reference_time` without its shape, plus a straight line plus the shape's offsets, so the start pixel alone is not where the source is at the reference time when the shape is not zero there; the comparison is of the whole fitted track against the reference at every frame. Returns "rms" and "maximum" (pixels, over the frames), "start" (the distance of the start pixel from the reference at `reference_time`, the figure a comparison of the start pixel alone would give) and, when `rate` (vx, vy) of the reference's straight line is given, "rate" (the distance of the fitted motion from it, in the units of the motion).
    """
    path = trials.path(source["vx"], source["vy"], source["shape"], times, reference_time)
    track = np.asarray(track, float)
    gap = np.hypot(*(np.array([source["x"], source["y"]]) + path - track).T)
    there = np.array([np.interp(reference_time, times, track[:, k]) for k in range(2)])
    out = {"rms": float(np.sqrt((gap**2).mean())), "maximum": float(gap.max()), "start": float(np.hypot(source["x"] - there[0], source["y"] - there[1]))}
    if rate is not None:
        out["rate"] = float(np.hypot(source["vx"] - rate[0], source["vy"] - rate[1]))
    return out
