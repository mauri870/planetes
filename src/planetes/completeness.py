"""Completeness: how often a planted source is found by the same search that is run on the data."""
from dataclasses import dataclass

import numpy as np

from .frames import prepare
from .inject import plant
from .search import peaks, search


@dataclass
class Completeness:
    """Recovery of planted sources by flux and speed.

    fluxes (F,): the total fluxes planted, ascending, the first always 0. speeds (S,): the speeds in the units of the trials' motions. planted, recovered (F, S): the counts of sources planted and found. floor: the z that a peak had to reach. The row of flux 0 is the rate at which the field's own peaks within the radius of a start are credited as recoveries; it is what a recovery means on this field when no source is there.
    """
    fluxes: np.ndarray
    speeds: np.ndarray
    planted: np.ndarray
    recovered: np.ndarray
    floor: float

    @property
    def recovery(self):
        """(F, S) recovered over planted, nan where nothing was planted."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.recovered / self.planted

    def magnitudes(self, zero_point):
        """The rows of positive flux against magnitude: (magnitude (F - 1,), recovery (F - 1, S)), with magnitude = zero_point - 2.5 log10(flux) for the flux in the units of the images."""
        keep = self.fluxes > 0
        return zero_point - 2.5 * np.log10(self.fluxes[keep]), self.recovery[keep]

    def depth(self, level=0.5, zero_point=None):
        """For each speed, the flux (the magnitude when `zero_point` is given) at which recovery first reaches `level`, interpolated linearly in log flux between the rows; nan where it never does. When the lowest flux already reaches it, that flux is returned and is an upper bound. Only valid for the field and the settings that gave the table."""
        positive = self.fluxes > 0
        flux = self.fluxes[positive]
        recovery = self.recovery[positive]
        out = np.full(len(self.speeds), np.nan)
        for s in range(len(self.speeds)):
            above = np.flatnonzero(recovery[:, s] >= level)
            if not len(above):
                continue
            i = above[0]
            if i == 0:
                out[s] = flux[0]
                continue
            low, high = recovery[i - 1, s], recovery[i, s]
            fraction = (level - low) / (high - low)
            out[s] = 10 ** (np.log10(flux[i - 1]) + fraction * (np.log10(flux[i]) - np.log10(flux[i - 1])))
        return out if zero_point is None else zero_point - 2.5 * np.log10(out)


def _step(trials):
    """The spacing of the grid of motions, which the tolerance of a recovery is counted in."""
    for column in (0, 1):
        steps = np.diff(np.unique(trials.motion[:, column]))
        steps = steps[steps > 1e-9]
        if steps.size:
            return float(steps.min())
    raise ValueError("the trials hold a single motion: no step to count the tolerance in")


def completeness(frames, trials, fluxes, speeds, *, floor, count=20, seed=0, radius=2.0, motion_tolerance=1.5, per_run=8, margin=4.0, device=None, bright=None, clip=None, batch=32):
    """Plant sources of the given fluxes and speeds in `frames`, search them as a run does, and count those found.

    For each flux and speed, `count` straight-line sources are planted (`plant`, on a copy of the frames, with the frames' psf) at random start pixels, in a random direction, `per_run` at a time, far enough apart that their tracks do not meet; then `prepare`, `search` and `peaks` with `floor` as a data run does. A source is recovered when a peak lies within `radius` pixels of its start (its position at the reference time) and the peak's motion is within `motion_tolerance` grid steps of the planted one. Fluxes are totals in the units of the images; speeds are in the units of the trials' motions; the start is kept `margin` pixels and one track length from the edge so that no source is clipped. The flux 0 is always added: a row of positions with nothing planted, which on a real field counts the peaks that sit where a source would be credited.

    `floor` has no default: a depth means a recovery at the z a run takes as a detection. The table holds for this field, its noise, its references and the trials given, and is not a false-alarm rate. Sources are not removed after the first search (`remove` is not used), so a planted source competes with the others of its run for the peaks.
    """
    fluxes = np.unique(np.concatenate([[0.0], np.asarray(fluxes, float)]))
    speeds = np.asarray(speeds, float)
    step = _step(trials)
    rng = np.random.default_rng(seed)
    rows, columns = frames.images.shape[1:]
    lever = float(np.abs(frames.times - frames.reference_time).max())
    planted = np.zeros((len(fluxes), len(speeds)), int)
    recovered = np.zeros_like(planted)
    for j, speed in enumerate(speeds):
        reach = speed * lever
        low, high_x, high_y = margin + reach, columns - 1 - margin - reach, rows - 1 - margin - reach
        if high_x <= low or high_y <= low:
            raise ValueError(f"the track of speed {speed} moves {reach:.1f} pixels from the reference time, too long for images of {columns} x {rows} pixels with a margin of {margin}")
        apart = 2 * reach + 2 * radius
        for i, flux in enumerate(fluxes):
            while planted[i, j] < count:
                starts, angles = [], []
                for _ in range(min(per_run, count - planted[i, j])):
                    for _ in range(200):
                        x, y = rng.uniform(low, high_x), rng.uniform(low, high_y)
                        if all(np.hypot(x - a, y - b) > apart for a, b in starts):
                            starts.append((x, y))
                            angles.append(rng.uniform(0.0, 2 * np.pi))
                            break
                    else:
                        break
                if not starts:
                    raise ValueError(f"no room for a source of speed {speed} apart from the others in images of {columns} x {rows} pixels")
                run = frames.copy()
                motions = [(speed * np.cos(a), speed * np.sin(a)) for a in angles]
                if flux > 0:
                    for (x, y), (vx, vy) in zip(starts, motions):
                        offsets = np.stack([vx * (run.times - run.reference_time), vy * (run.times - run.reference_time)], axis=1)
                        plant(run.images, run.psf, run.psf_index, flux, (x, y), offsets)
                found = peaks(search(prepare(run, bright, clip), trials, device, batch), count=100000, floor=floor)
                for (x, y), (vx, vy) in zip(starts, motions):
                    recovered[i, j] += any(np.hypot(p["x"] - x, p["y"] - y) <= radius and np.hypot(p["vx"] - vx, p["vy"] - vy) <= motion_tolerance * step for p in found)
                planted[i, j] += len(starts)
    return Completeness(fluxes, speeds, planted, recovered, floor)
