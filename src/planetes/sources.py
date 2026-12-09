"""The point source behind a peak: its fit, and the iterative removal of the strongest sources."""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from .frames import prepare, robust_sigma
from .inject import plant
from .search import peaks, search

STOP_Z, STOP_REMOVALS = 8.0, 15  # the removal stops at a highest z under the first or after the second number of sources


def fit_peak(prepared, peak, trials, points=9):
    """The position within 1 pixel and the motion within `motion_range` of a peak that give the highest stacked signal to noise: a local scan, because the z that ranks peaks divides by each track's own spread, so a bright source's best track can sit two grid steps from its true motion. The shape of the peak's track is kept."""
    numerator, denominator = prepared.numerator, prepared.denominator
    x, y = np.meshgrid(peak["x"] + np.linspace(-1, 1, points), peak["y"] + np.linspace(-1, 1, points))
    x, y = x.ravel(), y.ravel()
    steps = np.diff(np.unique(trials.motion[:, 0]))
    spread = 2 * steps[steps > 1e-9].min() if (steps > 1e-9).any() else 0.0
    best = None
    for vx in peak["vx"] + np.linspace(-spread, spread, points):
        for vy in peak["vy"] + np.linspace(-spread, spread, points):
            dx, dy = _track(trials, prepared.times, prepared.reference_time, vx, vy, peak["shape"])
            top, bottom = (sum(map_coordinates(a[e], [y + dy[e], x + dx[e]], order=1) for e in range(len(dx))) for a in (numerator, denominator))
            value = np.where(bottom > 0, top / np.sqrt(np.where(bottom > 0, bottom, 1.0)), -np.inf)
            i = int(np.argmax(value))
            if np.isfinite(value[i]) and (best is None or value[i] > best[0]):
                best = (value[i], float(x[i]), float(y[i]), float(vx), float(vy))
    return None if best is None else {"x": best[1], "y": best[2], "vx": best[3], "vy": best[4], "shape": peak["shape"]}


def _track(trials, times, reference_time, vx, vy, shape):
    """(dx, dy) per frame of a straight line plus shape `shape`."""
    path = trials.path(vx, vy, shape, times, reference_time)
    return path[:, 0], path[:, 1]


def refine(frames, trials, source, margin=8):
    """The position, motion and flux of the point source that leave the smallest weighted residual in a box about its track, with the model passed through the same reference subtraction as the data (the reference holds part of a slow source, so a fit to the reference-subtracted frames is biased in flux and in motion).

    The flux is bound to zero or more. None when the flux that the data give at the start of the fit is not positive: a negative residual is not a source (a fit without the bound left the physical range, to a flux of -81,811, on a static residual beside a bright star).
    """
    dx, dy = _track(trials, frames.times, frames.reference_time, source["vx"], source["vy"], source["shape"])
    x0, x1 = int(max(source["x"] + dx.min() - margin, 0)), int(min(source["x"] + dx.max() + margin + 1, frames.images.shape[2]))
    y0, y1 = int(max(source["y"] + dy.min() - margin, 0)), int(min(source["y"] + dy.max() + margin + 1, frames.images.shape[1]))
    data = (frames.images - np.median(frames.images, axis=(1, 2), keepdims=True))[:, y0:y1, x0:x1]
    sets, which = frames.reference_sets()
    members = [(np.flatnonzero(which == k), rows) for k, rows in enumerate(sets) if (which == k).any()]
    root = np.zeros_like(data)
    for epochs, rows in members:
        reference = np.median(data[rows], axis=0)
        for e in epochs:
            sigma = robust_sigma(data[e] - reference)
            n = frames.weights[e, y0:y1, x0:x1]
            root[e] = np.sqrt(n / max(np.median(n), 1.0)) / sigma if sigma > 0 else 0.0
    rows_grid, columns_grid = np.mgrid[y0:y1, x0:x1]

    def model(x, y, vx, vy):
        ox, oy = _track(trials, frames.times, frames.reference_time, vx, vy, source["shape"])
        out = np.empty_like(data)
        for e in range(len(frames.times)):
            psf = frames.psf[frames.psf_index[e]]
            half = psf.shape[0] // 2
            out[e] = map_coordinates(psf, [rows_grid - (y + oy[e]) + half, columns_grid - (x + ox[e]) + half], order=1, mode="grid-constant", cval=0.0)
        return out

    def reduced(cube):
        """The cube less the median of each frame's reference set, which is what the search scores."""
        out = cube.copy()
        for epochs, rows in members:
            out[epochs] -= np.median(cube[rows], axis=0)
        return out

    def residuals(p):
        return (reduced(data - p[4] * model(*p[:4])) * root).ravel()

    unit = model(source["x"], source["y"], source["vx"], source["vy"])
    flux = float((reduced(data) * reduced(unit) * root**2).sum() / max((reduced(unit) ** 2 * root**2).sum(), 1e-30))  # from the reference-subtracted data, as the search scores them: the raw data hold the sky and the stars of the box, which can give a negative flux for a source that the search found at z of hundreds
    if not flux > 0:
        return None
    start = np.array([source["x"], source["y"], source["vx"], source["vy"], flux])
    lower = np.array([-np.inf, -np.inf, -np.inf, -np.inf, 0.0])
    solved = least_squares(residuals, start, bounds=(lower, np.full(5, np.inf)), x_scale=[0.3, 0.3, _motion_scale(trials), _motion_scale(trials), max(flux * 0.2, 1.0)], diff_step=1e-3, loss="soft_l1", f_scale=3.0, max_nfev=60)
    if not np.isfinite(solved.x).all():
        return None
    x, y, vx, vy, flux = (float(v) for v in solved.x)
    return {"x": x, "y": y, "vx": vx, "vy": vy, "flux": flux, "shape": source["shape"]}


def frame_shares(prepared, trials, source):
    """How the signal of a track is spread over the frames: the numerator and denominator of the matched filter at the track's position in each frame (bilinear), the stack's flux (their sums' ratio) and "share", the largest frame's numerator over the sum of the numerators. A source gives each frame about its own share of the stack, 1 over the number of frames on the track; two single-frame events on one line give a share of one half or more. `source` has x, y, vx, vy, shape (a peak or a fitted source). Frames with no weight on the track are left out."""
    path = trials.path(source["vx"], source["vy"], source["shape"], prepared.times, prepared.reference_time)
    x, y = source["x"] + path[:, 0], source["y"] + path[:, 1]
    numerator, denominator = (np.array([map_coordinates(a[e], [[y[e]], [x[e]]], order=1, mode="constant", cval=0.0)[0] for e in range(len(x))]) for a in (prepared.numerator, prepared.denominator))
    used = denominator > 0
    total = float(numerator[used].sum())
    share = float(numerator[used].max() / total) if used.any() and total > 0 else 1.0
    flux = total / float(denominator[used].sum()) if used.any() else 0.0
    return {"share": share, "flux": flux, "frames": int(used.sum()), "numerator": numerator.tolist(), "denominator": denominator.tolist()}


def _motion_scale(trials):
    steps = np.diff(np.unique(trials.motion[:, 0]))
    steps = steps[steps > 1e-9]
    return float(steps.min() / 2) if steps.size else 0.1


def remove(frames, trials, bright=None, clip=None, device=None, stop_z=STOP_Z, stop_removals=STOP_REMOVALS, batch=32, keep_maps=False, max_share=None):
    """The sources in the order they are taken out: search, take the highest peak, fit its point source, subtract the fitted source along its track from the frames, search again; until the highest z is under `stop_z`, `stop_removals` are made, or a removal leaves the same peak as the highest.

    A peak whose fit fails is set aside (listed with "failed" and no fitted source, and skipped by the next searches) and the sequence goes on. With `max_share`, a peak whose brightest frame holds more than that share of the stack's numerator (`frame_shares`) is set aside the same way, with "artefact": two single-frame events on one line make such a peak. A set-aside peak counts as one of `stop_removals`.

    Returns a list of dicts: the peak (x, y, z, vx, vy, shape), "fitted" (x, y, vx, vy, flux, shape) or None, and "failed" or "artefact" with its reason where it was set aside; with `keep_maps` also "z_map", the z map of the search that found it. The frames given are not changed.
    """
    frames = frames.copy()
    taken, aside = [], []
    while len(taken) < stop_removals:
        prepared = prepare(frames, bright, clip)
        result = search(prepared, trials, device, batch)
        found = peaks(result, count=1, floor=stop_z, avoid=aside)
        if not found:
            break
        if taken and taken[-1].get("fitted") and all(found[0][k] == taken[-1][k] for k in ("x", "y", "vx", "vy", "shape")):
            break  # the last removal changed nothing at this peak: it would be taken again
        extra = {"z_map": result.z} if keep_maps else {}
        if max_share is not None:
            shares = frame_shares(prepared, trials, found[0])
            if shares["share"] > max_share:
                taken.append({**found[0], "fitted": None, "artefact": f"the brightest frame holds {shares['share']:.2f} of the stack, over {max_share}", **extra})
                aside.append((found[0]["x"], found[0]["y"]))
                continue
        source = fit_peak(prepared, found[0], trials)
        source = refine(frames, trials, source) if source is not None else None
        if source is None:
            taken.append({**found[0], "fitted": None, "failed": "the fit of the peak returned nothing", **extra})
            aside.append((found[0]["x"], found[0]["y"]))
            continue
        taken.append({**found[0], "fitted": source, **extra})
        dx, dy = _track(trials, frames.times, frames.reference_time, source["vx"], source["vy"], source["shape"])
        plant(frames.images, frames.psf, frames.psf_index, -source["flux"], (source["x"], source["y"]), np.stack([dx, dy], axis=1))
    return taken
