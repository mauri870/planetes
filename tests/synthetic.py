"""Synthetic fields with sources of known motion, flux and noise."""
import numpy as np

import planetes


def gaussian_psf(fwhm=2.5, size=9):
    sigma = fwhm / 2.3548
    grid = np.arange(size) - size // 2
    out = np.exp(-0.5 * (grid[None, :] ** 2 + grid[:, None] ** 2) / sigma**2)
    return (out / out.sum()).astype("float32")


def field(sources=(), frames=16, side=64, noise=1.0, stars=((10.0, 12.0, 300.0), (50.0, 40.0, 150.0)), seed=0, shape_offsets=None):
    """A Frames of `frames` images, each of unit-variance noise (times `noise`) with static stars; `sources` are (x, y, vx, vy, flux) or (x, y, vx, vy, flux, shape). Time runs 0 to frames - 1."""
    rng = np.random.default_rng(seed)
    psf = gaussian_psf()
    times = np.arange(frames, dtype=float)
    images = rng.normal(0.0, noise, (frames, side, side)).astype("float32")
    still = np.zeros(2)
    for x, y, flux in stars:
        planetes.plant(images, psf, np.zeros(frames, int), flux, (x, y), np.zeros((frames, 2)) + still)
    reference_time = times.mean()
    for source in sources:
        x, y, vx, vy, flux = source[:5]
        offsets = np.stack([vx * (times - reference_time), vy * (times - reference_time)], axis=1)
        if len(source) > 5:
            offsets = offsets + shape_offsets[source[5]]
        planetes.plant(images, psf, np.zeros(frames, int), flux, (x, y), offsets)
    return planetes.Frames(images, times, psf, planetes.same_group(np.zeros(frames)))
