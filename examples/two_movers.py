"""Two sources that move across a noisy field, found by the search and taken out one at a time."""
import numpy as np

import planetes

side, count = 64, 16
rng = np.random.default_rng(1)
sigma = 2.5 / 2.3548
axis = np.arange(9) - 4
psf = np.exp(-0.5 * (axis[None, :] ** 2 + axis[:, None] ** 2) / sigma**2)
psf = (psf / psf.sum()).astype("float32")
times = np.arange(count, dtype=float)
images = rng.normal(0.0, 1.0, (count, side, side)).astype("float32")
still = np.zeros((count, 2))
index = np.zeros(count, int)
planetes.plant(images, psf, index, 300.0, (10.0, 12.0), still)  # a star, which the reference removes
for x, y, vx, vy, flux in [(30.0, 28.0, 1.5, -1.0, 150.0), (14.0, 44.0, -1.0, 1.0, 60.0)]:
    moved = np.stack([vx * (times - times.mean()), vy * (times - times.mean())], axis=1)
    planetes.plant(images, psf, index, flux, (x, y), moved)

frames = planetes.Frames(images, times, psf, planetes.same_group(np.zeros(count)))
trials = planetes.Trials.grid(limit=2.0, step=0.5, floor=0.5)  # pixels per frame
for source in planetes.remove(frames, trials, device="cpu"):
    fitted = source["fitted"]
    print(f"z {source['z']:6.1f}  start ({fitted['x']:.1f}, {fitted['y']:.1f})  motion ({fitted['vx']:+.2f}, {fitted['vy']:+.2f}) pixels per frame  flux {fitted['flux']:.0f}")
