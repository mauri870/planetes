"""The highest z that frames with their time order destroyed still reach: a threshold with a stated false-alarm rate."""
import numpy as np

import planetes

side, count = 48, 12
rng = np.random.default_rng(2)
axis = np.arange(9) - 4
psf = np.exp(-0.5 * (axis[None, :] ** 2 + axis[:, None] ** 2) / 1.06**2)
psf = (psf / psf.sum()).astype("float32")
times = np.arange(count, dtype=float)
images = rng.normal(0.0, 1.0, (count, side, side)).astype("float32")
moved = np.stack([1.5 * (times - times.mean()), -1.0 * (times - times.mean())], axis=1)
noise = images.copy()  # the same field without the source
planetes.plant(images, psf, np.zeros(count, int), 150.0, (24.0, 24.0), moved)
frames = planetes.Frames(images, times, psf, planetes.same_group(np.zeros(count)))
empty = planetes.Frames(noise, times, psf, planetes.same_group(np.zeros(count)))
trials = planetes.Trials.grid(limit=2.0, step=0.5, floor=0.5)

peak = planetes.peaks(planetes.search(planetes.prepare(frames), trials, device="cpu"), count=1)[0]
maxima = planetes.null_maxima(empty, trials, count=5, seed=0, device="cpu")  # 5 shuffles of the frame order
print(f"the source's z {peak['z']:.1f}; the highest z of 5 shuffled orders of the field without it {maxima.max():.1f}")
