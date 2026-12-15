# planetes

[![SPEC 0 — Minimum Supported Dependencies](https://img.shields.io/badge/SPEC-0-green?labelColor=%23004811&color=%235CA038)](https://scientific-python.org/specs/spec-0000/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25025619.svg)](https://doi.org/10.5281/zenodo.25025619)

> *planetes* is the Latin form of the Greek πλανήτης (*planētēs*), "wanderer" and the word is the root of "planet" ([Wiktionary, "planet"](https://en.wiktionary.org/wiki/planet#Etymology)).

planetes searches a series of images for faint sources that move. It shifts and stacks the frames along every track of a grid of motions, scores every start pixel against every track at once with PyTorch on a CPU or a GPU, then fits the strongest source, subtracts it and searches again. The method is shift-and-stack (Parker & Kavelaars 2010, [arXiv:1004.3287](https://arxiv.org/abs/1004.3287)); for TESS full-frame images, Holman, Payne & Pál ([arXiv:1910.06383](https://arxiv.org/abs/1910.06383)), Rice & Laughlin ([arXiv:2010.13791](https://arxiv.org/abs/2010.13791)) and Han et al. ([arXiv:2610.40106](https://arxiv.org/abs/2610.40106)) are the precedents; Han et al. stack along a known path, where planetes tries a grid of them. If you use planetes, please cite Parker & Kavelaars and the software ([doi:10.5281/zenodo.25025619](https://doi.org/10.5281/zenodo.25025619)).

<p><img src="docs/roman-movers.gif" alt="Two moving objects in Nancy Grace Roman Space Telescope commissioning images: for each, a fixed view of the sky with static stars removed and the object circled, and the frames added along its path" width="80%"></p>

> Two moving objects found with planetes in public Nancy Grace Roman Space Telescope images: commissioning program 1083, 24 exposures in F146 over 2 hours on 2026 September 30. Left, the sky with static stars removed, the circle following each object; right, the frames added along its path. Object A moves 11 arcsec an hour, object B 0.8. Neither matches a listed solar-system object, and both were found again at positions predicted beforehand in F106 and F158 (Meneguzzo 2026, [doi:10.5281/zenodo.25025693](https://doi.org/10.5281/zenodo.25025693)).

<p><img src="docs/makemake.gif" alt="Makemake recovered blind in TESS sector 23: a fixed view of the sky with the target circled, the z map of the search and the stack building up" width="100%"></p>

> Makemake found blind in TESS sector 23: a 99 x 99 pixel cutout, 160 frames over 25 days, 2.07 million tracks. Left, the sky, with the target circled; middle, the z map, with JPL Horizons' position circled; right, the stack building up (S/N 623). The fitted track is within 0.46 pixel of Horizons'. Gray pixels are masked stars, and the dark patch beside the object is its own image subtracted from the reference. The search takes 22 s on an AMD RX 7900 XTX (`examples/detections/tess_makemake.py 23`).

<p><img src="docs/wise0855.gif" alt="WISE 0855-0714 recovered blind in the unWISE time-resolved coadds: a fixed view of the sky with the target circled, the z map of the search and the stack building up" width="100%"></p>

> WISE 0855-0714 found blind in 23 epochs of unWISE W2: a 256 x 256 pixel cutout, 31,104 tracks. Panels as above (S/N 177). The fitted motion is within 0.024 arcsec a year of Kirkpatrick et al.'s. The search takes 5 s on the same GPU (`examples/detections/wise_dwarf.py 0855`).

## Why

Summing images smears a moving source. planetes shifts each frame along a grid of trial tracks before summing, so the source lands in one pixel, and scores every track against every start pixel at once on a GPU.

- **`Frames`** and **`prepare`**: the images, their times, the point spread function and each frame's reference (`same_group`, `time_window`, `farthest`).
- **`Trials`**: the grid of tracks, straight or curved (a parallax, or a distance).
- **`search`** and **`peaks`**: a z for every start pixel and track.
- **`remove`**: fit the strongest source, subtract it and search again.
- **`link`**, **`shifted_counts`** and **`link_calibrate`**: the peaks of several visits linked into sources by position, motion and the time between visits; the sources the same peaks link when the later visits are moved by a random offset; and the links and that null for a grid of z thresholds, with the lowest threshold whose null is within a bar (`python examples/link_visits.py`).
- **`null_maxima`**: the highest z that the frames reach with their time order shuffled or reversed, a threshold with a stated false-alarm rate (`python examples/null_threshold.py`).
- **`plant`**, **`completeness`** and **`compare_track`**: planted sources, the recovery of a grid of planted fluxes and speeds by the same search, and a fitted source against a known track.

With Triton on an AMD RX 7900 XTX, planetes scores 4,000 tracks over 23 frames of 256 x 256 pixels in 0.13 s, against 6.0 s for a plain NumPy loop (`benchmarks/`).

## Install

```text
uv pip install torch --index-url https://download.pytorch.org/whl/cpu   # rocm7.2 for AMD, cu128 for NVIDIA
uv pip install "planetes @ git+https://github.com/mauri870/planetes@v0.1.0"
```

The examples that read public images need `planetes[examples]`, the figures `planetes[figure]`.

## Example

```python
import numpy as np
import planetes

count = 16
rng = np.random.default_rng(1)
axis = np.arange(9) - 4
psf = np.exp(-0.5 * (axis[None, :] ** 2 + axis[:, None] ** 2) / 1.06**2)
psf = (psf / psf.sum()).astype("float32")
times = np.arange(count, dtype=float)
images = rng.normal(0.0, 1.0, (count, 64, 64)).astype("float32")
index = np.zeros(count, int)
for x, y, vx, vy, flux in [(30.0, 28.0, 1.5, -1.0, 150.0), (14.0, 44.0, -1.0, 1.0, 60.0)]:
    moved = np.stack([vx * (times - times.mean()), vy * (times - times.mean())], axis=1)
    planetes.plant(images, psf, index, flux, (x, y), moved)

frames = planetes.Frames(images, times, psf, planetes.same_group(np.zeros(count)))
trials = planetes.Trials.grid(limit=2.0, step=0.5, floor=0.5)  # pixels per frame
for source in planetes.remove(frames, trials, device="cpu"):
    print(source["z"], source["fitted"])
```

The depth of a run on its own field, as the recovery of planted sources against flux and speed at the z the run takes as a detection:

```python
table = planetes.completeness(frames, trials, fluxes=[10, 20, 40, 80], speeds=[0.5, 1.0, 1.5], floor=8.0, device="cpu")
print(table.recovery)             # rows: fluxes (the first row, flux 0, is the field's own peaks); columns: speeds
print(table.depth(0.5))           # the flux at which half are found, per speed
print(table.magnitudes(25.0))     # the same table against magnitude for a zero point of 25
```

Each source is a dict with its start pixel, motion, flux and the z of its search. The motions are in pixels per unit of the times given. A grid in other units is built by scaling the arguments of `Trials.grid`, as `examples/detections/wise_dwarf.py` does for arcsec a year. `examples/detections/` recovers two known objects from public data: `tess_makemake.py 23` and `50` for Makemake in TESS full-frame images, and `wise_dwarf.py 0855` and `0410` for WISE 0855-0714 and 0410+1502 in the unWISE time-resolved coadds. They download their images, compare the strongest source with JPL Horizons or Kirkpatrick et al. 2021, and stop with an error if it is not the object. In TESS sector 50 Makemake is the first source at z 63.4, its track 0.17 pixel rms and 0.40 pixel at most from Horizons, in 17 s.

## Limits

- A source that moves little over the span of the frames is partly removed with the reference. `farthest(times, share)` takes the frames farthest in time as each frame's reference and keeps more of a slow source (`tests/test_frames.py`). A source that stays within the point spread function for the whole run is partly removed by any reference made of the run's frames.
- z is a score against the field's own spread, not a false-alarm probability; the threshold is the user's. Nothing here says what a peak is.
- The CPU path is slower than a plain NumPy loop at whole-pixel shifts (10.5 s against 6.0 s for 4,000 tracks of 23 frames of 256 x 256 pixels, 16 threads). It is kept for tests and for machines without a GPU.
- `clip` removes the pixels of a source whose residual is over `clip` sigma, and a mover that bright loses its core (in `tests/test_frames.py` a mover of flux 3,000 in unit noise is still the strongest peak and one of 30,000 is not recovered). `bright` removes only pixels where the reference is bright, which a mover does not make, except where it crosses a star.
- Stars are not modelled. A bright star leaves residuals that the `bright` option of `prepare` masks.

## Licence

MIT.
