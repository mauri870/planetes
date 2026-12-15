# Changelog

## Unreleased

- `search`'s fused path computes each track's scored value and each pixel's best z and track in the Triton kernels, with the torch path's rounding, so its z map and tracks are those of the torch path bit for bit. `scale="exact"` names the median and MAD of the z (the only method); `benchmarks/bench_scale.py` and `benchmarks/profile_z.py` time and profile it.
- `completeness(frames, trials, fluxes, speeds, floor=...)`: plants sources of a grid of fluxes and speeds, runs `prepare`, `search` and `peaks` on them, and returns the recovery by flux and speed, against magnitude with `magnitudes(zero_point)` and as a depth with `depth(level)`. The flux-0 row counts the peaks that the field itself puts at the positions.
- `link(sets, floor, rate, motion_tolerance)` links the peaks of sets of frames taken at different times into sources, `shifted_counts` counts the sources linked after the later sets are moved by a random offset, and `link_calibrate(fields, z_grid, multipliers, bar)` returns the links and that null for each z threshold and radius, with the lowest threshold whose null is within `bar`. `null_maxima(frames, trials, count)` returns the highest z of the search over shuffled or reversed frame orders (`examples/link_visits.py`, `examples/null_threshold.py`).
- `prepare` documents what `bright` and `clip` can drop: a mover is dropped by `clip` where its own residual is over `clip` sigma (a mover of flux 3,000 in unit noise stays the strongest peak, one of 30,000 is lost), and by `bright` only where it crosses a bright reference pixel.

## 0.1.0 (2026-12-09)

- First version.
- `farthest(times, share, minimum=3)`: reference sets that take, for each frame, the share of the frames that lie farthest from it in time, so that a source that moves a fraction of a pixel a frame is not subtracted with the median of the frames beside it.
- `search` uses a fused Triton kernel on a GPU when triton is installed (`fused=None`; `fused=False` forces the torch path): the index of every (track, frame, pixel) is computed in registers and the three maps are read in one 16-byte load. On Makemake's 160 frames of 99 x 99 pixels it scores 20,000 tracks in 0.15 s against 3.77 s for the torch path on an AMD RX 7900 XTX, with the same z map and tracks (`benchmarks/compare_kernels.py`, `benchmarks/results/rx7900xtx-kernels-makemake.txt`).
- `prepare` takes the median of the reference over the frames in which a pixel has weight, `clip` and the weight of NaN pixels; `remove` sets aside a peak whose fit fails or whose brightest frame holds more than `max_share` of the stack, and goes on.
