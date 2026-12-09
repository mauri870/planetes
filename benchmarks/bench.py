"""Time a search on one synthetic field with planetes on the CPU, planetes on a GPU and a plain NumPy loop.

usage: python benchmarks/bench.py [--tracks 1024] [--device cuda] [--threads N] [--out benchmarks/results/NAME.txt]

The field is 23 frames of 256 x 256 pixels (the size of a WISE cutout), the tracks are the first `--tracks` of a grid of motions of 0.2 pixel a frame between 0.36 and 3.6 pixels a frame at four parallax shapes. Every method scores every start pixel of the same tracks. The NumPy loop shifts to the nearest pixel, adds the numerators, denominators and coverage of the frames and takes z as planetes does; it is the work of a search written the obvious way, not the same arithmetic.
"""
import argparse
import platform
import time

import numpy as np
import torch

import planetes
from planetes.search import _triton_available, search

FRAMES, SIDE = 23, 256


def field(rng):
    frames_list = rng.normal(0.0, 1.0, (FRAMES, SIDE, SIDE)).astype("float32")
    axis = np.arange(9) - 4
    psf = np.exp(-0.5 * (axis[None, :] ** 2 + axis[:, None] ** 2) / 1.2**2)
    psf = (psf / psf.sum()).astype("float32")
    times = np.arange(FRAMES, dtype=float)
    return planetes.Frames(frames_list, times, psf, planetes.same_group(np.zeros(FRAMES)))


def trials_for(count):
    t = np.arange(FRAMES) - (FRAMES - 1) / 2
    shapes = np.stack([k * 0.1 * np.stack([np.sin(t / 3), np.cos(t / 3) - 1], axis=1) for k in range(4)])
    grid = planetes.Trials.grid(3.6, 0.2, 0.36, shapes)
    return planetes.Trials(grid.motion[:count], grid.shape[:count], shapes)


def numpy_search(prepared, trials):
    frames, rows, columns = prepared.numerator.shape
    pad = int(np.ceil(trials.reach(prepared.times, prepared.reference_time))) + 2
    padded = [np.pad(a, ((0, 0), (pad, pad), (pad, pad))) for a in (prepared.numerator, prepared.denominator, (prepared.denominator > 0).astype("float32"))]
    best = np.full((rows, columns), -np.inf)
    for index in range(len(trials)):
        moved = np.rint(trials.offsets(prepared.times, prepared.reference_time, slice(index, index + 1))[0]).astype(int)
        total = [np.zeros((rows, columns), np.float32) for _ in range(3)]
        for e in range(frames):
            dx, dy = moved[e]
            for source, sink in zip(padded, total):
                sink += source[e, pad + dy:pad + dy + rows, pad + dx:pad + dx + columns]
        top, bottom, covered = total
        scored = (covered >= 0.5 * frames) & (bottom > 0)
        value = np.where(scored, top / np.sqrt(np.where(bottom > 0, bottom, 1)), np.nan)
        median = np.nanmedian(value)
        spread = 1.4826 * np.nanmedian(np.abs(value - median))
        best = np.maximum(best, np.nan_to_num((value - median) / spread, nan=-np.inf))
    return best


def gpu_path(device):
    """The path the GPU search takes: the fused Triton kernel when triton is installed (the default of `search`), otherwise the torch path."""
    if device and _triton_available():
        import triton

        return f"fused (triton {triton.__version__})"
    return "torch path"


def timed(function, repeats=3):
    function()
    out = []
    for _ in range(repeats):
        began = time.perf_counter()
        function()
        out.append(time.perf_counter() - began)
    return min(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tracks", type=int, default=1024)
    parser.add_argument("--device", default=None, help="a GPU, for example cuda; omitted: not timed")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--out")
    arguments = parser.parse_args()
    if arguments.threads:
        torch.set_num_threads(arguments.threads)
    rng = np.random.default_rng(0)
    prepared = planetes.prepare(field(rng))
    trials = trials_for(arguments.tracks)
    lines = [f"planetes {planetes.__version__}, torch {torch.__version__}, numpy {np.__version__}, Python {platform.python_version()}, {platform.machine()}, {torch.get_num_threads()} CPU threads"
             + (f", {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "")
             + (f", GPU path: {gpu_path(arguments.device)}" if arguments.device else ""),
             f"{len(trials)} tracks, {FRAMES} frames of {SIDE} x {SIDE} pixels, best of 3 after one warm-up"]
    lines.append(f"numpy loop: {timed(lambda: numpy_search(prepared, trials), 1):.3f} s")
    lines.append(f"planetes, CPU: {timed(lambda: search(prepared, trials, device='cpu')):.3f} s")
    if arguments.device:
        def run():
            search(prepared, trials, device=arguments.device)
            torch.cuda.synchronize()
        lines.append(f"planetes, {arguments.device}: {timed(run):.3f} s")
    print("\n".join(lines))
    if arguments.out:
        with open(arguments.out, "w") as handle:
            handle.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
