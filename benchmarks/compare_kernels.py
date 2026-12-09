"""The torch path and the fused Triton kernel of the search on the frames and tracks of a pickled run (as benchmarks/profile_search.py): the same z map and tracks, and the seconds of each.

usage: python benchmarks/compare_kernels.py RUN.pkl [--tracks 20000] [--batch 256] [--device cuda] [--out FILE]
"""
import argparse
import pickle
import platform
import time

import numpy as np
import torch

import planetes


def timed(function, repeats=2):
    function()
    best = []
    for _ in range(repeats):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        began = time.perf_counter()
        result = function()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        best.append(time.perf_counter() - began)
    return min(best), result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pickle")
    parser.add_argument("--tracks", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out")
    arguments = parser.parse_args()
    run = pickle.load(open(arguments.pickle, "rb"))
    frames, trials = run["frames"], run["trials"]
    count = min(arguments.tracks, len(trials))
    trials = planetes.Trials(trials.motion[:count], trials.shape[:count], trials.shape_offsets)
    prepared = planetes.prepare(frames, run.get("bright"))
    plain_s, plain = timed(lambda: planetes.search(prepared, trials, arguments.device, arguments.batch, fused=False))
    fused_s, fused = timed(lambda: planetes.search(prepared, trials, arguments.device, arguments.batch, fused=True))
    finite = np.isfinite(plain.z)
    same = bool(np.array_equal(finite, np.isfinite(fused.z))) and bool(np.allclose(plain.z[finite], fused.z[finite], rtol=1e-4, atol=1e-3))
    frames_n, rows, columns = prepared.numerator.shape
    gathers = count * frames_n * rows * columns * 3
    lines = [f"planetes {planetes.__version__}, torch {torch.__version__}, Python {platform.python_version()}, " + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"),
             f"{count} tracks, {frames_n} frames of {rows} x {columns} pixels, batch {arguments.batch}, best of 2 after a warm-up",
             f"torch path: {plain_s:.2f} s ({gathers / plain_s / 1e9:.1f} x 10^9 gathers a second over the three maps)",
             f"fused kernel: {fused_s:.2f} s ({gathers / fused_s / 1e9:.1f} x 10^9), {plain_s / fused_s:.1f} times faster",
             f"same z map and same best tracks: {same and bool(np.array_equal(plain.trial[finite], fused.trial[finite]))} (largest difference of z {np.abs(plain.z[finite] - fused.z[finite]).max():.2e})"]
    print("\n".join(lines))
    if arguments.out:
        open(arguments.out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
