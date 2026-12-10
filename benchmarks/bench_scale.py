"""The exact median and MAD of `planetes.search` and another method (--scale) on the same frames and tracks: the time of each and the difference of their z maps.

usage: python benchmarks/bench_scale.py RUN.pkl [--tracks 1280] [--batch 64] [--device cuda] [--repeats 3] [--out FILE]
RUN.pkl is a dict with "frames", "trials", "bright" and "clip" (the format of benchmarks/profile_fused.py). The tracks are every k-th of the pickled trials. The comparison is of the z maps over the pixels where both are finite: the largest absolute difference, the largest where z is over 20, the largest relative difference where z is over 30, and the share of the pixels over z 20 whose best track is the same."""
import argparse
import json
import pickle
import time

import numpy as np
import torch

import planetes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pickle")
    parser.add_argument("--tracks", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--scale", default="exact", help="the method compared with exact")
    parser.add_argument("--out")
    a = parser.parse_args()
    run = pickle.load(open(a.pickle, "rb"))
    frames, trials = run["frames"], run["trials"]
    step = max(len(trials) // a.tracks, 1)
    keep = np.arange(0, len(trials), step)[: a.tracks]
    subset = planetes.Trials(trials.motion[keep], trials.shape[keep], trials.shape_offsets)
    prepared = planetes.prepare(frames, run.get("bright"), run.get("clip"))
    device = torch.device(a.device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    out = {"pickle": a.pickle, "tracks": len(subset), "batch": a.batch, "device": a.device, "frames": int(prepared.numerator.shape[0]), "pixels": int(np.prod(prepared.numerator.shape[1:]))}
    results = {}
    for scale in ("exact", a.scale):
        planetes.search(prepared, planetes.Trials(subset.motion[:a.batch], subset.shape[:a.batch], subset.shape_offsets), device, a.batch, scale=scale)  # warm-up: kernel compilation and allocation
        seconds = []
        for _ in range(a.repeats):
            sync()
            t = time.perf_counter()
            result = planetes.search(prepared, subset, device, a.batch, scale=scale)
            sync()
            seconds.append(time.perf_counter() - t)
        results[scale] = result
        out[f"{scale}_seconds"] = seconds
        print(scale, "seconds", [round(s, 2) for s in seconds], flush=True)
    ze, zh = results["exact"].z, results[a.scale].z
    both = np.isfinite(ze) & np.isfinite(zh)
    d = np.abs(ze - zh)
    high = both & (ze > 20)
    out["pixels_compared"] = int(both.sum())
    out["max_abs_difference"] = float(d[both].max())
    out["max_abs_difference_z_over_20"] = float(d[high].max()) if high.any() else None
    over30 = both & (ze > 30)
    out["max_relative_difference_z_over_30"] = float((d[over30] / ze[over30]).max()) if over30.any() else None
    out["pixels_over_z20"] = int(high.sum())
    out["same_best_track_over_z20"] = float((results["exact"].trial[high] == results[a.scale].trial[high]).mean()) if high.any() else None
    out["highest_z"] = [float(ze[both].max()), float(zh[both].max())]
    out["highest_z_same_pixel"] = bool(np.unravel_index(np.argmax(np.where(both, ze, -np.inf)), ze.shape) == np.unravel_index(np.argmax(np.where(both, zh, -np.inf)), zh.shape))
    out["speedup"] = float(np.median(out["exact_seconds"]) / np.median(out[f"{a.scale}_seconds"]))
    print(json.dumps({k: v for k, v in out.items() if "seconds" not in k}, indent=1))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
