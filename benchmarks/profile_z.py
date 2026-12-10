"""Where the time of `planetes.search` goes on a GPU, by kernel: a torch.profiler trace of a few batches of tracks on a pickled run, with the device time of each kernel against the wall time of the search.

usage: python benchmarks/profile_z.py RUN.pkl [--tracks 640] [--batch 64] [--device cuda] [--out FILE]
RUN.pkl is a dict with "frames", "trials", "bright" and "clip" (the format of benchmarks/profile_fused.py). The tracks are every k-th of the pickled trials. The table lists the kernels by their total device time; the last lines give the search's wall time and the sum of the device times."""
import argparse
import pickle
import time

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

import planetes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pickle")
    parser.add_argument("--tracks", type=int, default=640)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out")
    a = parser.parse_args()
    run = pickle.load(open(a.pickle, "rb"))
    frames, trials = run["frames"], run["trials"]
    step = max(len(trials) // a.tracks, 1)
    keep = np.arange(0, len(trials), step)[: a.tracks]
    subset = planetes.Trials(trials.motion[keep], trials.shape[keep], trials.shape_offsets)
    prepared = planetes.prepare(frames, run.get("bright"), run.get("clip"))
    device = torch.device(a.device)
    planetes.search(prepared, planetes.Trials(subset.motion[:a.batch], subset.shape[:a.batch], subset.shape_offsets), device, a.batch)  # warm-up
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t = time.perf_counter()
        planetes.search(prepared, subset, device, a.batch)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t
    events = prof.key_averages()
    rows = sorted(((e.key, e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total, e.count) for e in events), key=lambda r: -r[1])
    device_total = sum(r[1] for r in rows if r[1] > 0 and not r[0].startswith("aten::") and not r[0].startswith("cuda") and not r[0].startswith("hip"))
    lines = [f"{len(subset)} tracks, batch {a.batch}, {int(prepared.numerator.shape[0])} frames of {prepared.numerator.shape[1]} x {prepared.numerator.shape[2]} pixels; wall time of the search {wall:.3f} s"]
    lines.append(f"{'kernel or operator':<90} {'device ms':>10} {'calls':>7}")
    for key, us, count in rows[:40]:
        if us <= 0:
            continue
        lines.append(f"{key[:90]:<90} {us / 1000:10.1f} {count:7d}")
    lines.append(f"sum of the device time of the kernels (operators excluded): {device_total / 1000:.1f} ms against a wall time of {wall * 1000:.1f} ms")
    text = "\n".join(lines)
    print(text)
    if a.out:
        open(a.out, "w").write(text + "\n")


if __name__ == "__main__":
    main()
