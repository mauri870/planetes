"""Where the time of a search goes, by stage, on the frames and tracks of a pickled run (a dict with "frames", "trials" and "bright", as docs/make_figures.py caches).

usage: python benchmarks/profile_search.py RUN.pkl [--batches 40] [--batch 256] [--device cuda] [--trace TRACE.json]

Runs `batches` batches of the search's loop with a synchronisation between the stages and prints the seconds of each: the tracks' offsets and indices, the gathers of the three maps, the z of each track and the best-so-far update. With --trace it writes a torch profiler trace of one batch and prints the kernels by time.
"""
import argparse
import pickle
import time

import numpy as np
import torch

import planetes
from planetes.search import SUB, _shifted


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pickle")
    parser.add_argument("--batches", type=int, default=40)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--trace")
    arguments = parser.parse_args()
    run = pickle.load(open(arguments.pickle, "rb"))
    frames, trials = run["frames"], run["trials"]
    prepared = planetes.prepare(frames, run.get("bright"))
    device = torch.device(arguments.device)
    count, rows, columns = prepared.numerator.shape
    pad = 2
    width, height = columns + 2 * pad, rows + 2 * pad
    plane = height * width
    flat = [_shifted(a, device, pad) for a in (prepared.numerator, prepared.denominator, (prepared.denominator > 0).astype("float32"))]
    base_y = (torch.arange(rows, device=device) + pad)[:, None].expand(rows, columns).reshape(-1)
    base_x = (torch.arange(columns, device=device) + pad)[None, :].expand(rows, columns).reshape(-1)
    best = torch.full((rows * columns,), -np.inf, device=device)
    seconds = dict.fromkeys(("offsets", "indices", "gather", "z"), 0.0)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    def one(first, timed=True):
        nonlocal best
        part = slice(first, min(first + arguments.batch, len(trials)))
        t = time.perf_counter()
        moved = trials.offsets(prepared.times, prepared.reference_time, part)
        qx = torch.tensor(np.rint(moved[..., 0] * SUB).astype(np.int64), device=device)
        qy = torch.tensor(np.rint(moved[..., 1] * SUB).astype(np.int64), device=device)
        sync()
        t1 = time.perf_counter()
        copy = (torch.remainder(qy, SUB) * SUB + torch.remainder(qx, SUB)) * plane
        whole_x, whole_y = torch.div(qx, SUB, rounding_mode="floor"), torch.div(qy, SUB, rounding_mode="floor")
        total = [torch.zeros((len(copy), rows * columns), device=device) for _ in range(3)]
        indices = []
        for e in range(count):
            x = (base_x[None, :] + whole_x[:, e, None]).clamp_(0, width - 1)
            y = (base_y[None, :] + whole_y[:, e, None]).clamp_(0, height - 1)
            indices.append(y * width + x + copy[:, e, None])
        sync()
        t2 = time.perf_counter()
        for e in range(count):
            for source, sink in zip(flat, total):
                sink += source[e][indices[e]]
        sync()
        t3 = time.perf_counter()
        top, bottom, covered = total
        scored = (covered >= 0.5 * count) & (bottom > 0)
        value = torch.where(scored, top / bottom.clamp(min=1e-30).sqrt(), torch.full_like(top, np.nan))
        median = value.nanmedian(dim=1, keepdim=True).values
        spread = (value - median).abs().nanmedian(dim=1, keepdim=True).values * 1.4826
        z = torch.nan_to_num((value - median) / spread, nan=-np.inf, posinf=-np.inf, neginf=-np.inf)
        best = torch.maximum(best, z.max(dim=0).values)
        sync()
        t4 = time.perf_counter()
        if timed:
            for key, a, b in (("offsets", t, t1), ("indices", t1, t2), ("gather", t2, t3), ("z", t3, t4)):
                seconds[key] += b - a
        return len(copy)

    with torch.no_grad():
        one(0, timed=False)  # warm-up
        done = 0
        for k in range(arguments.batches):
            done += one(k * arguments.batch)
        total = sum(seconds.values())
        gathers = done * count * rows * columns * 3
        print(f"{done} tracks, {count} frames, {rows} x {columns} pixels, batch {arguments.batch}: {total:.2f} s, {gathers / total / 1e9:.1f} x 10^9 gathers a second over all stages")
        for key, value in seconds.items():
            print(f"  {key:8s} {value:7.2f} s  {100 * value / total:5.1f} %")
        print(f"  the full search of {len(trials)} tracks would take {total / done * len(trials):.0f} s at this rate")
        if arguments.trace:
            from torch.profiler import ProfilerActivity, profile

            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                one(0, timed=False)
            prof.export_chrome_trace(arguments.trace)
            print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=12, max_name_column_width=60))


if __name__ == "__main__":
    main()
