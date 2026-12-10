"""Shift-and-stack: every start pixel against every track, on the CPU or a GPU."""
from dataclasses import dataclass

import numpy as np
import torch

SUB = 4  # a track is sampled at the nearest quarter of a pixel


@dataclass
class Result:
    """z: the best z of each start pixel over the tracks (-inf where no track is scored); trial: the index of that track; trials: the tracks searched."""
    z: np.ndarray
    trial: np.ndarray
    trials: object


def _triton_available():
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _shifted(maps, device, pad):
    """The maps (frames, rows, columns), padded by `pad` and bilinearly shifted by each quarter of a pixel in x and y: (frames, SUB * SUB * padded pixels). Entry fy * SUB + fx holds the value at +fx/SUB, +fy/SUB."""
    padded = torch.nn.functional.pad(torch.from_numpy(np.ascontiguousarray(maps)).to(device), (pad, pad + 1, pad, pad + 1))
    here, east, north, both = padded[:, :-1, :-1], padded[:, :-1, 1:], padded[:, 1:, :-1], padded[:, 1:, 1:]
    out = []
    for fy in range(SUB):
        for fx in range(SUB):
            a, b = fx / SUB, fy / SUB
            out.append((1 - a) * (1 - b) * here + a * (1 - b) * east + (1 - a) * b * north + a * b * both)
    return torch.stack(out, dim=1).reshape(maps.shape[0], -1)


def _median_and_spread(value, scale):
    """The median and the 1.4826 MAD of each row of `value` over its finite entries (NaN marks a pixel that is not scored)."""
    if scale == "exact":
        median = value.nanmedian(dim=1, keepdim=True).values
        return median, (value - median).abs().nanmedian(dim=1, keepdim=True).values * 1.4826
    raise ValueError(f"scale must be 'exact', not {scale!r}")


def search(prepared, trials, device=None, batch=32, coverage=0.5, pad=2, fused=None, scale="exact"):
    """Score every start pixel against every track of `trials`.

    `fused` chooses the kernel: None uses the fused Triton kernel (planetes._fused) when triton is installed and the device is a GPU, True or False forces it or the torch path; both give the same z and tracks.

    `scale` names how the median and the 1.4826 MAD of a track's map are found: "exact" (the only value) takes them with `nanmedian` over the scored pixels. Faster replacements were measured and none kept (benchmarks/bench_scale.py).

    `pad` is the margin of zeros kept about each map. A track that leaves the maps by more than the margin reads the margin's zeros, which is what lies outside the maps whatever the margin (no data), so the result does not depend on it as long as it is at least 2 pixels; a smaller margin takes less memory, which is the 16 shifted copies of three maps of every frame.

    The stacked signal to noise of a track is its numerator sum over the root of its denominator sum. A pixel is scored for a track when at least `coverage` of the frames have data on the track, counted as frames and not as weight. For each track the signal to noise is turned into z, (value - median) / (1.4826 MAD), over the pixels scored for that track, so that noise correlated in time, which raises a track's whole map, enters the scale it is judged on. The result keeps the best z of each pixel.
    """
    device = default_device() if device is None else torch.device(device)
    frames, rows, columns = prepared.numerator.shape
    if pad < 2:
        raise ValueError(f"pad must be at least 2 pixels, not {pad}")
    width = columns + 2 * pad
    plane = (rows + 2 * pad) * width
    maps = (prepared.numerator, prepared.denominator, (prepared.denominator > 0).astype("float32"))
    if fused is None:
        fused = device.type == "cuda" and _triton_available()
    if fused:
        from . import _fused

        packed = _fused.pack(maps, device, pad)
    else:
        flat = [_shifted(a, device, pad) for a in maps]
    base_y = (torch.arange(rows, device=device) + pad)[:, None].expand(rows, columns).reshape(-1)
    base_x = (torch.arange(columns, device=device) + pad)[None, :].expand(rows, columns).reshape(-1)
    height = rows + 2 * pad
    best = torch.full((rows * columns,), -np.inf, device=device)
    which = torch.zeros(rows * columns, dtype=torch.long, device=device)
    with torch.no_grad():
        for first in range(0, len(trials), batch):
            part = slice(first, min(first + batch, len(trials)))
            moved = trials.offsets(prepared.times, prepared.reference_time, part)
            qx = torch.tensor(np.rint(moved[..., 0] * SUB).astype(np.int64), device=device)
            qy = torch.tensor(np.rint(moved[..., 1] * SUB).astype(np.int64), device=device)
            if fused:
                value = _fused.stack(packed, qx.to(torch.int32), qy.to(torch.int32), rows, columns, pad, coverage * frames)
                median, spread = _median_and_spread(value, scale)
                _fused.best(value, median, spread, best, which, part.start)
                continue
            copy = (torch.remainder(qy, SUB) * SUB + torch.remainder(qx, SUB)) * plane
            whole_x, whole_y = torch.div(qx, SUB, rounding_mode="floor"), torch.div(qy, SUB, rounding_mode="floor")
            total = [torch.zeros((len(copy), rows * columns), device=device) for _ in range(3)]
            for e in range(frames):
                x = (base_x[None, :] + whole_x[:, e, None]).clamp_(0, width - 1)
                y = (base_y[None, :] + whole_y[:, e, None]).clamp_(0, height - 1)
                index = y * width + x + copy[:, e, None]
                for source, sink in zip(flat, total):
                    sink += source[e][index]
            top, bottom, covered = total
            scored = (covered >= coverage * frames) & (bottom > 0)
            value = torch.where(scored, top / bottom.clamp(min=1e-30).sqrt(), torch.full_like(top, np.nan))
            median, spread = _median_and_spread(value, scale)
            z = torch.nan_to_num((value - median) / spread, nan=-np.inf, posinf=-np.inf, neginf=-np.inf)
            value_here, trial_here = z.max(dim=0)
            better = value_here > best
            best = torch.where(better, value_here, best)
            which = torch.where(better, trial_here + part.start, which)
    return Result(best.reshape(rows, columns).cpu().numpy(), which.reshape(rows, columns).cpu().numpy(), trials)


def peaks(result, apart=3, count=200, floor=-np.inf, avoid=()):
    """The highest pixels of the z map over `floor`, no two within `apart` pixels, each with the motion and shape of its track. Pixels within `apart` of a point of `avoid` ((x, y) pairs) are skipped: peaks that were set aside."""
    z = result.z
    found = []
    for index in np.argsort(z, axis=None)[::-1]:
        y, x = divmod(int(index), z.shape[1])
        if len(found) == count or not np.isfinite(z[y, x]) or z[y, x] <= floor:
            break
        if any((x - a) ** 2 + (y - b) ** 2 <= apart**2 for a, b in avoid):
            continue
        if all((x - f["x"]) ** 2 + (y - f["y"]) ** 2 > apart**2 for f in found):
            found.append({"x": x, "y": y, "z": float(z[y, x]), **result.trials.describe(int(result.trial[y, x]))})
    return found
