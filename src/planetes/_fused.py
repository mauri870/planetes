"""Two kernels of the search on the GPU. The first is the shift-and-add of a batch of tracks: the index of every (track, frame, pixel) is computed in registers and the three maps are read in one 16-byte load, where the torch path writes the index to memory frame by frame and gathers each map apart (profiled on a 2-million-track search of 160 frames of 99 x 99 pixels, the index arithmetic was half of the time of the torch path and the gathers the other half); it writes the scored value of a track, so the three sums never reach memory. The second turns the values into z with each track's median and spread and keeps each pixel's best track, in one pass over the batch."""
import torch
import triton
import triton.language as tl

SUB = 4  # the shifts are quarter pixels: a quarter-pixel count q splits into q >> 2 whole pixels and q & 3 of the four sub-pixel copies, as torch.div(q, 4, rounding_mode="floor") and torch.remainder(q, 4) do


@triton.jit
def _kernel(packed, qx, qy, out, frames, columns, pixels, width, height, plane, pad, need, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    track = tl.program_id(1)
    pixel = block * BLOCK + tl.arange(0, BLOCK)
    inside = pixel < pixels
    row = pixel // columns
    column = pixel - row * columns
    top = tl.zeros([BLOCK], dtype=tl.float32)
    bottom = tl.zeros([BLOCK], dtype=tl.float32)
    covered = tl.zeros([BLOCK], dtype=tl.float32)
    for e in range(frames):
        sx = tl.load(qx + track * frames + e)
        sy = tl.load(qy + track * frames + e)
        x = tl.minimum(tl.maximum(column + pad + (sx >> 2), 0), width - 1)
        y = tl.minimum(tl.maximum(row + pad + (sy >> 2), 0), height - 1)
        copy = (sy & 3) * 4 + (sx & 3)
        at = (((e * 16 + copy).to(tl.int64) * plane + y.to(tl.int64) * width + x.to(tl.int64))) * 4
        top += tl.load(packed + at, mask=inside, other=0.0)
        bottom += tl.load(packed + at + 1, mask=inside, other=0.0)
        covered += tl.load(packed + at + 2, mask=inside, other=0.0)
    scored = (covered >= need) & (bottom > 0)
    value = tl.where(scored, tl.div_rn(top, tl.sqrt_rn(tl.maximum(bottom, 1e-30))), float("nan"))  # the torch path's top / bottom.clamp(min=1e-30).sqrt(), each step rounded as torch rounds it
    tl.store(out + track.to(tl.int64) * pixels + pixel, value, mask=inside)


@triton.jit
def _best_kernel(value, median, spread, best, which, tracks, pixels, start, BLOCK: tl.constexpr):
    pixel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = pixel < pixels
    top = tl.full([BLOCK], float("-inf"), dtype=tl.float32)
    index = tl.zeros([BLOCK], dtype=tl.int64)
    for t in range(tracks):
        z = tl.div_rn(tl.load(value + t * pixels + pixel, mask=inside, other=float("nan")) - tl.load(median + t), tl.load(spread + t))
        z = tl.where((z == z) & (tl.abs(z) < float("inf")), z, float("-inf"))  # torch.nan_to_num(nan=-inf, posinf=-inf, neginf=-inf)
        take = z > top  # the first track of the batch keeps a tie
        top = tl.where(take, z, top)
        index = tl.where(take, t, index)
    held = tl.load(best + pixel, mask=inside, other=float("inf"))
    better = top > held
    tl.store(best + pixel, tl.where(better, top, held), mask=inside)
    tl.store(which + pixel, tl.where(better, index + start, tl.load(which + pixel, mask=inside, other=0)), mask=inside)


def pack(maps, device, pad):
    """The three maps (frames, rows, columns) as one array (frames, 16 shifted copies, padded pixels, 4) of float32, the fourth value unused, so that one 16-byte read gives a pixel's three values."""
    from .search import _shifted

    frames = maps[0].shape[0]
    first = _shifted(maps[0], device, pad)
    plane = first.shape[1] // (SUB * SUB)
    packed = torch.zeros((frames, SUB * SUB, plane, 4), dtype=torch.float32, device=device)
    packed[..., 0] = first.reshape(frames, SUB * SUB, plane)
    del first
    for k, a in enumerate(maps[1:], 1):
        packed[..., k] = _shifted(a, device, pad).reshape(frames, SUB * SUB, plane)
    return packed.contiguous()


def stack(packed, qx, qy, rows, columns, pad, need, block=256):
    """The scored value of each track at each pixel, (tracks, rows * columns): the numerator sum over the root of the denominator sum at the track's shifts qx, qy (tracks, frames; quarter pixels, int32), and NaN where fewer than `need` frames cover the pixel or the denominator sum is zero."""
    tracks, frames = qx.shape
    width, height = columns + 2 * pad, rows + 2 * pad
    pixels = rows * columns
    out = torch.empty((tracks, pixels), dtype=torch.float32, device=packed.device)
    _kernel[(triton.cdiv(pixels, block), tracks)](packed, qx.contiguous(), qy.contiguous(), out, frames, columns, pixels, width, height, width * height, pad, float(need), BLOCK=block)
    return out


def best(value, median, spread, best, which, start, block=256):
    """Update `best` and `which` (pixels) in place with the batch's z = (value - median) / spread (value tracks x pixels, median and spread one per track), where a z that is not finite is -inf: each pixel keeps the larger of its best z and the batch's largest, with the index of the track (start + its row in the batch)."""
    tracks, pixels = value.shape
    _best_kernel[(triton.cdiv(pixels, block),)](value.contiguous(), median.reshape(-1).contiguous(), spread.reshape(-1).contiguous(), best, which, tracks, pixels, start, BLOCK=block)
