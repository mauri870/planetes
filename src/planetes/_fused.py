"""One kernel for the shift-and-add of a batch of tracks: the index of every (track, frame, pixel) is computed in registers and the three maps are read in one 16-byte load, where the torch path writes the index to memory frame by frame and gathers each map apart (profiled on a 2-million-track search of 160 frames of 99 x 99 pixels, the index arithmetic was half of the time of the torch path and the gathers the other half)."""
import torch
import triton
import triton.language as tl

SUB = 4  # the shifts are quarter pixels: a quarter-pixel count q splits into q >> 2 whole pixels and q & 3 of the four sub-pixel copies, as torch.div(q, 4, rounding_mode="floor") and torch.remainder(q, 4) do


@triton.jit
def _kernel(packed, qx, qy, out, frames, columns, pixels, width, height, plane, pad, BLOCK: tl.constexpr):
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
    where = (track.to(tl.int64) * pixels + pixel) * 3
    tl.store(out + where, top, mask=inside)
    tl.store(out + where + 1, bottom, mask=inside)
    tl.store(out + where + 2, covered, mask=inside)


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


def stack(packed, qx, qy, rows, columns, pad, block=256):
    """(top, bottom, covered), each (tracks, rows * columns): the sums over the frames of the three maps at each track's shifts qx, qy (tracks, frames; quarter pixels, int32)."""
    tracks, frames = qx.shape
    width, height = columns + 2 * pad, rows + 2 * pad
    pixels = rows * columns
    out = torch.empty((tracks, pixels, 3), dtype=torch.float32, device=packed.device)
    _kernel[(triton.cdiv(pixels, block), tracks)](packed, qx.contiguous(), qy.contiguous(), out, frames, columns, pixels, width, height, width * height, pad, BLOCK=block)
    return out[..., 0], out[..., 1], out[..., 2]
