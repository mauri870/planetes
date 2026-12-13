"""The null of a search: the highest z that frames with their time order destroyed still reach."""
import numpy as np

from .frames import Frames
from .frames import prepare as _prepare
from .search import search


def scrambled(frames, permutation):
    """`frames` with its images, weights and psf indices put in the order `permutation`; times and the reference sets stay where they are."""
    return Frames(frames.images[permutation], frames.times, frames.psf, frames.reference, frames.weights[permutation], frames.psf_index[permutation])


def null_maxima(frames, trials, count, seed=0, mode="shuffle", device=None, bright=None, clip=None, batch=32):
    """The highest z of the search over `count` scrambles of the frame order, as an array of `count` values.

    mode "shuffle" puts the frames in a random order, seed + k for scramble k. mode "reverse" reverses the order, a single scramble, so `count` must be 1. A source that moves on a straight track in time is not on one in the scrambled order, so what the search finds there is the noise's own highest score: the maximum over scrambles, or its upper quantile, is a threshold with a stated false-alarm rate (with N scrambles the largest maximum is exceeded by a null window with probability 1 / (N + 1)).
    """
    if mode not in ("shuffle", "reverse"):
        raise ValueError(f"mode must be 'shuffle' or 'reverse', not {mode!r}")
    if mode == "reverse" and count != 1:
        raise ValueError("mode 'reverse' is one scramble: count must be 1")
    length = len(frames.times)
    out = np.empty(count)
    for k in range(count):
        permutation = np.arange(length)[::-1] if mode == "reverse" else np.random.default_rng(seed + k).permutation(length)
        result = search(_prepare(scrambled(frames, permutation), bright, clip), trials, device=device, batch=batch)
        finite = result.z[np.isfinite(result.z)]
        out[k] = finite.max() if finite.size else -np.inf
    return out
