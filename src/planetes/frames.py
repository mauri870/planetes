"""The frames of a search and their preparation: reference subtraction, per-frame noise and the matched filter."""
import warnings
from dataclasses import dataclass

import numpy as np
import torch


def same_group(groups):
    """Reference sets in which a frame is compared with the median of the frames of its own group (for example the visits of one scan direction)."""
    groups = np.asarray(groups)
    return groups[:, None] == groups[None, :]


def time_window(times, near, far):
    """Reference sets in which a frame is compared with the median of the frames between `near` and `far` away from it in time, on either side, itself excluded."""
    away = np.abs(np.asarray(times, float)[:, None] - np.asarray(times, float)[None, :])
    return (away >= near) & (away <= far)


def farthest(times, share, minimum=3):
    """Reference sets: each frame against the median of the `share` of the frames farthest from it in time, itself excluded, at least `minimum` and at most all the others."""
    times = np.asarray(times, float)
    count = len(times)
    if count < 2:
        raise ValueError("farthest needs at least two frames")
    take = min(count - 1, max(int(minimum), int(np.ceil(share * (count - 1)))))
    away = np.abs(times[:, None] - times[None, :])
    np.fill_diagonal(away, -1.0)
    order = np.argsort(-away, axis=1, kind="stable")[:, :take]
    sets = np.zeros((count, count), bool)
    np.put_along_axis(sets, order, True, axis=1)
    return sets


@dataclass
class Frames:
    """Images of one field at several times, and what the search needs to know about them.

    images: (frames, rows, columns), background already taken off or not (the median of each frame is taken off here).
    times: (frames,), in the unit of the motions of the search.
    psf: (n, n) or (kinds, n, n), odd stamps that sum to 1 with the source at the centre pixel; psf_index (frames,) says which kind each frame has.
    reference: (frames, frames) boolean; row e marks the frames whose median is subtracted from frame e (`same_group`, `time_window`). A frame with an empty row is left out.
    weights: (frames, rows, columns) relative exposure of each pixel (the count of exposures of a coadd); 0 marks a pixel without data. Default: 1 where the image is finite.
    """
    images: np.ndarray
    times: np.ndarray
    psf: np.ndarray
    reference: np.ndarray
    weights: np.ndarray = None
    psf_index: np.ndarray = None

    def __post_init__(self):
        self.images = np.asarray(self.images, np.float32)
        self.times = np.asarray(self.times, float)
        self.psf = np.asarray(self.psf, np.float32)
        if self.psf.ndim == 2:
            self.psf = self.psf[None]
        self.reference = np.asarray(self.reference, bool)
        self.psf_index = np.zeros(len(self.times), np.int64) if self.psf_index is None else np.asarray(self.psf_index, np.int64)
        self.weights = np.isfinite(self.images).astype(np.float32) if self.weights is None else np.asarray(self.weights, np.float32)
        finite = np.isfinite(self.images)
        if not finite.all():  # a pixel that is not a number has no data: its weight is 0 and its value is its frame's median, so that no median or sum over a box turns to NaN
            self.weights = np.where(finite, self.weights, 0.0).astype(np.float32)
            self.images = np.where(finite, self.images, np.nanmedian(np.where(finite, self.images, np.nan), axis=(1, 2), keepdims=True)).astype(np.float32)
        frames = len(self.times)
        if self.images.ndim != 3 or self.images.shape[0] != frames:
            raise ValueError(f"images {self.images.shape} against {frames} times")
        if self.weights.shape != self.images.shape:
            raise ValueError(f"weights {self.weights.shape} against images {self.images.shape}")
        if self.reference.shape != (frames, frames):
            raise ValueError(f"reference {self.reference.shape} against {frames} frames")
        if self.psf.shape[-1] % 2 == 0 or self.psf.shape[-1] != self.psf.shape[-2]:
            raise ValueError(f"a psf stamp must be square and odd, not {self.psf.shape[-2:]}")
        if len(self.psf_index) != frames or self.psf_index.max() >= len(self.psf):
            raise ValueError("psf_index does not match the frames and the psf stamps")

    @property
    def reference_time(self):
        return float(self.times.mean())

    def copy(self):
        return Frames(self.images.copy(), self.times, self.psf, self.reference, self.weights, self.psf_index)

    def reference_sets(self):
        """(unique sets, the set of each frame): the rows of `reference` that differ, and for each frame the index of its row among them; a frame with no reference frame has -1."""
        rows, inverse = np.unique(self.reference, axis=0, return_inverse=True)
        inverse = np.where(self.reference.any(axis=1), inverse.reshape(-1), -1)
        return rows, inverse


@dataclass
class Prepared:
    """The matched-filtered frames: numerator and denominator maps (frames, rows, columns), so that the signal to noise of a track is the sum of its numerators over the square root of the sum of its denominators, and its flux is their ratio."""
    numerator: np.ndarray
    denominator: np.ndarray
    reference_time: float
    times: np.ndarray


def robust_sigma(values):
    values = values[np.isfinite(values)]
    return 1.4826 * np.median(np.abs(values - np.median(values))) if values.size else 0.0


def prepare(frames, bright=None, clip=None):
    """Take each frame's median off, subtract its reference, weight and filter with the psf.

    The noise of a pixel is one robust value per frame times the square root of the median weight over the pixel's weight, so a source cannot raise the noise along its own path. With `bright`, pixels where the reference is over `bright` times the frame's noise are left out of the frame. With `clip`, so are pixels whose residual (the frame less its reference) is over `clip` times the frame's noise in absolute value: a cosmic ray or a hot pixel in one frame, two of which on one track make a peak of z in the hundreds. A source brighter than `clip` sigma in a pixel is clipped too. A mover is dropped by `bright` only where it crosses a pixel that is bright in the reference (a star), and by `clip` in every pixel where its own residual is over `clip` sigma, which is its core when its peak pixel is that bright; a mover bright enough for its wings to be over `clip` too is lost to the search.
    """
    data = frames.images - np.nanmedian(frames.images, axis=(1, 2), keepdims=True)
    data = np.where(frames.weights > 0, data, 0.0).astype(np.float32)
    seen = np.where(frames.weights > 0, data, np.nan)  # a pixel with no weight in a frame takes no part in the median of the reference
    numerator, denominator = np.zeros_like(data), np.zeros_like(data)
    sets, which = frames.reference_sets()
    for number, members in enumerate(sets):
        if not members.any():
            continue
        epochs = np.flatnonzero(which == number)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a pixel with no weight in any frame of the set
            reference = np.nanmedian(seen[members], axis=0)
        no_reference = ~np.isfinite(reference)
        reference = np.where(no_reference, 0.0, reference).astype(np.float32)
        for e in epochs:
            residual = np.where(no_reference, 0.0, data[e] - reference)
            have = frames.weights[e] > 0
            sigma = robust_sigma(residual[have])
            if sigma <= 0 or not have.any():
                continue
            typical = np.median(frames.weights[e][have])
            weight = np.where(have & ~no_reference, frames.weights[e] / (typical * sigma**2), 0.0).astype(np.float32)
            if bright is not None:
                weight[reference > bright * sigma] = 0.0
            if clip is not None:
                weight[np.abs(residual) > clip * sigma] = 0.0
            psf = torch.from_numpy(frames.psf[frames.psf_index[e]])[None, None]
            pad = psf.shape[-1] // 2
            top = torch.nn.functional.conv2d(torch.from_numpy((residual * weight).astype("float32"))[None, None], psf, padding=pad)
            bottom = torch.nn.functional.conv2d(torch.from_numpy(weight)[None, None], psf**2, padding=pad)
            numerator[e] = top[0, 0].numpy()
            denominator[e] = np.where(weight > 0, bottom[0, 0].numpy(), 0.0)
    return Prepared(numerator, denominator, frames.reference_time, frames.times)
