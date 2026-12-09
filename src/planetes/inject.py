"""Adding point sources to images: tests of a search, and the removal of a fitted source."""
import numpy as np
from scipy.ndimage import shift


def plant(images, psf, psf_index, flux, position, offsets):
    """Add a source of total `flux` to `images` (frames, rows, columns) in place.

    position is (x, y) at the start; offsets (frames, 2) is its displacement in each frame (`Trials.offsets`); psf is one stamp or a stack of stamps, `psf_index` (frames,) the stamp of each frame. The stamp is shifted bilinearly to the fractional position; the part that falls outside the image is dropped. A negative flux subtracts the source.
    """
    psf = np.asarray(psf)
    if psf.ndim == 2:
        psf = psf[None]
    half = psf.shape[-1] // 2
    for e in range(images.shape[0]):
        x, y = position[0] + offsets[e, 0], position[1] + offsets[e, 1]
        column, row = int(np.floor(x)), int(np.floor(y))
        moved = shift(np.pad(psf[psf_index[e]], 1), (y - row, x - column), order=1) * flux
        top, left = row - half - 1, column - half - 1
        r0, c0 = max(top, 0), max(left, 0)
        r1, c1 = min(top + moved.shape[0], images.shape[1]), min(left + moved.shape[1], images.shape[2])
        if r1 > r0 and c1 > c0:
            images[e, r0:r1, c0:c1] += moved[r0 - top:r1 - top, c0 - left:c1 - left]
