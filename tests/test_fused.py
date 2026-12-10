"""The fused Triton kernel gives the same z map and tracks as the torch path. Skipped where triton is not installed; run on the CPU by Triton's interpreter."""
import os

os.environ.setdefault("TRITON_INTERPRET", "1")  # before triton is imported: the interpreter runs the kernel on CPU tensors

import numpy as np
import pytest

pytest.importorskip("triton")

from planetes import Trials, prepare, search  # noqa: E402
from synthetic import field  # noqa: E402


def test_the_fused_kernel_and_the_torch_path_give_the_same_map_for_tracks_that_leave_the_image():
    frames = field(sources=[(32.0, 32.0, 2.5, -1.0, 150.0)], seed=90, frames=12, side=48)
    trials = Trials.grid(6.0, 1.0, floor=0.5)
    prepared = prepare(frames)
    plain = search(prepared, trials, device="cpu", fused=False)
    fused = search(prepared, trials, device="cpu", fused=True, batch=16)
    finite = np.isfinite(plain.z)
    assert np.array_equal(finite, np.isfinite(fused.z))
    np.testing.assert_allclose(fused.z[finite], plain.z[finite], rtol=1e-5, atol=1e-4)
    assert np.array_equal(fused.trial[finite], plain.trial[finite])


def test_a_search_that_scores_no_pixel_leaves_every_pixel_at_minus_infinity_and_track_0_in_both_paths():
    """Coverage over 1 scores no pixel: every value is NaN, so are the median and the spread, and every z is -inf, which never beats the starting best."""
    frames = field(sources=[(24.0, 24.0, 1.0, 0.5, 150.0)], seed=91, frames=8, side=32)
    trials = Trials.grid(3.0, 1.0, floor=0.5)
    prepared = prepare(frames)
    for fused in (False, True):
        result = search(prepared, trials, device="cpu", fused=fused, batch=8, coverage=1.5)
        assert np.all(result.z == -np.inf) and np.all(result.trial == 0), fused


def test_the_fused_kernels_give_the_bits_of_the_torch_path():
    """The two kernels sum the frames in the order of the torch path and round the root, the division and the z as torch does (div_rn, sqrt_rn), so the maps are equal, not only close."""
    frames = field(sources=[(20.0, 26.0, 1.5, -0.5, 120.0), (30.0, 12.0, -2.0, 1.0, 90.0)], seed=92, frames=10, side=40)
    trials = Trials.grid(4.0, 1.0, floor=0.5)
    prepared = prepare(frames)
    plain = search(prepared, trials, device="cpu", fused=False, batch=16)
    fused = search(prepared, trials, device="cpu", fused=True, batch=16)
    assert np.array_equal(plain.z, fused.z) and np.array_equal(plain.trial, fused.trial)
