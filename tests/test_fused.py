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
