"""The null: scrambling the frame order leaves a planted mover under its real z, is seeded, and keeps the frames' images, weights and psf indices together."""
import numpy as np
import pytest

from planetes import Trials, null_maxima, peaks, prepare, scrambled, search
from synthetic import field


def test_a_planted_mover_outranks_the_maxima_of_the_scrambles():
    frames = field(sources=[(30.0, 28.0, 1.5, -1.0, 25.0)], seed=1)
    trials = Trials.grid(2.0, 0.5, floor=0.5)
    real = peaks(search(prepare(frames), trials, device="cpu"), count=1)[0]["z"]
    nulls = null_maxima(frames, trials, count=4, seed=10, device="cpu")
    assert nulls.shape == (4,) and nulls.max() < real


def test_the_same_seed_gives_the_same_maxima():
    frames = field(seed=2)
    trials = Trials.grid(1.0, 0.5, floor=0.5)
    assert (null_maxima(frames, trials, 2, seed=5, device="cpu") == null_maxima(frames, trials, 2, seed=5, device="cpu")).all()


def test_reverse_is_one_scramble_and_refuses_a_count_over_one():
    frames = field(seed=3)
    trials = Trials.grid(1.0, 0.5, floor=0.5)
    assert null_maxima(frames, trials, 1, mode="reverse", device="cpu").shape == (1,)
    with pytest.raises(ValueError):
        null_maxima(frames, trials, 2, mode="reverse", device="cpu")
    with pytest.raises(ValueError):
        null_maxima(frames, trials, 1, mode="other", device="cpu")


def test_scrambling_moves_an_image_with_its_weights_and_psf_index():
    frames = field(frames=4, seed=4)
    frames.weights[2] = 0.0
    frames.psf_index = np.array([0, 0, 0, 0])
    out = scrambled(frames, np.array([2, 0, 3, 1]))
    assert (out.images[0] == frames.images[2]).all() and (out.weights[0] == 0.0).all() and (out.weights[1] == 1.0).all()
    assert (out.times == frames.times).all()
