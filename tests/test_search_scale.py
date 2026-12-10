"""The way of finding a track map's median and MAD: an unknown name is refused."""
import pytest
import torch

from planetes.search import _median_and_spread


def test_an_unknown_scale_is_refused():
    with pytest.raises(ValueError, match="scale must be"):
        _median_and_spread(torch.zeros((1, 10)), "mean")
