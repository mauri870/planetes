"""Planting a point source."""
import numpy as np

from planetes import plant
from synthetic import gaussian_psf


def test_the_planted_flux_is_the_flux_asked_for_when_the_source_is_inside_the_image():
    images = np.zeros((3, 32, 32), np.float32)
    plant(images, gaussian_psf(), np.zeros(3, int), 50.0, (16.3, 15.6), np.zeros((3, 2)))
    np.testing.assert_allclose(images.sum(axis=(1, 2)), 50.0, rtol=1e-5)


def test_a_source_on_the_edge_is_clipped_without_an_error_and_a_source_off_the_image_adds_nothing():
    images = np.zeros((2, 16, 16), np.float32)
    plant(images, gaussian_psf(), np.zeros(2, int), 10.0, (0.0, 8.0), np.zeros((2, 2)))
    assert 0 < images[0].sum() < 10.0
    other = np.zeros((1, 16, 16), np.float32)
    plant(other, gaussian_psf(), np.zeros(1, int), 10.0, (60.0, 60.0), np.zeros((1, 2)))
    assert not other.any()


def test_a_negative_flux_takes_the_same_source_away():
    images = np.zeros((1, 32, 32), np.float32)
    plant(images, gaussian_psf(), np.zeros(1, int), 40.0, (10.5, 20.25), np.zeros((1, 2)))
    plant(images, gaussian_psf(), np.zeros(1, int), -40.0, (10.5, 20.25), np.zeros((1, 2)))
    np.testing.assert_allclose(images, 0.0, atol=1e-6)


def test_each_frame_uses_the_stamp_its_index_names():
    narrow, wide = gaussian_psf(1.5), gaussian_psf(4.0)
    images = np.zeros((2, 32, 32), np.float32)
    plant(images, np.stack([narrow, wide]), np.array([0, 1]), 100.0, (16.0, 16.0), np.zeros((2, 2)))
    assert images[0].max() > images[1].max()
