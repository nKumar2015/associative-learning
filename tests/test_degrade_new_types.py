"""Pixel dropout, noise and frequency-band masking: retained fraction, nesting, determinism."""

from itertools import pairwise

import numpy as np
import pytest

from associative_learning import degrade

RS = (1.0, 0.75, 0.5, 0.25, 0.1, 0.0)


def _digit(seed: int = 0) -> np.ndarray:
    img = np.zeros((28, 28), dtype=np.uint8)
    img[6:22, 9:19] = np.random.default_rng(seed).integers(50, 256, size=(16, 10))
    return img


@pytest.mark.parametrize("r", RS)
def test_pixel_mask_keeps_r_of_pixels(r):
    keep = degrade.pixel_mask(_digit(), r, seed=0, index=3)
    assert keep.shape == (28, 28)
    assert keep.sum() == degrade._n_keep(28 * 28, r)


def test_pixel_mask_nested_and_deterministic():
    img = _digit()
    masks = [degrade.pixel_mask(img, r, seed=0, index=5) for r in RS]
    for bigger, smaller in pairwise(masks):
        assert not (smaller & ~bigger).any()
    assert np.array_equal(masks[2], degrade.pixel_mask(img, 0.5, seed=0, index=5))
    assert not np.array_equal(masks[2], degrade.pixel_mask(img, 0.5, seed=0, index=6))


def test_noise_endpoints_and_determinism():
    img = _digit().astype(np.float32)
    assert np.allclose(degrade.noise_image(img, 1.0, 0, 1), img)
    pure = degrade.noise_image(img, 0.0, 0, 1)
    assert abs(np.corrcoef(pure.ravel(), img.ravel())[0, 1]) < 0.2
    assert np.array_equal(degrade.noise_image(img, 0.5, 0, 1), degrade.noise_image(img, 0.5, 0, 1))
    with pytest.raises(ValueError):
        degrade.noise_image(img, 1.5, 0, 1)


def test_noise_correlation_falls_with_r():
    img = _digit().astype(np.float32)
    noisy = [degrade.noise_image(img, r, 0, 2) for r in RS[:-1]]
    corr = [np.corrcoef(x.ravel(), img.ravel())[0, 1] for x in noisy]
    assert all(a > b for a, b in pairwise(corr))


def test_degrade_images_new_kinds():
    imgs = [_digit(s) for s in range(4)]
    for kind in ("pixel", "noise"):
        out = degrade.degrade_images(imgs, 0.5, 0.0, seed=0, kind=kind)
        assert all(o.dtype == np.uint8 and o.shape == (28, 28) for o in out)
        assert all(not np.array_equal(o, i) for o, i in zip(out, imgs, strict=True))
    # Noise ignores the fill.
    a = degrade.degrade_images(imgs, 0.5, 0.0, seed=0, kind="noise")
    b = degrade.degrade_images(imgs, 0.5, 128.0, seed=0, kind="noise")
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


@pytest.mark.parametrize("r", RS)
def test_freq_mask_band_width_and_padding(r):
    fbank = np.zeros((1024, 128), dtype=np.float32)
    n_real = 65
    keep = degrade.freq_mask(fbank, n_real, r, seed=0, index=7)
    hidden_bins = (~keep[:n_real]).all(axis=0)
    assert hidden_bins.sum() == 128 - degrade._n_keep(128, r)
    assert keep[n_real:].all(), "padding frames must stay untouched"
    idx = np.flatnonzero(hidden_bins)
    if len(idx):
        assert (np.diff(idx) == 1).all(), "the hidden band must be contiguous"


def test_freq_mask_nested():
    fbank = np.zeros((1024, 128), dtype=np.float32)
    for index in range(20):
        masks = [degrade.freq_mask(fbank, 65, r, seed=0, index=index) for r in RS]
        for bigger, smaller in pairwise(masks):
            assert not (smaller & ~bigger).any()


def test_new_kinds_registered():
    assert "pixel" in degrade.IMAGE_MASKS and "noise" in degrade.IMAGE_KINDS
    assert "freq" in degrade.AUDIO_MASKS
