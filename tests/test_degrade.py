"""degrade: every mask keeps ~r, is nested across r, is seeded, and spares audio padding."""

from __future__ import annotations

import numpy as np
import pytest

from associative_learning import degrade

RETAIN = (1.0, 0.75, 0.5, 0.25, 0.1)
INDICES = range(20)
N_REAL = 65  # a typical 0.65 s AudioMNIST clip, in fbank frames
IMG = np.zeros((28, 28), dtype=np.uint8)
FBANK = np.zeros((1024, 128), dtype=np.float32)


def _image_masks(kind: str, seed: int, index: int) -> dict[float, np.ndarray]:
    fn = degrade.IMAGE_MASKS[kind]
    return {r: fn(IMG, r, seed, index) for r in RETAIN}


def _audio_masks(kind: str, seed: int, index: int) -> dict[float, np.ndarray]:
    fn = degrade.AUDIO_MASKS[kind]
    return {r: fn(FBANK, N_REAL, r, seed, index) for r in RETAIN}


def _masks(kind: str, seed: int, index: int) -> dict[float, np.ndarray]:
    if kind in degrade.IMAGE_MASKS:
        return _image_masks(kind, seed, index)
    return _audio_masks(kind, seed, index)


def _retained(kind: str, keep: np.ndarray) -> float:
    if kind in degrade.IMAGE_MASKS:
        return float(keep.mean())
    return float(keep[:N_REAL].mean())  # real frames only; counts bins too, for `freq`


ALL = (*degrade.IMAGE_MASKS, *degrade.AUDIO_MASKS)


def test_all_degradations_are_registered():
    assert set(ALL) == {"patch", "occlusion", "pixel", "time", "truncation", "freq"}
    assert set(degrade.IMAGE_KINDS) == {"patch", "occlusion", "pixel", "noise"}


@pytest.mark.parametrize("kind", ALL)
def test_retained_fraction_is_about_r(kind):
    # Tolerance covers rounding to whole units (4x4 patches, 4-frame chunks, square sides).
    for i in INDICES:
        for r, keep in _masks(kind, 0, i).items():
            assert keep.dtype == bool
            assert _retained(kind, keep) == pytest.approx(r, abs=0.06), (kind, r, i)


@pytest.mark.parametrize("kind", ALL)
def test_masks_are_nested_across_r(kind):
    for i in INDICES:
        masks = _masks(kind, 3, i)
        levels = sorted(masks)
        for lo, hi in zip(levels, levels[1:], strict=False):
            # Everything kept at the smaller r is also kept at the larger r.
            assert not (masks[lo] & ~masks[hi]).any(), (kind, lo, hi, i)


@pytest.mark.parametrize("kind", ALL)
def test_same_seed_same_mask(kind):
    for i in INDICES:
        a, b = _masks(kind, 7, i), _masks(kind, 7, i)
        for r in RETAIN:
            np.testing.assert_array_equal(a[r], b[r])


@pytest.mark.parametrize("kind", ("patch", "occlusion", "pixel", "time", "freq"))
def test_random_masks_depend_on_seed(kind):
    differs = any(
        not np.array_equal(_masks(kind, 0, i)[0.5], _masks(kind, 1, i)[0.5])
        for i in INDICES
    )
    assert differs


@pytest.mark.parametrize("kind", tuple(degrade.AUDIO_MASKS))
def test_audio_padding_is_untouched(kind):
    for i in INDICES:
        for keep in _masks(kind, 0, i).values():
            assert keep[N_REAL:].all()


def test_occlusion_is_one_contiguous_square():
    keep = degrade.occlusion_mask(IMG, 0.5, 0, 4)
    rows = np.where(~keep.all(axis=1))[0]
    cols = np.where(~keep.all(axis=0))[0]
    assert len(rows) == len(cols) == round(28 * np.sqrt(0.5))
    assert (~keep).sum() == len(rows) * len(cols)  # a filled rectangle, no holes


def test_truncation_keeps_a_prefix():
    keep = degrade.truncation_mask(FBANK, N_REAL, 0.5, 0, 0)
    frames = keep[:N_REAL, 0]
    n = int(frames.sum())
    assert frames[:n].all() and not frames[n:].any()


@pytest.mark.parametrize("kind", tuple(degrade.AUDIO_MASKS))
def test_fbank_transform_fills_only_masked_frames(kind):
    import torch

    rng = np.random.default_rng(0)
    values = torch.from_numpy(rng.standard_normal((2, 1024, 128)).astype(np.float32))
    fill = np.full(128, 9.0, dtype=np.float32)
    out = degrade.fbank_mask_transform(0.5, fill, 0, kind=kind)(
        values.clone(), [(N_REAL - 1) * 160 + 400] * 2, [0, 1],
    ).numpy()
    for b in range(2):
        keep = degrade.AUDIO_MASKS[kind](FBANK, N_REAL, 0.5, 0, b)
        np.testing.assert_array_equal(out[b][keep], values.numpy()[b][keep])
        assert (out[b][~keep] == 9.0).all()
