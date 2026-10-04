"""Tests for the core input preprocessing (mean-centre + L2-normalise)."""

from __future__ import annotations

import numpy as np

from associative_learning import prep


def test_apply_prep_produces_unit_norm_rows():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 16)).astype(np.float32)
    mean = x.mean(axis=0, keepdims=True)
    y = prep.apply_prep(x, mean)
    norms = np.linalg.norm(y, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_zero_residual_rows_do_not_divide_by_zero():
    # A row equal to the mean has no direction; it must stay finite, not NaN.
    mean = np.ones((1, 4), dtype=np.float32)
    y = prep.apply_prep(mean.copy(), mean)
    assert np.isfinite(y).all()
    assert np.allclose(y, 0.0)


def test_fit_prep_uses_train_statistics_only():
    # Test-time centring must use the train mean, not refit on test.
    rng = np.random.default_rng(0)
    train = rng.normal(loc=5.0, size=(100, 8)).astype(np.float32)
    test = rng.normal(loc=50.0, size=(100, 8)).astype(np.float32)
    p = prep.fit_prep(train, test)
    assert np.allclose(p.image_mean, train.mean(axis=0, keepdims=True), atol=1e-5)

    y = prep.apply_prep(test, p.image_mean)
    # Centred by the train mean, so the test residual is dominated by the shift,
    # not zeroed out.
    assert np.linalg.norm(y, axis=1).min() > 0.5


def test_prep_removes_shared_anisotropy_component():
    # Two clusters with a large shared offset should become near-orthogonal
    # after centring (this is why we centre before comparing cosines).
    rng = np.random.default_rng(0)
    cone = np.ones((1, 8)) * 3.0
    x = np.concatenate([cone + rng.normal(size=(20, 8)),
                        cone + rng.normal(size=(20, 8))]).astype(np.float32)
    mean = x.mean(axis=0, keepdims=True)
    y = prep.apply_prep(x, mean)
    # All-pairs mean cosine is ~1 for the raw cone and ~0 after centring.
    gram = y @ y.T
    off = gram[~np.eye(len(y), dtype=bool)]
    assert abs(float(off.mean())) < 0.5
