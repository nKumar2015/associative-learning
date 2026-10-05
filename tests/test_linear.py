"""baselines.linear: the degradation-trained ridge map, on synthetic embeddings."""

from __future__ import annotations

import numpy as np

from associative_learning import config, prep
from associative_learning.baselines import linear

D = config.EMBEDDING_DIM
K = config.NUM_DIGITS


def _clean(n_per: int, offset: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Class c points along axis offset + c, plus a shared bias and small noise."""
    y = np.repeat(np.arange(K), n_per)
    x = 0.05 * rng.standard_normal((len(y), D)) + 3.0
    x[np.arange(len(y)), offset + y] += 1.0
    return x, y


def test_degtrained_uses_clean_means_and_recovers_digits():
    rng = np.random.default_rng(0)
    Xi, yi = _clean(50, 0, rng)
    Ya, ya = _clean(50, K, rng)
    # "Degradation": a constant shift of the cue, as a fill would cause.
    Xi_deg, Ya_deg = Xi + 0.5, Ya - 0.5
    maps = linear.fit_degtrained_maps(Xi_deg, yi, Ya_deg, ya, Xi, yi, Ya, ya)

    p = prep.fit_prep(Xi, Ya)
    np.testing.assert_allclose(maps.mu_image, p.image_mean)
    np.testing.assert_allclose(maps.mu_audio, p.audio_mean)

    C_a = linear.centroids(prep.apply_prep(Ya, p.audio_mean), ya)
    C_i = linear.centroids(prep.apply_prep(Xi, p.image_mean), yi)
    assert linear.nearest_centroid_acc(maps.predict_i2a(Xi_deg), C_a, yi) == 1.0
    assert linear.nearest_centroid_acc(maps.predict_a2i(Ya_deg), C_i, ya) == 1.0
