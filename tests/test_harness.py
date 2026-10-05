"""harness.score: the method-agnostic scoring step, on synthetic cues."""

from __future__ import annotations

import numpy as np
import pytest

from associative_learning import config, harness

D = config.EMBEDDING_DIM
K = config.NUM_DIGITS


def _class_vectors(y: np.ndarray) -> np.ndarray:
    """Row i points along axis y[i]: a perfectly separable embedding."""
    x = np.zeros((len(y), D))
    x[np.arange(len(y)), y] = 1.0
    return x


class _Identity:
    """Fake method: the raw cue already sits in the target's prepped space."""

    def predict_i2a(self, raw_image_emb):
        return raw_image_emb

    def predict_a2i(self, raw_audio_emb):
        return raw_audio_emb


def _cues() -> harness.TestCues:
    image_y = np.repeat(np.arange(K), 3)
    audio_y = np.repeat(np.arange(K), 2)
    image_clean = _class_vectors(image_y)
    audio_clean = _class_vectors(audio_y)
    blank = (np.zeros_like(image_clean), np.zeros_like(audio_clean))
    targets = harness.make_targets(
        image_clean, image_y, audio_clean, audio_y, image_clean, audio_clean,
    )
    return harness.TestCues(
        image_y=image_y,
        audio_y=audio_y,
        image_clean=image_clean,
        audio_clean=audio_clean,
        degraded={(1.0, "none"): (image_clean, audio_clean), (0.5, "none"): blank},
        retain=(1.0, 0.5),
        **targets,
    )


def test_score_rows_cover_every_level_direction_metric():
    rows = harness.score(_cues(), _Identity())
    keys = {(r["r"], r["impute"], r["direction"], r["metric"]) for r in rows}
    assert len(rows) == len(keys) == 2 * 2 * 2
    assert {r["metric"] for r in rows} == {"centroid", "nn"}
    assert {r["direction"] for r in rows} == {"img2aud", "aud2img"}


def test_score_full_and_empty_cues():
    rows = harness.score(_cues(), _Identity())
    acc = {(r["r"], r["direction"], r["metric"]): r["acc"] for r in rows}
    # Separable clean cues: both metrics retrieve the right digit.
    for direction in ("img2aud", "aud2img"):
        for metric in ("centroid", "nn"):
            assert acc[(1.0, direction, metric)] == 1.0
    # Zero cues carry no information: every query ties onto class 0.
    for direction in ("img2aud", "aud2img"):
        for metric in ("centroid", "nn"):
            assert acc[(0.5, direction, metric)] == pytest.approx(1.0 / K)


def test_score_rejects_wrong_output_shape():
    class Bad(_Identity):
        def predict_i2a(self, raw_image_emb):
            return raw_image_emb[:, : D // 2]

    with pytest.raises(ValueError, match="predict_i2a"):
        harness.score(_cues(), Bad())


def test_score_within_scores_own_modality():
    rows = harness.score_within(_cues())
    acc = {(r["r"], r["direction"], r["metric"]): r["acc"] for r in rows}
    assert {r["direction"] for r in rows} == {"img2img", "aud2aud"}
    assert len(rows) == 2 * 2 * 2
    # Clean cues: centroid is exact, and leave-one-out NN still finds a same-digit item.
    for direction in ("img2img", "aud2aud"):
        for metric in ("centroid", "nn"):
            assert acc[(1.0, direction, metric)] == 1.0


def test_nn_loo_excludes_the_query_itself():
    # Each item's only same-label neighbour is itself: LOO must score 0, not 1.
    y = np.arange(K)
    x = _class_vectors(y)
    assert harness.nn_accuracy_loo(x, x, y) == 0.0
