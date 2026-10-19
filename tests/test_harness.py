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
    targets = harness.make_targets(
        image_clean, image_y, audio_clean, audio_y, image_clean, audio_clean,
    )
    return harness.TestCues(
        image_y=image_y,
        audio_y=audio_y,
        image_clean=image_clean,
        audio_clean=audio_clean,
        image_degraded={
            ("patch", 1.0, "none"): image_clean,
            ("patch", 0.5, "none"): np.zeros_like(image_clean),
        },
        audio_degraded={
            ("time", 1.0, "none"): audio_clean,
            ("time", 0.5, "none"): np.zeros_like(audio_clean),
        },
        retain=(1.0, 0.5),
        **targets,
    )


def test_score_rows_cover_every_level_direction_metric():
    rows = harness.score(_cues(), _Identity())
    keys = {(r["degradation"], r["r"], r["impute"], r["direction"], r["metric"]) for r in rows}
    assert len(rows) == len(keys) == 2 * 2 * 2
    assert {r["metric"] for r in rows} == {"centroid", "nn"}
    assert {r["direction"] for r in rows} == {"img2aud", "aud2img"}
    # Each direction is scored on its cue modality's degradation.
    assert {(r["direction"], r["degradation"]) for r in rows} == {
        ("img2aud", "patch"), ("aud2img", "time"),
    }


def test_unknown_degradation_is_rejected():
    with pytest.raises(ValueError, match="image degradations"):
        harness.check_degradations({"image": ("blur",), "audio": ("time",)})
    with pytest.raises(ValueError, match="audio degradations"):
        harness.check_degradations({"image": ("patch",), "audio": ("patch",)})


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
