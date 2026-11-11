"""baselines.infonce: loss, positives, decode contract and recovery, on synthetic data."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from associative_learning import config, prep
from associative_learning.baselines import infonce, linear
from associative_learning.eqprop import retrieval_accuracy

D = config.EMBEDDING_DIM
K = config.NUM_DIGITS
# Per-dim shift; after centring + L2 it is ~1.4x the class signal, like a strong fill.
SHIFT = 0.05
SMALL = dict(dim=16, hidden=32, steps=150, batch=64, bank_size=300, log_every=50)


def _clean(n_per: int, offset: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Class c points along axis offset + c, plus a shared bias and small noise."""
    y = np.repeat(np.arange(K), n_per)
    x = 0.03 * rng.standard_normal((len(y), D)) + 3.0
    x[np.arange(len(y)), offset + y] += 1.0
    return x.astype(np.float32), y


def _accs(model, Xi_te, yi_te, Ya_te, ya_te, Xi, yi, Ya, ya) -> dict[str, float]:
    p = prep.fit_prep(Xi, Ya)
    C_i = linear.centroids(prep.apply_prep(Xi, p.image_mean), yi)
    C_a = linear.centroids(prep.apply_prep(Ya, p.audio_mean), ya)
    g_i = prep.apply_prep(Xi_te, p.image_mean)
    g_a = prep.apply_prep(Ya_te, p.audio_mean)
    i2a, a2i = model.predict_i2a(Xi_te), model.predict_a2i(Ya_te)
    return {
        "i2a_centroid": linear.nearest_centroid_acc(i2a, C_a, yi_te),
        "a2i_centroid": linear.nearest_centroid_acc(a2i, C_i, ya_te),
        "i2a_nn": retrieval_accuracy(i2a, g_a, ya_te, yi_te),
        "a2i_nn": retrieval_accuracy(a2i, g_i, yi_te, ya_te),
    }


@pytest.fixture(scope="module")
def synth():
    rng = np.random.default_rng(0)
    Xi, yi = _clean(60, 0, rng)
    Ya, ya = _clean(60, K, rng)
    Xi_te, yi_te = _clean(20, 0, rng)
    Ya_te, ya_te = _clean(20, K, rng)
    return Xi, yi, Ya, ya, Xi_te, yi_te, Ya_te, ya_te


@pytest.fixture(scope="module")
def clean_model(synth):
    Xi, yi, Ya, ya = synth[:4]
    return infonce.fit_clean(Xi, yi, Ya, ya, infonce.InfoNCEConfig(**SMALL))


# ---------------------------------------------------------------- loss ----
def _unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_loss_finite_symmetric_and_prefers_aligned():
    rng = np.random.default_rng(1)
    labels = jnp.asarray(np.repeat(np.arange(4), 4))
    # Class-structured codes: aligned in both modes (same digit -> nearby codes).
    lab_np = np.repeat(np.arange(4), 4)
    z = jnp.asarray(_unit(3.0 * np.eye(8)[lab_np] + 0.3 * rng.standard_normal((16, 8))))
    other = jnp.asarray(_unit(rng.standard_normal((16, 8))))
    log_tau = jnp.log(0.1)
    for pos in infonce.POSITIVES:
        aligned = infonce.infonce_loss(z, z, labels, log_tau, pos)
        shuffled = infonce.infonce_loss(z, other, labels, log_tau, pos)
        swapped = infonce.infonce_loss(other, z, labels, log_tau, pos)
        assert np.isfinite(float(aligned))
        assert float(aligned) < float(shuffled)
        np.testing.assert_allclose(float(shuffled), float(swapped), rtol=1e-5)


def test_label_positives_do_not_penalise_same_digit_matches():
    """Class-collapsed codes are optimal for "label"; instance-distinct ones for "diag"."""
    labels = np.repeat(np.arange(4), 4)
    collapsed = jnp.asarray(np.eye(16, dtype=np.float32)[labels])  # one code per digit
    distinct = jnp.asarray(np.eye(16, dtype=np.float32))           # one code per item
    lab, log_tau = jnp.asarray(labels), jnp.log(0.05)

    def loss(z, pos):
        return float(infonce.infonce_loss(z, z, lab, log_tau, pos))

    assert loss(collapsed, "label") < loss(distinct, "label")
    assert loss(distinct, "diag") < loss(collapsed, "diag")


def test_bad_config_rejected():
    with pytest.raises(ValueError):
        infonce.InfoNCEConfig(positives="nope")
    with pytest.raises(ValueError):
        infonce.InfoNCEConfig(decode="nope")


# ------------------------------------------------------------- method ----
def test_predictions_have_harness_shape_and_are_bank_mixtures(clean_model, synth):
    Xi_te, Ya_te = synth[4], synth[6]
    i2a = clean_model.predict_i2a(Xi_te)
    a2i = clean_model.predict_a2i(Ya_te)
    assert i2a.shape == (len(Xi_te), D) and a2i.shape == (len(Ya_te), D)
    assert np.isfinite(i2a).all() and np.isfinite(a2i).all()
    # A convex mix of unit-norm prepared bank vectors has norm <= 1.
    assert np.linalg.norm(i2a, axis=1).max() <= 1.0 + 1e-6
    assert np.linalg.norm(a2i, axis=1).max() <= 1.0 + 1e-6
    # The bank is the CLEAN train set in prepared space.
    np.testing.assert_allclose(np.linalg.norm(clean_model.bank_audio, axis=1), 1.0, atol=1e-5)


def test_clean_model_recovers_digits(clean_model, synth):
    accs = _accs(clean_model, *synth[4:], *synth[:4])
    assert min(accs.values()) > 0.9, accs
    assert clean_model.history and clean_model.history[-1]["step"] == SMALL["steps"]
    assert infonce.TAU_MIN <= clean_model.tau <= infonce.TAU_MAX


def test_ridge_decode_recovers_digits(synth):
    Xi, yi, Ya, ya = synth[:4]
    model = infonce.fit_clean(Xi, yi, Ya, ya, infonce.InfoNCEConfig(**SMALL, decode="ridge"))
    accs = _accs(model, *synth[4:], *synth[:4])
    assert min(accs.values()) > 0.9, accs


def test_degtrained_uses_clean_means_and_recovers_digits(synth):
    Xi, yi, Ya, ya = synth[:4]
    # "Degradation": a constant shift of the cue, as a fill would cause.
    model = infonce.fit_degtrained(Xi + SHIFT, yi, Ya - SHIFT, ya, Xi, yi, Ya, ya,
                                   infonce.InfoNCEConfig(**SMALL))
    p = prep.fit_prep(Xi, Ya)
    np.testing.assert_allclose(model.mu_image, p.image_mean)
    np.testing.assert_allclose(model.mu_audio, p.audio_mean)
    Xi_te, yi_te, Ya_te, ya_te = synth[4:]
    accs = _accs(model, Xi_te + SHIFT, yi_te, Ya_te - SHIFT, ya_te, Xi, yi, Ya, ya)
    assert min(accs.values()) > 0.9, accs


def test_same_seed_same_model(synth):
    Xi, yi, Ya, ya = synth[:4]
    cfg = infonce.InfoNCEConfig(**{**SMALL, "steps": 20})
    a = infonce.fit_clean(Xi, yi, Ya, ya, cfg)
    b = infonce.fit_clean(Xi, yi, Ya, ya, cfg)
    np.testing.assert_allclose(a.predict_i2a(synth[4]), b.predict_i2a(synth[4]), atol=1e-5)
