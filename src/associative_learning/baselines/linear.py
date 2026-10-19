"""Ridge linear map between the two prepared embedding spaces.

Protocol matches `experiments/alignment_study.py`: mean-centre per modality
with train statistics, L2-normalise (`prep`), fit on label-matched train pairs.
`LinearMaps` is a harness method (see `harness`): it maps a raw cue to the
other modality's prepared space, and the harness does the scoring.

Two variants, scored by the harness on identical cues:

* `linear_clean` (`fit_maps`): fitted on clean train pairs only. A static map
  has no mechanism for partial cues; imputation of the masked input (see
  `degrade`) is all it gets.
* `linear_degtrained` (`fit_degtrained_maps`): fitted on degraded, re-encoded
  TRAIN cues mapped to clean label-matched targets, so it has seen the kinds
  of degradation it is tested on. This is the fair bar for the core.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import config, prep

CHANCE = 1.0 / config.NUM_DIGITS
N_PAIRS = 20_000
RIDGE_LAM = 10.0


def paired(
    X: np.ndarray,
    yx: np.ndarray,
    Y: np.ndarray,
    yy: np.ndarray,
    n: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Label-mediated pairs: a random image matched to a random same-digit clip."""
    by_x = [np.where(yx == d)[0] for d in range(config.NUM_DIGITS)]
    by_y = [np.where(yy == d)[0] for d in range(config.NUM_DIGITS)]
    digits = rng.integers(config.NUM_DIGITS, size=n)
    ix = np.array([rng.choice(by_x[d]) for d in digits])
    iy = np.array([rng.choice(by_y[d]) for d in digits])
    return X[ix], Y[iy]


def fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float = RIDGE_LAM) -> np.ndarray:
    """Solve (X'X + λI) W = X'Y. X, Y are (N, D)."""
    d = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ Y)


def centroids(X: np.ndarray, y: np.ndarray, k: int = config.NUM_DIGITS) -> np.ndarray:
    """L2-normalised class centroids of already-prepped X."""
    C = np.stack([X[y == d].mean(axis=0) for d in range(k)])
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    return C


def nearest_centroid_acc(Xte: np.ndarray, C: np.ndarray, yte: np.ndarray) -> float:
    pred = (Xte @ C.T).argmax(1)
    return float((pred == yte).mean())


def trivial_floor(yte: np.ndarray, n_classes: int = config.NUM_DIGITS) -> dict[str, float]:
    """Scores obtainable without looking at the cue.

    `chance` is uniform 1/K. `majority` / `no_cue` is always predicting the
    most common test class (the class-prior floor from TODO 6.7).
    """
    counts = np.bincount(yte.astype(int), minlength=n_classes)
    majority = float(counts.max() / len(yte))
    return {"chance": 1.0 / n_classes, "majority": majority, "no_cue": majority}


@dataclass
class LinearMaps:
    """Harness method: raw embedding of one modality -> prepared other modality."""

    mu_image: np.ndarray
    mu_audio: np.ndarray
    W_i2a: np.ndarray
    W_a2i: np.ndarray

    def predict_i2a(self, raw_image: np.ndarray) -> np.ndarray:
        return _prep64(raw_image, self.mu_image) @ self.W_i2a

    def predict_a2i(self, raw_audio: np.ndarray) -> np.ndarray:
        return _prep64(raw_audio, self.mu_audio) @ self.W_a2i


def _prep64(x: np.ndarray, mu: np.ndarray) -> np.ndarray:
    # float64, as before the move to `prep.py`; float32 shifts values by ~1e-6.
    return prep.apply_prep(x.astype(np.float64), mu)


def fit_maps(
    Xi: np.ndarray,
    yi: np.ndarray,
    Ya: np.ndarray,
    ya: np.ndarray,
    n_pairs: int = N_PAIRS,
    lam: float = RIDGE_LAM,
    seed: int = 0,
) -> LinearMaps:
    """Fit both directions on clean train embeddings."""
    p = prep.fit_prep(Xi.astype(np.float64), Ya.astype(np.float64))
    Xi_n = prep.apply_prep(Xi.astype(np.float64), p.image_mean)
    Ya_n = prep.apply_prep(Ya.astype(np.float64), p.audio_mean)
    rng = np.random.default_rng(seed)
    px, py = paired(Xi_n, yi, Ya_n, ya, n_pairs, rng)
    return LinearMaps(
        mu_image=p.image_mean,
        mu_audio=p.audio_mean,
        W_i2a=fit_ridge(px, py, lam),
        W_a2i=fit_ridge(py, px, lam),
    )


def fit_degtrained_maps(
    Xi_deg: np.ndarray,
    yi_deg: np.ndarray,
    Ya_deg: np.ndarray,
    ya_deg: np.ndarray,
    Xi: np.ndarray,
    yi: np.ndarray,
    Ya: np.ndarray,
    ya: np.ndarray,
    lam: float = RIDGE_LAM,
    seed: int = 0,
) -> LinearMaps:
    """Fit both directions from degraded train cues to clean train targets.

    `X*_deg` are raw degraded TRAIN embeddings (any mix of levels and fills);
    `Xi` / `Ya` are the clean train sets. Cues are prepped with the CLEAN train
    means, exactly as test cues are, and each pair is a cue plus a random clean
    same-digit item of the other modality (`paired`).
    """
    p = prep.fit_prep(Xi.astype(np.float64), Ya.astype(np.float64))
    Xi_n = prep.apply_prep(Xi.astype(np.float64), p.image_mean)
    Ya_n = prep.apply_prep(Ya.astype(np.float64), p.audio_mean)
    Xi_deg_n = prep.apply_prep(Xi_deg.astype(np.float64), p.image_mean)
    Ya_deg_n = prep.apply_prep(Ya_deg.astype(np.float64), p.audio_mean)
    rng = np.random.default_rng(seed)
    ci, ta = paired(Xi_deg_n, yi_deg, Ya_n, ya, max(N_PAIRS, len(Xi_deg_n)), rng)
    ca, ti = paired(Ya_deg_n, ya_deg, Xi_n, yi, max(N_PAIRS, len(Ya_deg_n)), rng)
    return LinearMaps(
        mu_image=p.image_mean,
        mu_audio=p.audio_mean,
        W_i2a=fit_ridge(ci, ta, lam),
        W_a2i=fit_ridge(ca, ti, lam),
    )
