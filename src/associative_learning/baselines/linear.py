"""Ridge linear map + nearest-centroid retrieval.

Protocol matches `experiments/alignment_study.py`: mean-centre per modality
with train statistics, L2-normalise, fit on label-matched train pairs, score
mapped test vectors against train-set target centroids.

A static linear map has no mechanism for partial cues; imputation of the
masked input (see `degrade`) is what makes this a fair degraded-cue baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import config

CHANCE = 1.0 / config.NUM_DIGITS
N_PAIRS = 20_000
RIDGE_LAM = 10.0


def fit_prep(train_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre with the train mean and L2-normalise. Returns (normalised, mean)."""
    mu = train_x.mean(axis=0, keepdims=True)
    return apply_prep(train_x, mu), mu


def apply_prep(x: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Apply a previously fitted train-mean centre + L2-normalise."""
    a = x.astype(np.float64, copy=False) - mu
    n = np.linalg.norm(a, axis=1, keepdims=True)
    np.maximum(n, 1e-8, out=n)
    return a / n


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
    mu_image: np.ndarray
    mu_audio: np.ndarray
    W_i2a: np.ndarray
    W_a2i: np.ndarray
    C_image: np.ndarray
    C_audio: np.ndarray

    def score_i2a(self, X_image: np.ndarray, y: np.ndarray) -> float:
        mapped = apply_prep(X_image, self.mu_image) @ self.W_i2a
        return nearest_centroid_acc(mapped, self.C_audio, y)

    def score_a2i(self, X_audio: np.ndarray, y: np.ndarray) -> float:
        mapped = apply_prep(X_audio, self.mu_audio) @ self.W_a2i
        return nearest_centroid_acc(mapped, self.C_image, y)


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
    Xi_n, mu_i = fit_prep(Xi)
    Ya_n, mu_a = fit_prep(Ya)
    rng = np.random.default_rng(seed)
    px, py = paired(Xi_n, yi, Ya_n, ya, n_pairs, rng)
    return LinearMaps(
        mu_image=mu_i,
        mu_audio=mu_a,
        W_i2a=fit_ridge(px, py, lam),
        W_a2i=fit_ridge(py, px, lam),
        C_image=centroids(Xi_n, yi),
        C_audio=centroids(Ya_n, ya),
    )
