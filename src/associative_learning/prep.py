"""Input preprocessing for the symmetric core: mean-centre, then L2-normalise.

Transformer embeddings occupy a narrow cone (anisotropy), so raw cosines are
dominated by a shared component rather than content: image all-pairs cosine is
+0.66 and audio +0.87, and those internal baselines differ enough that the two
modalities are **not comparable** in raw form (TODO.md, "Cosine structure").

Centring with TRAIN statistics removes that cone and puts both modalities on the
same unit sphere, which is the protocol already validated by
`experiments/alignment_study.py`. The core clamps these prepared vectors
directly, so this must happen before they reach it.

    from associative_learning import prep

    p = prep.fit_prep(img_tr.embeddings, aud_tr.embeddings)
    x = prep.apply_prep(img_batch, p.image_mean)

Fit the means on **train only** and reuse them at test time — refitting on test
would leak the test distribution.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 1e-8


@dataclass
class Prep:
    """Per-modality centring vectors, fitted on the training split."""

    image_mean: np.ndarray  # (1, D)
    audio_mean: np.ndarray  # (1, D)


def fit_prep(train_image: np.ndarray, train_audio: np.ndarray) -> Prep:
    """Fit per-modality means on TRAIN embeddings (float64 accumulation)."""

    def mean(x: np.ndarray) -> np.ndarray:
        m = x.astype(np.float64).mean(axis=0, keepdims=True)
        return m.astype(x.dtype)

    return Prep(image_mean=mean(train_image), audio_mean=mean(train_audio))


def apply_prep(x: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Subtract `mean`, then L2-normalise each row.

    Rows that are exactly the mean (zero residual) are left as zeros rather than
    divided by ~0 — the caller should treat those as degenerate, not unit-norm.
    """
    y = x - mean
    norm = np.linalg.norm(y, axis=1, keepdims=True)
    return y / np.maximum(norm, EPS)
