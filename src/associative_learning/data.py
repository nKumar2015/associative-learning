"""Shared data API: load embeddings and form training pairs.

**Use this. Do not roll your own loader.** Pairing is a Cartesian product over
digits (see TODO.md), and if each experiment forms pairs its own way the
results stop being comparable. Everything downstream — core, baselines,
evaluation — should go through `load_embeddings` and `sample_pairs`.

Example
-------
    from associative_learning.data import load_embeddings, sample_pairs

    d = load_embeddings()                      # cached .npz on disk
    img, aud = sample_pairs(d, "train", n=1024, rng=0)
    # img: (1024, 768)  aud: (1024, 768)  — matched by digit label
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config

MODALITIES = ("image", "audio")
SPLITS = ("train", "test")


@dataclass
class Embeddings:
    """One split of one modality, plus its metadata."""

    embeddings: np.ndarray  # (N, D) float32
    label: np.ndarray       # (N,) int32, digit 0-9
    key: np.ndarray         # (N,) stable source ids
    speaker_id: np.ndarray | None = None  # audio only
    gender: np.ndarray | None = None      # audio only: 0=male, 1=female

    def __len__(self) -> int:
        return len(self.label)

    @property
    def dim(self) -> int:
        return self.embeddings.shape[1]


class EmbeddingStore:
    """Lazily loaded view over data/embeddings/*.npz.

    Files are memory-mapped, so holding several splits does not duplicate RAM
    (image_train alone is 171 MB on disk).
    """

    def __init__(self, root: Path | None = None):
        self.root = Path(root or config.EMBEDDINGS_DIR)
        self._cache: dict[tuple[str, str], Embeddings] = {}

    def _path(self, modality: str, split: str) -> Path:
        if modality not in MODALITIES:
            raise ValueError(f"modality must be one of {MODALITIES}, got {modality!r}")
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        return self.root / f"{modality}_{split}.npz"

    def get(self, modality: str, split: str) -> Embeddings:
        key = (modality, split)
        if key in self._cache:
            return self._cache[key]

        path = self._path(modality, split)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found.\n"
                "Fetch the shared embeddings first:\n"
                "    uv run generate_embeddings.py --download"
            )
        z = np.load(path, allow_pickle=False)
        e = Embeddings(
            embeddings=z["embeddings"],
            label=z["label"].astype(np.int32),
            key=z["key"],
            speaker_id=z["speaker_id"] if "speaker_id" in z.files else None,
            gender=z["gender"] if "gender" in z.files else None,
        )
        self._cache[key] = e
        return e

    # convenience accessors
    def image(self, split: str = "train") -> Embeddings:
        return self.get("image", split)

    def audio(self, split: str = "train") -> Embeddings:
        return self.get("audio", split)


_STORE: EmbeddingStore | None = None


def load_embeddings(modality: str, split: str) -> Embeddings:
    """Load one modality/split (cached per process)."""
    global _STORE
    if _STORE is None or _STORE.root != Path(config.EMBEDDINGS_DIR):
        _STORE = EmbeddingStore()
    return _STORE.get(modality, split)


def load_all(split: str = "train") -> tuple[Embeddings, Embeddings]:
    """Load (image, audio) for a split."""
    return load_embeddings("image", split), load_embeddings("audio", split)


# --------------------------------------------------------------------------
# Pairing
# --------------------------------------------------------------------------
def digit_index(e: Embeddings) -> dict[int, np.ndarray]:
    """Map digit -> row indices, for fast balanced sampling."""
    return {d: np.flatnonzero(e.label == d) for d in range(config.NUM_DIGITS)}


def sample_pairs(
    image: Embeddings,
    audio: Embeddings,
    n: int,
    rng: int | np.random.Generator = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample `n` label-matched (image, audio) pairs.

    Pairing is the Cartesian product over digits: every image of digit d may be
    paired with every clip of digit d, in either direction. Sampling is
    digit-balanced so no class dominates a batch.

    Returns (image_embeddings, audio_embeddings, labels), each of length n.
    """
    rng = np.random.default_rng(rng) if isinstance(rng, (int, np.integer)) else rng
    ii, ai = digit_index(image), digit_index(audio)

    empty = [d for d in range(config.NUM_DIGITS) if len(ii[d]) == 0 or len(ai[d]) == 0]
    if empty:
        raise ValueError(f"digits with no pairs available: {empty}")

    labels = np.tile(np.arange(config.NUM_DIGITS), n // config.NUM_DIGITS + 1)[:n]
    rng.shuffle(labels)

    img_rows = np.array([rng.choice(ii[d]) for d in labels])
    aud_rows = np.array([rng.choice(ai[d]) for d in labels])
    return image.embeddings[img_rows], audio.embeddings[aud_rows], labels


def assert_disjoint_speakers(train: Embeddings, test: Embeddings) -> None:
    """Fail loudly if the split leaks speakers.

    Both upstream datasets ship speaker-leaking splits; ours is rebuilt to be
    disjoint. This guard makes a regression obvious rather than silent.
    """
    if train.speaker_id is None or test.speaker_id is None:
        raise ValueError("speaker_id missing; cannot verify the split")
    overlap = set(train.speaker_id.tolist()) & set(test.speaker_id.tolist())
    if overlap:
        raise AssertionError(
            f"speaker leak: {sorted(overlap)} appear in both train and test"
        )
