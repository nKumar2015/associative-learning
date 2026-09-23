"""Dataset loading and speaker-disjoint split construction.

Both upstream splits leak speakers — every FSDD speaker appears in train and
test, and AudioMNIST's shipped test set is only 1/12 female. We therefore
discard the shipped splits and build our own: speaker-disjoint AND
gender-balanced, so a gender-generalization claim is actually testable.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

from . import config

GENDER_MALE, GENDER_FEMALE = 0, 1


@dataclass
class Sample:
    """One embedding-to-be, with provenance."""

    key: str  # stable unique id, e.g. "mnist:train:42" or "amnist:33_4_0"
    label: int
    speaker_id: str | None  # audio only
    gender: int | None      # audio only
    payload: bytes          # PNG or WAV bytes


# --------------------------------------------------------------------------
# MNIST images
# --------------------------------------------------------------------------
def load_mnist(split: str) -> list[Sample]:
    """Load MNIST images. `split` is 'train' or 'test' (upstream split)."""
    import pyarrow.parquet as pq

    path = config.RAW_IMAGES_DIR / "mnist" / f"{split}-00000-of-00001.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run the dataset download stage first."
        )
    table = pq.read_table(path, columns=["image", "label"])
    images = table.column("image").to_pylist()
    labels = table.column("label").to_pylist()
    return [
        Sample(
            key=f"mnist:{split}:{i}",
            label=int(lab),
            speaker_id=None,
            gender=None,
            payload=img["bytes"],
        )
        for i, (img, lab) in enumerate(zip(images, labels))
    ]


# --------------------------------------------------------------------------
# AudioMNIST audio
# --------------------------------------------------------------------------
def load_audiomnist() -> list[Sample]:
    """Load all AudioMNIST clips from cached parquet."""
    import pyarrow.parquet as pq

    paths = sorted((config.RAW_AUDIO_DIR / "audiomnist").glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"No AudioMNIST parquet under {config.RAW_AUDIO_DIR / 'audiomnist'}. "
            "Run the dataset download stage first."
        )
    samples: list[Sample] = []
    for path in paths:
        table = pq.read_table(
            path, columns=["speaker_id", "audio", "digit", "gender"]
        )
        cols = table.to_pydict()
        for spk, audio, digit, gender in zip(
            cols["speaker_id"], cols["audio"], cols["digit"], cols["gender"]
        ):
            samples.append(
                Sample(
                    key=f"amnist:{spk}:{digit}:{len(samples)}",
                    label=int(digit),
                    speaker_id=str(spk),
                    gender=int(gender),
                    payload=audio["bytes"],
                )
            )
    return samples


# --------------------------------------------------------------------------
# Speaker-disjoint, gender-balanced split
# --------------------------------------------------------------------------
def choose_test_speakers(
    samples: list[Sample], n_test: int, seed: int = 0
) -> tuple[list[str], list[str]]:
    """Pick `n_test` speakers for test, balanced male/female.

    Returns (train_speakers, test_speakers).
    """
    by_speaker_gender: dict[str, int] = {}
    for s in samples:
        if s.speaker_id is not None:
            by_speaker_gender[s.speaker_id] = int(s.gender)

    males = sorted(sp for sp, g in by_speaker_gender.items() if g == GENDER_MALE)
    females = sorted(sp for sp, g in by_speaker_gender.items() if g == GENDER_FEMALE)

    n_female = min(len(females), n_test // 2)
    n_male = min(len(males), n_test - n_female)
    # if one side is short, backfill from the other
    deficit = n_test - (n_male + n_female)
    if deficit > 0:
        spare = [s for s in males if s not in males[:n_male]]
        n_male = min(len(males), n_male + deficit)

    rng = random.Random(seed)
    rng.shuffle(males)
    rng.shuffle(females)
    test = sorted(males[:n_male] + females[:n_female])
    if len(test) != n_test:
        raise ValueError(
            f"Could not select {n_test} test speakers (got {len(test)})."
        )
    train = sorted(set(by_speaker_gender) - set(test))
    return train, test


def partition_audio(
    samples: list[Sample], train_speakers: list[str], test_speakers: list[str]
) -> tuple[list[Sample], list[Sample]]:
    tr, te = set(train_speakers), set(test_speakers)
    train = [s for s in samples if s.speaker_id in tr]
    test = [s for s in samples if s.speaker_id in te]
    return train, test


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------
def fingerprint(samples: list[Sample]) -> str:
    """Stable content hash over sample keys, for manifest validation."""
    h = hashlib.sha256()
    for s in samples:
        h.update(s.key.encode())
        h.update(str(s.label).encode())
    return h.hexdigest()[:16]


def describe_split(
    train: list[Sample], test: list[Sample], name: str
) -> dict:
    def gender_counts(xs: list[Sample]) -> dict[str, int]:
        males = sum(1 for s in xs if s.gender == GENDER_MALE)
        females = sum(1 for s in xs if s.gender == GENDER_FEMALE)
        return {"male": males, "female": females}

    def label_counts(xs: list[Sample]) -> dict[str, int]:
        counts = {}
        for s in xs:
            counts[str(s.label)] = counts.get(str(s.label), 0) + 1
        return dict(sorted(counts.items()))

    return {
        "name": name,
        "n_samples": len(train) + len(test),
        "train": {
            "n_samples": len(train),
            "n_speakers": len({s.speaker_id for s in train if s.speaker_id}),
            "gender_counts": gender_counts(train),
            "label_counts": label_counts(train),
        },
        "test": {
            "n_samples": len(test),
            "n_speakers": len({s.speaker_id for s in test if s.speaker_id}),
            "gender_counts": gender_counts(test),
            "label_counts": label_counts(test),
            "speakers": sorted({s.speaker_id for s in test if s.speaker_id}),
        },
    }


def dump_split(split: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2))
