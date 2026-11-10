"""Degradation harness — starter skeleton (workstream B).

Runs end-to-end on fake data with only numpy installed:

    python degradation_harness.py

Then swap the three `TODO(repo)` spots for the real thing:
  1. `encode_images` / `encode_audio_mel`  -> the repo's frozen ViT / AST encode functions
     (reuse generate_embeddings.py's code, do NOT rewrite the pooling).
  2. `load_raw_split`                      -> raw MNIST pixels + AudioMNIST waveforms, using
     the repo's speaker-disjoint split (associative_learning.data / config).
  3. `fit_model`                           -> the core (A) or a baseline (D). A ridge map is
     included as a stand-in so the curves are not empty.

Design rule for every degradation function:
    f(x, retained, rng) -> degraded x
    `retained` in [0, 1] is the fraction of the cue that survives. 1.0 must return x unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

# ---------------------------------------------------------------------------
# 1. Degradation functions — images (28x28 float in [0, 1], MNIST background = 0)
# ---------------------------------------------------------------------------


def img_patch_mask(x: np.ndarray, retained: float, rng: np.random.Generator, patch: int = 4) -> np.ndarray:
    """Split into patch x patch tiles (7x7 grid for MNIST) and keep a random `retained` fraction."""
    h, w = x.shape
    gh, gw = h // patch, w // patch
    n_keep = int(round(retained * gh * gw))
    keep = np.zeros(gh * gw, dtype=bool)
    keep[rng.choice(gh * gw, n_keep, replace=False)] = True
    mask = np.kron(keep.reshape(gh, gw), np.ones((patch, patch), dtype=bool))
    return np.where(mask, x, 0.0)


def img_occlusion(x: np.ndarray, retained: float, rng: np.random.Generator) -> np.ndarray:
    """One solid block sliding in from a random side (top/bottom/left/right) until it has
    hidden (1 - retained) of the digit's INK, not of the image area.

    Measuring area was wrong for MNIST: the digit sits in the centre, so a block covering
    50% of the area wiped out ~100% of the digit.
    """
    if retained >= 1.0:
        return x.copy()
    side = rng.integers(4)
    img = np.rot90(x, side)  # rotate so the block always enters from the top
    ink_per_row = np.cumsum(img.sum(axis=1))
    total = ink_per_row[-1]
    if total == 0:
        return x.copy()
    target = (1.0 - retained) * total
    i = int(np.searchsorted(ink_per_row, target))  # covering rows 0..i reaches the target
    below = ink_per_row[i - 1] if i > 0 else 0.0
    rows = i + 1 if ink_per_row[i] - target < target - below else i  # whichever is closer
    out = img.copy()
    out[:rows] = 0.0
    return np.rot90(out, -side)


def ink_retained(clean: np.ndarray, degraded: np.ndarray) -> float:
    """Fraction of the digit's stroke intensity that survived (use this to check every method)."""
    return float(np.minimum(clean, degraded).sum() / (clean.sum() + 1e-8))


def img_pixel_dropout(x: np.ndarray, retained: float, rng: np.random.Generator) -> np.ndarray:
    """Each pixel survives independently with probability `retained`."""
    return np.where(rng.random(x.shape) < retained, x, 0.0)


def img_noise(x: np.ndarray, retained: float, rng: np.random.Generator) -> np.ndarray:
    """Signal/noise mix: retained=1 is clean, retained=0 is pure noise.

    Interpretation choice (write it up): `retained` is the signal weight in
    sqrt(r)*x + sqrt(1-r)*noise, so signal power fraction = r.
    """
    noise = rng.normal(x.mean(), x.std() + 1e-8, size=x.shape)
    return np.clip(np.sqrt(retained) * x + np.sqrt(1.0 - retained) * noise, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 2. Degradation functions — audio
#    Waveform-level: 1-D float waveform at 16 kHz (after the 48k -> 16k resample).
#    Mel-level: AST `input_values` (frames, 128 mel bins) — frequency masking only
#    makes sense here, so it runs between the feature extractor and ASTModel.
# ---------------------------------------------------------------------------


def aud_truncate(wav: np.ndarray, retained: float, rng: np.random.Generator) -> np.ndarray:
    """Keep the first `retained` fraction of the clip.

    NOTE: the clip gets shorter, so the AST padding mask must use the *new* length
    (the repo masks padding by true clip length — see TODO.md "Audio padding").
    """
    n = max(1, int(round(retained * len(wav))))
    return wav[:n].copy()


def aud_time_mask(wav: np.ndarray, retained: float, rng: np.random.Generator, n_chunks: int = 4) -> np.ndarray:
    """Zero out (1 - retained) of the clip as `n_chunks` random non-overlapping chunks.

    Length is unchanged, so the padding mask is unchanged.
    """
    n = len(wav)
    n_drop = int(round((1.0 - retained) * n))
    if n_drop == 0:
        return wav.copy()
    out = wav.copy()
    # Cut the clip into n_chunks equal slots and drop an equal share inside each slot.
    bounds = np.linspace(0, n, n_chunks + 1).astype(int)
    shares = np.full(n_chunks, n_drop // n_chunks)
    shares[: n_drop % n_chunks] += 1
    for (a, b), d in zip(zip(bounds[:-1], bounds[1:]), shares):
        d = min(d, b - a)
        start = rng.integers(a, b - d + 1)
        out[start : start + d] = 0.0
    return out


def mel_freq_mask(mel: np.ndarray, retained: float, rng: np.random.Generator, fill: float = 0.0) -> np.ndarray:
    """Mask one contiguous band of mel bins covering (1 - retained) of the 128 bins.

    `fill` should be what the AST feature extractor outputs for silence.
    TODO(repo): compute it once as extractor(np.zeros(16000)).input_values.mean(), not 0.0.
    """
    n_bins = mel.shape[-1]
    width = int(round((1.0 - retained) * n_bins))
    if width == 0:
        return mel.copy()
    lo = rng.integers(0, n_bins - width + 1)
    out = mel.copy()
    out[..., lo : lo + width] = fill
    return out


IMAGE_DEGRADATIONS: dict[str, Callable] = {
    "patch_mask": img_patch_mask,
    "occlusion": img_occlusion,
    "pixel_dropout": img_pixel_dropout,
    "noise": img_noise,
}
AUDIO_WAVE_DEGRADATIONS: dict[str, Callable] = {
    "truncate": aud_truncate,
    "time_mask": aud_time_mask,
}
AUDIO_MEL_DEGRADATIONS: dict[str, Callable] = {
    "freq_mask": mel_freq_mask,
}


# ---------------------------------------------------------------------------
# 3. Re-encode path: degrade RAW input, THEN run the frozen encoder.
#    The cached .npz only holds clean embeddings, so it can't be used for degraded cues.
# ---------------------------------------------------------------------------

_FAKE_PROJ = {}


def _fake_encoder(x: np.ndarray, key: str) -> np.ndarray:
    """Stand-in encoder: fixed random projection to 768-d. Delete once real encoders are wired."""
    flat = x.reshape(len(x), -1)
    if key not in _FAKE_PROJ:
        _FAKE_PROJ[key] = np.random.default_rng(0).normal(size=(flat.shape[1], 768)) / np.sqrt(flat.shape[1])
    return np.tanh(flat @ _FAKE_PROJ[key])


def encode_images(images: np.ndarray) -> np.ndarray:
    """(N, 28, 28) in [0, 1] -> (N, 768).

    TODO(repo): call the same ViT code generate_embeddings.py uses (grey -> 3-channel RGB,
    ViTImageProcessor, mean-pool last_hidden_state, NEVER pooler_output).
    """
    return _fake_encoder(images, "img")


def wave_to_mel(wavs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Waveforms -> (mel features, true lengths in samples).

    TODO(repo): ASTFeatureExtractor(16 kHz) -> input_values (N, 1024, 128).
    The stand-in just pads the waveform into a fixed (frames, 128) array.
    """
    frames, bins = 16, 128
    mels = np.zeros((len(wavs), frames, bins))
    for i, w in enumerate(wavs):
        flat = np.zeros(frames * bins)
        flat[: min(len(w), flat.size)] = w[: flat.size]
        mels[i] = flat.reshape(frames, bins)
    lengths = np.array([len(w) for w in wavs])
    return mels, lengths


def encode_audio_mel(mels: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """(N, frames, 128) + true lengths -> (N, 768).

    TODO(repo): ASTModel with the padding attention mask built from `lengths`, then masked
    mean-pool (token index = 2 + f*101 + t). Reuse the repo's function so a clean re-encode
    reproduces the cached .npz exactly.
    """
    return _fake_encoder(mels, "aud")


def encode_audio(wavs: list[np.ndarray], mel_degrade=None, retained=1.0, rng=None) -> np.ndarray:
    mels, lengths = wave_to_mel(wavs)
    if mel_degrade is not None:
        mels = np.stack([mel_degrade(m, retained, rng) for m in mels])
    return encode_audio_mel(mels, lengths)


def degrade_and_encode(modality: str, method: str, raw, retained: float, seed: int) -> np.ndarray:
    """One call = one point on a degradation curve. Seeded so every model sees identical cues."""
    rng = np.random.default_rng(seed)
    if modality == "image":
        fn = IMAGE_DEGRADATIONS[method]
        return encode_images(np.stack([fn(x, retained, rng) for x in raw]))
    if method in AUDIO_WAVE_DEGRADATIONS:
        fn = AUDIO_WAVE_DEGRADATIONS[method]
        return encode_audio([fn(w, retained, rng) for w in raw])
    return encode_audio(raw, mel_degrade=AUDIO_MEL_DEGRADATIONS[method], retained=retained, rng=rng)


# ---------------------------------------------------------------------------
# 4. Held-out protocol with leakage assertions
# ---------------------------------------------------------------------------


@dataclass
class Split:
    img_raw: np.ndarray        # (N, 28, 28)
    img_label: np.ndarray      # (N,)
    img_key: np.ndarray        # unique id per image, e.g. "mnist-train-00123"
    aud_raw: list              # list of 1-D waveforms
    aud_label: np.ndarray
    aud_key: np.ndarray        # unique id per clip
    aud_speaker: np.ndarray    # speaker_id strings ('01', '33', ...)


def assert_no_leakage(train: Split, test: Split) -> None:
    """Fail loudly if anything from test is visible in train."""
    shared_imgs = set(train.img_key) & set(test.img_key)
    assert not shared_imgs, f"{len(shared_imgs)} images in both train and test"
    shared_clips = set(train.aud_key) & set(test.aud_key)
    assert not shared_clips, f"{len(shared_clips)} clips in both train and test"
    shared_spk = set(train.aud_speaker) & set(test.aud_speaker)
    assert not shared_spk, f"speakers in both train and test: {sorted(shared_spk)}"
    # Also catch identical content under different keys (e.g. a duplicated MNIST image).
    train_hashes = {hash(x.tobytes()) for x in train.img_raw}
    dup = sum(hash(x.tobytes()) in train_hashes for x in test.img_raw)
    assert dup == 0, f"{dup} test images are pixel-identical to a train image"


def load_raw_split(which: str, n_per_digit: int = 20, seed: int = 0) -> Split:
    """TODO(repo): return raw MNIST + AudioMNIST for `which` in {"train", "test"}, using the repo's
    speaker-disjoint 48/12 split and MNIST train(60k)/test(10k). Fake data here."""
    rng = np.random.default_rng(seed + (0 if which == "train" else 1))
    speakers = [f"{i:02d}" for i in (range(1, 49) if which == "train" else range(49, 61))]
    labels = np.repeat(np.arange(10), n_per_digit)
    # Fake "digits": a class-specific template + noise, so the pipeline has signal to find.
    tmpl_rng = np.random.default_rng(123)
    img_t = tmpl_rng.random((10, 28, 28))
    aud_t = tmpl_rng.normal(size=(10, 10_000))
    imgs = np.clip(img_t[labels] + 0.3 * rng.normal(size=(len(labels), 28, 28)), 0, 1)
    wavs = [aud_t[y][: rng.integers(7000, 10_000)] + 0.3 * rng.normal(size=1) for y in labels]
    return Split(
        img_raw=imgs,
        img_label=labels,
        img_key=np.array([f"mnist-{which}-{i:05d}" for i in range(len(labels))]),
        aud_raw=wavs,
        aud_label=labels.copy(),
        aud_key=np.array([f"amnist-{which}-{i:05d}" for i in range(len(labels))]),
        aud_speaker=np.array([speakers[i % len(speakers)] for i in range(len(labels))]),
    )


# ---------------------------------------------------------------------------
# 5. Model under test (stand-in) + metric
# ---------------------------------------------------------------------------


@dataclass
class Normaliser:
    """Mean-centre + L2-normalise using TRAIN statistics only (raw cosines are meaningless)."""
    mean: np.ndarray

    def __call__(self, e: np.ndarray) -> np.ndarray:
        e = e - self.mean
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)


def fit_model(src: np.ndarray, src_y: np.ndarray, tgt: np.ndarray, tgt_y: np.ndarray, lam: float = 1.0, seed: int = 0):
    """TODO(core/baselines): replace with the EqProp core or a baseline.
    Stand-in: ridge map on digit-matched random pairs (the 0.94 linear baseline)."""
    rng = np.random.default_rng(seed)
    pair_tgt = np.array([rng.choice(np.flatnonzero(tgt_y == y)) for y in src_y])
    X, Y = src, tgt[pair_tgt]
    W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
    return lambda e: e @ W


def retrieval_accuracy(pred: np.ndarray, cue_y: np.ndarray, tgt_bank: np.ndarray, tgt_y: np.ndarray) -> float:
    """Target-modality retrieval: nearest class centroid of the CLEAN held-out target bank.
    Correct if the retrieved digit matches the cue's digit (association is label-mediated)."""
    classes = np.unique(tgt_y)
    cents = np.stack([tgt_bank[tgt_y == c].mean(0) for c in classes])
    cents /= np.linalg.norm(cents, axis=1, keepdims=True)
    pred = pred / (np.linalg.norm(pred, axis=1, keepdims=True) + 1e-8)
    return float((classes[np.argmax(pred @ cents.T, axis=1)] == cue_y).mean())


# ---------------------------------------------------------------------------
# 6. The harness: accuracy vs retained fraction, both directions
# ---------------------------------------------------------------------------

RETENTION_LEVELS = [1.0, 0.9, 0.75, 0.5, 0.25, 0.1]


def run(seed: int = 0) -> dict:
    train, test = load_raw_split("train"), load_raw_split("test")
    assert_no_leakage(train, test)

    # Clean train embeddings (in the real repo: just load the cached .npz).
    img_tr, aud_tr = encode_images(train.img_raw), encode_audio(train.aud_raw)
    norm_img, norm_aud = Normaliser(img_tr.mean(0)), Normaliser(aud_tr.mean(0))
    img_tr, aud_tr = norm_img(img_tr), norm_aud(aud_tr)

    models = {
        "img->aud": fit_model(img_tr, train.img_label, aud_tr, train.aud_label, seed=seed),
        "aud->img": fit_model(aud_tr, train.aud_label, img_tr, train.img_label, seed=seed),
    }
    # Clean held-out target banks — retrieval candidates are always UNSEEN items.
    banks = {
        "img->aud": (norm_aud(encode_audio(test.aud_raw)), test.aud_label),
        "aud->img": (norm_img(encode_images(test.img_raw)), test.img_label),
    }

    results = {}
    for direction, (modality, raw, cue_y, methods) in {
        "img->aud": ("image", test.img_raw, test.img_label, IMAGE_DEGRADATIONS),
        "aud->img": ("audio", test.aud_raw, test.aud_label, {**AUDIO_WAVE_DEGRADATIONS, **AUDIO_MEL_DEGRADATIONS}),
    }.items():
        norm = norm_img if modality == "image" else norm_aud
        for method in methods:
            curve = []
            for r in RETENTION_LEVELS:
                cue = norm(degrade_and_encode(modality, method, raw, r, seed))
                acc = retrieval_accuracy(models[direction](cue), cue_y, *banks[direction])
                curve.append(acc)
            results[(direction, method)] = curve
    return results


if __name__ == "__main__":
    res = run()
    print(f"{'direction':10} {'method':14} " + " ".join(f"r={r:<5}" for r in RETENTION_LEVELS))
    for (direction, method), curve in res.items():
        print(f"{direction:10} {method:14} " + " ".join(f"{a:<7.3f}" for a in curve))
    print("\n(fake encoder + fake data: the numbers only prove the plumbing works)")
