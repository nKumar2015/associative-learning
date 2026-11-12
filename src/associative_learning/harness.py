"""Degraded-cue evaluation: one protocol that scores any method identically.

The cached `.npz` embeddings cannot express a masked input, so test cues are
degraded in input space and pushed through the frozen encoder. Degraded
embeddings are written to `data/degraded/` and reused on later runs.

Two steps, so every method sees the same cues and the same scoring:

    cues = harness.build_test_cues(n=1000, retain=(1.0, 0.5), seed=0)
    rows = harness.score(cues, method)

Each modality has its own list of degradations (`DEGRADATIONS`, see `degrade`):
img2aud rows are scored on image degradations, aud2img rows on audio ones, and
every row names its `degradation`. Caches are keyed by modality, degradation,
fill, r, n and seed.

`build_test_cues` does the leakage checks, the label-stratified subsample, the
clean re-encode sanity check and the degraded re-encodes. It fits no model.
`build_train_cues` degrades a TRAIN subsample the same way (with a different
mask seed), for methods that are fitted on degraded cues.

Method interface
----------------
A method is any object with

    predict_i2a(raw_image_emb: (n, D)) -> (n, D) prepared audio-space vectors
    predict_a2i(raw_audio_emb: (n, D)) -> (n, D) prepared image-space vectors

Inputs are RAW encoder embeddings (clean or degraded); each method applies its
own input prep. Outputs must live in the target modality's prepared space,
i.e. `prep.apply_prep(x, train_mean)` coordinates (they need not be unit-norm).

`score` computes both metrics in harness code, against targets prepped with
`prep.fit_prep` / `prep.apply_prep` on TRAIN means:

* `centroid`: nearest train-class centroid of the target modality.
* `nn`: 1-nearest-neighbour against the clean test-subsample gallery of the
  target modality (`eqprop.retrieval_accuracy`).

How to score a new method
-------------------------
Wrap the trained model in an object with the two methods above. For the
EqProp core (which takes PREPPED cues and returns a block of its state):

    class CoreMethod:
        def __init__(self, core, means, mode="tanh"):
            self.core, self.means, self.mode = core, means, mode

        def predict_i2a(self, raw_image_emb):
            x = prep.apply_prep(raw_image_emb, self.means.image_mean)
            return eqprop.predict(self.core, x, src_is_img=True, mode=self.mode)

        def predict_a2i(self, raw_audio_emb):
            x = prep.apply_prep(raw_audio_emb, self.means.audio_mean)
            return eqprop.predict(self.core, x, src_is_img=False, mode=self.mode)

    for seed in (0, 1, 2):
        cues = harness.build_test_cues(n=1000, seed=seed)  # cached re-encodes
        rows = harness.score(cues, CoreMethod(core, prep.fit_prep(img_tr, aud_tr)))

`means` must be fitted on TRAIN embeddings. Use the same n, seeds and retain
levels as `results/baseline_linear.json` so the rows line up with the linear
baselines, and save them with `tracking.save_result`. A method fitted on
degraded cues should draw them from `build_train_cues` (separate mask seed),
never from the test cues.

`score_within(cues)` scores the degraded cues against their OWN modality's
targets (img2img, aud2aud) with the same two metrics and no learned map: how
much digit structure the frozen encoder keeps under each degradation. It is a
reference, not a strict upper bound: a map trained on label-matched pairs is
a supervised projection and already beats it on clean cues (0.95 vs 0.84).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from . import config, datasets, degrade, encoders, pipeline, prep
from .baselines.linear import (
    centroids,
    fit_degtrained_maps,
    fit_maps,
    nearest_centroid_acc,
    trivial_floor,
)
from .datasets import Sample
from .eqprop import retrieval_accuracy

DEFAULT_N = 1000
DEFAULT_RETAIN = (1.0, 0.75, 0.5, 0.25, 0.1)
SANITY_COSINE = 0.99
MEAN_IMAGE_N = 512
MEAN_AUDIO_N = 256
DEGRADATIONS = {"image": ("patch", "occlusion"), "audio": ("time", "truncation")}
# Every implemented type. DEGRADATIONS stays the default so the linear-baseline
# numbers in TASKS.md reproduce unchanged; pass this to include the newer types.
ALL_DEGRADATIONS = {"image": degrade.IMAGE_KINDS, "audio": tuple(degrade.AUDIO_MASKS)}
# Valid --degradations values for the runners, derived from ALL_DEGRADATIONS so
# a new type in `degrade` is accepted everywhere without a second list to update.
DEGRADATION_CHOICES = (*ALL_DEGRADATIONS["image"], *ALL_DEGRADATIONS["audio"])
DEFAULT_N_TRAIN_DEGRADED = 3000
TRAIN_RETAIN = (1.0, 0.75, 0.5, 0.25, 0.1)
# Degraded-train subsample and masks use seed + offset. MNIST train and test
# indices overlap, so the same seed would give train item i the mask of test item i.
TRAIN_SEED_OFFSET = 10_000


def _load_npz(name: str) -> np.lib.npyio.NpzFile:
    path = config.EMBEDDINGS_DIR / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run `uv run generate_embeddings.py --download` first."
        )
    return np.load(path, allow_pickle=False)


def _keys(arr: np.lib.npyio.NpzFile) -> np.ndarray:
    return np.asarray(arr["key"]).astype(str)


def _sample_index(key: str) -> int:
    return int(key.rsplit(":", 1)[-1])


def stratified_indices(labels: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Label-balanced subsample of size `n` (or all rows if n >= len)."""
    labels = np.asarray(labels)
    if n >= len(labels):
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    k = config.NUM_DIGITS
    per, extra = divmod(n, k)
    parts = []
    for d in range(k):
        pool = np.where(labels == d)[0]
        take = per + (1 if d < extra else 0)
        if take > len(pool):
            raise ValueError(
                f"class {d} has {len(pool)} items, need {take} for n={n}"
            )
        parts.append(rng.choice(pool, size=take, replace=False))
    return np.sort(np.concatenate(parts))


def assert_no_leakage(
    manifest: dict,
    image_train_keys: np.ndarray,
    image_test_keys: np.ndarray,
    audio_train_keys: np.ndarray,
    audio_test_keys: np.ndarray,
    audio_test_speakers: np.ndarray,
) -> None:
    """Held-out protocol: no test key in train; audio test speakers unseen."""
    overlap_i = set(image_train_keys) & set(image_test_keys)
    overlap_a = set(audio_train_keys) & set(audio_test_keys)
    if overlap_i:
        raise AssertionError(f"{len(overlap_i)} image keys leak into train")
    if overlap_a:
        raise AssertionError(f"{len(overlap_a)} audio keys leak into train")

    train_spk = set(str(s) for s in manifest["split"]["train_speakers"])
    test_spk = set(str(s) for s in audio_test_speakers)
    leaked = train_spk & test_spk
    if leaked:
        raise AssertionError(f"test speakers in train split: {sorted(leaked)}")


def _by_key(samples: list[Sample]) -> dict[str, Sample]:
    return {s.key: s for s in samples}


def match_samples(keys: np.ndarray, lookup: dict[str, Sample]) -> list[Sample]:
    missing = [k for k in keys if k not in lookup]
    if missing:
        raise KeyError(f"{len(missing)} keys not in raw data, e.g. {missing[0]!r}")
    return [lookup[k] for k in keys]


def _cosine_mean(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    an = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-8, None)
    bn = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-8, None)
    return float((an * bn).sum(axis=1).mean())


def _cache_path(
    modality: str, degradation: str, impute: str, r: float, n: int, seed: int,
    split: str = "test",
) -> Path:
    # The seed picks both the subsample and the masks, so it must key the cache.
    tag = "" if split == "test" else f"_{split}"
    return config.DEGRADED_DIR / f"{modality}_{degradation}_{impute}_r{r}_{n}_s{seed}{tag}.npz"


def _save_cache(path: Path, embeddings: np.ndarray, keys: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, embeddings=embeddings, key=keys)


def _load_cache(path: Path, keys: np.ndarray) -> np.ndarray | None:
    """Cached embeddings, or None if missing or built for different samples."""
    if not path.exists():
        return None
    data = np.load(path, allow_pickle=False)
    if not np.array_equal(np.asarray(data["key"]).astype(str), np.asarray(keys).astype(str)):
        print(f"  [cache] {path.name}: keys differ, re-encoding")
        return None
    return data["embeddings"]


def _cpu_batches() -> tuple[int, int]:
    if encoders.resolve_device().type == "cpu":
        return 32, 16
    return config.IMAGE_BATCH, config.AUDIO_BATCH


def _image_fill(impute: str, mean_img: np.ndarray) -> np.ndarray | float:
    return 0.0 if impute == "none" else mean_img


def _audio_fill(impute: str, silence: np.ndarray, mean_fbank: np.ndarray) -> np.ndarray:
    return silence if impute == "none" else mean_fbank


def train_image_mean(n: int = MEAN_IMAGE_N, seed: int = 0) -> np.ndarray:
    samples = datasets.load_mnist("train")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(samples), size=min(n, len(samples)), replace=False)
    imgs = np.stack([encoders.decode_png_gray(samples[i].payload) for i in idx])
    return imgs.mean(axis=0).astype(np.float32)


def train_audio_fbank_mean(n: int = MEAN_AUDIO_N, seed: int = 0) -> np.ndarray:
    """Per-mel-bin mean over real frames of a train-clip subsample."""
    audio = _load_npz("audio_train")
    keys = _keys(audio)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(keys), size=min(n, len(keys)), replace=False)
    lookup = _by_key(datasets.load_audiomnist())
    samples = match_samples(keys[pick], lookup)
    wavs = [encoders.load_wav_16k(s.payload) for s in samples]
    fbanks = encoders.audio_fbanks(wavs)
    frames = [
        fbanks[i, : encoders.n_fbank_frames(len(w))]
        for i, w in enumerate(wavs)
    ]
    return np.concatenate(frames, axis=0).mean(axis=0).astype(np.float32)


def encode_degraded_images(
    samples: list[Sample],
    degradation: str,
    r: float,
    fill: np.ndarray | float,
    seed: int,
    cache_path: Path,
    keys: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    cached = _load_cache(cache_path, keys)
    if cached is not None:
        print(f"  [cache] {cache_path.name}")
        return cached
    imgs =[encoders.decode_png_gray(s.payload) for s in samples]
    indices = [_sample_index(s.key) for s in samples]
    degraded = degrade.degrade_images(imgs, r, fill, seed, indices, kind=degradation)
    emb = encoders.encode_image_arrays(
        degraded, batch_size=batch_size, desc=f"image {degradation} r={r}",
    )
    _save_cache(cache_path, emb, keys)
    return emb


def encode_degraded_audio(
    samples: list[Sample],
    degradation: str,
    r: float,
    fill: np.ndarray,
    seed: int,
    cache_path: Path,
    keys: np.ndarray,
    batch_size: int,
) -> np.ndarray:
    cached = _load_cache(cache_path, keys)
    if cached is not None:
        print(f"  [cache] {cache_path.name}")
        return cached
    orig =[_sample_index(s.key) for s in samples]
    base = degrade.fbank_mask_transform(r, fill, seed, kind=degradation)

    def transform(values, n_samples, indices):
        mapped = [orig[i] for i in indices]
        return base(values, n_samples, mapped)

    emb = encoders.encode_audio(
        [s.payload for s in samples],
        batch_size=batch_size,
        desc=f"audio {degradation} r={r}",
        fbank_transform=transform,
    )
    _save_cache(cache_path, emb, keys)
    return emb


def split_degradations(names: list[str] | tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Flat list of degradation names -> {"image": ..., "audio": ...}, order kept.

    The same dict drives both the test cues and the degraded TRAIN cues, so a
    `*_degtrained` method is always fitted on exactly the types it is scored on.
    """
    unknown = sorted(set(names) - set(DEGRADATION_CHOICES))
    if unknown:
        raise ValueError(f"unknown degradations {unknown}; choose from {DEGRADATION_CHOICES}")
    return {m: tuple(d for d in names if d in kinds) for m, kinds in ALL_DEGRADATIONS.items()}


def check_degradations(degradations: dict[str, tuple[str, ...]]) -> None:
    known = {"image": degrade.IMAGE_KINDS, "audio": degrade.AUDIO_MASKS}
    for modality, names in degradations.items():
        unknown = set(names) - set(known[modality])
        if unknown or not names:
            raise ValueError(
                f"{modality} degradations {sorted(unknown) or '[]'} invalid; "
                f"choose from {sorted(known[modality])}"
            )


def _sanity_images(
    samples: list[Sample], cached: np.ndarray, batch_size: int,
) -> float:
    imgs = [encoders.decode_png_gray(s.payload) for s in samples]
    emb = encoders.encode_image_arrays(imgs, batch_size=batch_size, desc="sanity images")
    cos = _cosine_mean(emb, cached)
    print(f"  [sanity] image re-encode cosine = {cos:.4f}")
    if cos < SANITY_COSINE:
        raise AssertionError(
            f"clean image re-encode cosine {cos:.4f} < {SANITY_COSINE}"
        )
    return cos


def _sanity_audio(
    samples: list[Sample], cached: np.ndarray, batch_size: int,
) -> float:
    emb = encoders.encode_audio(
        [s.payload for s in samples], batch_size=batch_size, desc="sanity audio",
    )
    cos = _cosine_mean(emb, cached)
    print(f"  [sanity] audio re-encode cosine = {cos:.4f}")
    if cos < SANITY_COSINE:
        raise AssertionError(
            f"clean audio re-encode cosine {cos:.4f} < {SANITY_COSINE}"
        )
    return cos


class Method(Protocol):
    def predict_i2a(self, raw_image_emb: np.ndarray) -> np.ndarray: ...

    def predict_a2i(self, raw_audio_emb: np.ndarray) -> np.ndarray: ...


DIRECTIONS = ("img2aud", "aud2img")
METRICS = ("centroid", "nn")


@dataclass
class TestCues:
    """Everything a method is scored on. Cue embeddings are RAW encoder outputs."""

    __test__ = False  # not a pytest class

    image_y: np.ndarray
    audio_y: np.ndarray
    image_clean: np.ndarray
    audio_clean: np.ndarray
    # (degradation, r, impute) -> raw cues of that modality; r >= 1 is the clean set.
    image_degraded: dict[tuple[str, float, str], np.ndarray]
    audio_degraded: dict[tuple[str, float, str], np.ndarray]
    # Scoring targets, in prepped (train-mean centred, L2) space.
    image_centroids: np.ndarray
    audio_centroids: np.ndarray
    image_gallery: np.ndarray
    audio_gallery: np.ndarray
    # Train-split centring vectors used for the targets (and `score_within`).
    image_mean: np.ndarray
    audio_mean: np.ndarray
    seed: int = 0
    full: bool = False
    retain: tuple[float, ...] = ()
    sanity: dict[str, float] = field(default_factory=dict)


def make_targets(
    image_train: np.ndarray,
    image_train_y: np.ndarray,
    audio_train: np.ndarray,
    audio_train_y: np.ndarray,
    image_clean: np.ndarray,
    audio_clean: np.ndarray,
) -> dict[str, np.ndarray]:
    """Train-class centroids and clean test galleries, prepped with train means."""
    p = prep.fit_prep(image_train.astype(np.float64), audio_train.astype(np.float64))

    def prepped(x: np.ndarray, mean: np.ndarray) -> np.ndarray:
        return prep.apply_prep(x.astype(np.float64), mean)

    return {
        "image_centroids": centroids(prepped(image_train, p.image_mean), image_train_y),
        "audio_centroids": centroids(prepped(audio_train, p.audio_mean), audio_train_y),
        "image_gallery": prepped(image_clean, p.image_mean),
        "audio_gallery": prepped(audio_clean, p.audio_mean),
        "image_mean": p.image_mean,
        "audio_mean": p.audio_mean,
    }


def _degraded_sets(
    img_samples: list[Sample],
    img_keys: np.ndarray,
    img_clean: np.ndarray,
    aud_samples: list[Sample],
    aud_keys: np.ndarray,
    aud_clean: np.ndarray,
    retain_levels: tuple[float, ...],
    degradations: dict[str, tuple[str, ...]],
    mask_seed: int,
    fill_seed: int,
    split: str,
) -> tuple[dict, dict]:
    """(degradation, r, impute) -> raw embeddings, per modality; r >= 1 is the clean set.

    Fills are train statistics drawn with `fill_seed`; masks use `mask_seed`.
    """
    print("  [fill] train-mean image / fbank (and silence) for imputation")
    mean_img = train_image_mean(seed=fill_seed)
    silence = encoders.silence_fbank()
    mean_fbank = train_audio_fbank_mean(seed=fill_seed)
    img_bs, aud_bs = _cpu_batches()

    image: dict[tuple[str, float, str], np.ndarray] = {}
    audio: dict[tuple[str, float, str], np.ndarray] = {}
    for r in retain_levels:
        for impute in degrade.IMPUTATIONS:
            for deg in degradations["image"]:
                if deg in degrade.IMAGE_TRANSFORMS and impute != "none":
                    continue  # transforms ignore the fill, so "mean" would duplicate "none"
                image[(deg, float(r), impute)] = img_clean if r >= 1.0 else encode_degraded_images(
                    img_samples, deg, r, _image_fill(impute, mean_img), mask_seed,
                    _cache_path("image", deg, impute, r, len(img_keys), mask_seed, split),
                    img_keys, img_bs,
                )
            for deg in degradations["audio"]:
                audio[(deg, float(r), impute)] = aud_clean if r >= 1.0 else encode_degraded_audio(
                    aud_samples, deg, r, _audio_fill(impute, silence, mean_fbank), mask_seed,
                    _cache_path("audio", deg, impute, r, len(aud_keys), mask_seed, split),
                    aud_keys, aud_bs,
                )
    return image, audio


def build_test_cues(
    n: int = DEFAULT_N,
    retain: tuple[float, ...] = DEFAULT_RETAIN,
    seed: int = 0,
    full: bool = False,
    skip_sanity: bool = False,
    degradations: dict[str, tuple[str, ...]] = DEGRADATIONS,
) -> TestCues:
    """Subsample, check, and (re-)encode the degraded test cues. No model fitting."""
    check_degradations(degradations)
    pipeline.download_raw(force=False)

    image_train = _load_npz("image_train")
    image_test = _load_npz("image_test")
    audio_train = _load_npz("audio_train")
    audio_test = _load_npz("audio_test")
    manifest = json.loads(config.MANIFEST_PATH.read_text())

    img_tr_keys, img_te_keys = _keys(image_train), _keys(image_test)
    aud_tr_keys, aud_te_keys = _keys(audio_train), _keys(audio_test)
    assert_no_leakage(
        manifest, img_tr_keys, img_te_keys, aud_tr_keys, aud_te_keys,
        np.asarray(audio_test["speaker_id"]).astype(str),
    )
    print("  [leakage] train/test keys and speakers are disjoint")

    n_img = len(img_te_keys) if full else n
    n_aud = len(aud_te_keys) if full else n
    img_idx = stratified_indices(image_test["label"], n_img, seed)
    aud_idx = stratified_indices(audio_test["label"], n_aud, seed)
    img_keys = img_te_keys[img_idx]
    aud_keys = aud_te_keys[aud_idx]
    img_y = image_test["label"][img_idx]
    aud_y = audio_test["label"][aud_idx]
    img_cached = image_test["embeddings"][img_idx]
    aud_cached = audio_test["embeddings"][aud_idx]
    print(f"  [split] test subsample images={len(img_idx)} audio={len(aud_idx)}")

    print("  [raw] matching keys to MNIST / AudioMNIST payloads")
    img_lookup = _by_key(datasets.load_mnist("test"))
    aud_lookup = _by_key(datasets.load_audiomnist())
    img_samples = match_samples(img_keys, img_lookup)
    aud_samples = match_samples(aud_keys, aud_lookup)

    img_bs, aud_bs = _cpu_batches()
    sanity = {}
    if not skip_sanity:
        sanity["image_cosine"] = _sanity_images(img_samples, img_cached, img_bs)
        sanity["audio_cosine"] = _sanity_audio(aud_samples, aud_cached, aud_bs)

    # r=1.0 uses the clean cached embeddings (sanity already checked the encode path).
    retain_levels = tuple(sorted(retain, reverse=True))
    image_degraded, audio_degraded = _degraded_sets(
        img_samples, img_keys, img_cached, aud_samples, aud_keys, aud_cached,
        retain_levels, degradations, mask_seed=seed, fill_seed=seed, split="test",
    )

    targets = make_targets(
        image_train["embeddings"], image_train["label"],
        audio_train["embeddings"], audio_train["label"],
        img_cached, aud_cached,
    )
    return TestCues(
        image_y=img_y,
        audio_y=aud_y,
        image_clean=img_cached,
        audio_clean=aud_cached,
        image_degraded=image_degraded,
        audio_degraded=audio_degraded,
        seed=seed,
        full=full,
        retain=tuple(float(r) for r in retain_levels),
        sanity={k: float(v) for k, v in sanity.items()},
        **targets,
    )


@dataclass
class TrainCues:
    """Degraded TRAIN embeddings (raw), stacked over every (degradation, r, impute).

    r = 1.0 contributes the clean subsample once; each r < 1 contributes one
    re-encoded copy per degradation and imputation mode.
    """

    __test__ = False

    image: np.ndarray
    image_y: np.ndarray
    audio: np.ndarray
    audio_y: np.ndarray
    n: int
    seed: int  # the offset train seed
    retain: tuple[float, ...] = ()
    encode_seconds: float = 0.0


def build_train_cues(
    n: int = DEFAULT_N_TRAIN_DEGRADED,
    retain: tuple[float, ...] = TRAIN_RETAIN,
    seed: int = 0,
    degradations: dict[str, tuple[str, ...]] = DEGRADATIONS,
) -> TrainCues:
    """Degrade and re-encode a label-stratified TRAIN subsample, for fitting.

    Fills are the same train statistics `build_test_cues(seed=seed)` uses, so a
    method sees identical imputation at fit and test time; only the subsample
    and the masks (seed + TRAIN_SEED_OFFSET) differ.
    """
    check_degradations(degradations)
    tseed = seed + TRAIN_SEED_OFFSET
    image_train = _load_npz("image_train")
    audio_train = _load_npz("audio_train")
    manifest = json.loads(config.MANIFEST_PATH.read_text())

    img_idx = stratified_indices(image_train["label"], n, tseed)
    aud_idx = stratified_indices(audio_train["label"], n, tseed)
    img_keys = _keys(image_train)[img_idx]
    aud_keys = _keys(audio_train)[aud_idx]
    img_y = image_train["label"][img_idx]
    aud_y = audio_train["label"][aud_idx]
    if not all(k.startswith("mnist:train:") for k in img_keys):
        raise AssertionError("degraded-train image subsample contains non-train keys")
    train_spk = set(str(s) for s in manifest["split"]["train_speakers"])
    spk = set(np.asarray(audio_train["speaker_id"])[aud_idx].astype(str))
    if spk - train_spk:
        raise AssertionError(f"degraded-train audio uses test speakers: {sorted(spk - train_spk)}")
    print(f"  [train] degraded-train subsample images={len(img_idx)} audio={len(aud_idx)}")

    img_samples = match_samples(img_keys, _by_key(datasets.load_mnist("train")))
    aud_samples = match_samples(aud_keys, _by_key(datasets.load_audiomnist()))
    img_clean = image_train["embeddings"][img_idx]
    aud_clean = audio_train["embeddings"][aud_idx]

    t0 = time.perf_counter()
    retain_levels = tuple(sorted(retain, reverse=True))
    image, audio = _degraded_sets(
        img_samples, img_keys, img_clean, aud_samples, aud_keys, aud_clean,
        retain_levels, degradations, mask_seed=tseed, fill_seed=seed, split="train",
    )
    elapsed = time.perf_counter() - t0
    print(f"  [train] degraded-train encode (or cache load) took {elapsed:.0f}s")

    def stack(sets: dict, clean: np.ndarray) -> list[np.ndarray]:
        return [clean] + [emb for (_, r, _), emb in sets.items() if r < 1.0]

    img_sets = stack(image, img_clean)
    aud_sets = stack(audio, aud_clean)
    return TrainCues(
        image=np.concatenate(img_sets),
        image_y=np.tile(img_y, len(img_sets)),
        audio=np.concatenate(aud_sets),
        audio_y=np.tile(aud_y, len(aud_sets)),
        n=len(img_idx),
        seed=tseed,
        retain=tuple(float(r) for r in retain_levels),
        encode_seconds=elapsed,
    )


def _checked(name: str, pred: np.ndarray, cue: np.ndarray) -> np.ndarray:
    pred = np.asarray(pred)
    if pred.shape != (len(cue), config.EMBEDDING_DIM):
        raise ValueError(
            f"{name} returned shape {pred.shape}, "
            f"expected {(len(cue), config.EMBEDDING_DIM)}"
        )
    return pred


def score_i2a(cues: TestCues, method: Method, image_emb: np.ndarray) -> dict[str, float]:
    """img2aud accuracy per metric for one set of raw image cues."""
    pred = _checked("predict_i2a", method.predict_i2a(image_emb), image_emb)
    return {
        "centroid": nearest_centroid_acc(pred, cues.audio_centroids, cues.image_y),
        "nn": retrieval_accuracy(pred, cues.audio_gallery, cues.audio_y, cues.image_y),
    }


def score_a2i(cues: TestCues, method: Method, audio_emb: np.ndarray) -> dict[str, float]:
    """aud2img accuracy per metric for one set of raw audio cues."""
    pred = _checked("predict_a2i", method.predict_a2i(audio_emb), audio_emb)
    return {
        "centroid": nearest_centroid_acc(pred, cues.image_centroids, cues.audio_y),
        "nn": retrieval_accuracy(pred, cues.image_gallery, cues.image_y, cues.audio_y),
    }


def score_cues(
    cues: TestCues, method: Method, image_emb: np.ndarray, audio_emb: np.ndarray,
) -> dict[tuple[str, str], float]:
    """Accuracy per (direction, metric) for one pair of raw image / audio cue sets."""
    accs = {("img2aud", m): a for m, a in score_i2a(cues, method, image_emb).items()}
    accs.update({("aud2img", m): a for m, a in score_a2i(cues, method, audio_emb).items()})
    return accs


def _rows(key: tuple[str, float, str], direction: str, accs: dict[str, float]) -> list[dict]:
    degradation, r, impute = key
    rows = []
    for metric, acc in accs.items():
        rows.append({
            "degradation": degradation, "r": float(r), "impute": impute,
            "direction": direction, "metric": metric, "acc": float(acc),
        })
        print(f"  [{direction} {degradation} {impute} r={r} {metric}] acc={acc:.3f}")
    return rows


def score(cues: TestCues, method: Method) -> list[dict]:
    """Score `method` on every (degradation, r, impute) cue set, both directions and metrics.

    img2aud rows carry an image degradation, aud2img rows an audio one.
    """
    curves: list[dict] = []
    for key, emb in cues.image_degraded.items():
        curves += _rows(key, "img2aud", score_i2a(cues, method, emb))
    for key, emb in cues.audio_degraded.items():
        curves += _rows(key, "aud2img", score_a2i(cues, method, emb))
    return curves


def nn_accuracy_loo(queries: np.ndarray, gallery: np.ndarray, labels: np.ndarray) -> float:
    """1-NN accuracy where query i is a version of gallery item i, which is excluded.

    Without the exclusion a degraded cue would simply find its own clean copy,
    which measures instance matching rather than retained digit information.
    """
    q = queries / np.maximum(np.linalg.norm(queries, axis=1, keepdims=True), 1e-8)
    g = gallery / np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-8)
    sims = q @ g.T
    np.fill_diagonal(sims, -np.inf)
    return float((labels[sims.argmax(axis=1)] == labels).mean())


def score_within(cues: TestCues) -> list[dict]:
    """Within-modality reference: degraded cue vs targets of its OWN modality.

    No map is involved, so this is how much digit structure the frozen encoder
    keeps under each degradation (see the module docstring for why it is not a
    strict upper bound). `centroid` uses the train-class centroids; `nn` uses
    the clean test gallery with the query's own item left out (`nn_accuracy_loo`).
    """
    curves: list[dict] = []
    for key, emb in cues.image_degraded.items():
        img = prep.apply_prep(emb.astype(np.float64), cues.image_mean)
        curves += _rows(key, "img2img", {
            "centroid": nearest_centroid_acc(img, cues.image_centroids, cues.image_y),
            "nn": nn_accuracy_loo(img, cues.image_gallery, cues.image_y),
        })
    for key, emb in cues.audio_degraded.items():
        aud = prep.apply_prep(emb.astype(np.float64), cues.audio_mean)
        curves += _rows(key, "aud2aud", {
            "centroid": nearest_centroid_acc(aud, cues.audio_centroids, cues.audio_y),
            "nn": nn_accuracy_loo(aud, cues.audio_gallery, cues.audio_y),
        })
    return curves


def run(
    n: int = DEFAULT_N,
    retain: tuple[float, ...] = DEFAULT_RETAIN,
    seed: int = 0,
    full: bool = False,
    skip_sanity: bool = False,
    n_train_degraded: int = DEFAULT_N_TRAIN_DEGRADED,
    degradations: dict[str, tuple[str, ...]] = DEGRADATIONS,
) -> dict:
    """Linear baselines: build the cues, fit both ridge-map variants, score both.

    `linear_clean` is fitted on clean train pairs; `linear_degtrained` on
    degraded train cues mapped to clean label-matched targets.
    """
    cues = build_test_cues(n, retain, seed, full, skip_sanity, degradations)

    image_train = _load_npz("image_train")
    audio_train = _load_npz("audio_train")
    Xi, yi = image_train["embeddings"], image_train["label"]
    Ya, ya = audio_train["embeddings"], audio_train["label"]
    print("  [fit] linear_clean: ridge maps on clean train embeddings")
    methods = {"linear_clean": fit_maps(Xi, yi, Ya, ya, seed=seed)}
    train = build_train_cues(n_train_degraded, TRAIN_RETAIN, seed, degradations)
    print(f"  [fit] linear_degtrained: ridge maps on {len(train.image)} degraded train cues")
    methods["linear_degtrained"] = fit_degtrained_maps(
        train.image, train.image_y, train.audio, train.audio_y,
        Xi, yi, Ya, ya, seed=train.seed,
    )

    full_cue: dict[str, dict[str, float]] = {}
    full_cue_nn: dict[str, dict[str, float]] = {}
    for name, method in methods.items():
        clean = score_cues(cues, method, cues.image_clean, cues.audio_clean)
        full_cue[name] = {d: float(clean[(d, "centroid")]) for d in DIRECTIONS}
        full_cue_nn[name] = {d: float(clean[(d, "nn")]) for d in DIRECTIONS}
        print(
            f"  [full-cue {name}] img->aud={full_cue[name]['img2aud']:.3f}  "
            f"aud->img={full_cue[name]['aud2img']:.3f}  (centroid)"
        )
    if min(full_cue["linear_clean"].values()) < 0.85:
        print(
            "  [warn] full-cue is well below the ~0.94 / ~0.93 alignment-study "
            "numbers; the map or subsample may be wrong"
        )

    curves: list[dict] = []
    for name, method in methods.items():
        print(f"  [score] {name}")
        curves += [{"method": name, **row} for row in score(cues, method)]
    return {
        "n_image": int(len(cues.image_y)),
        "n_audio": int(len(cues.audio_y)),
        "seed": seed,
        "full": full,
        "retain": list(cues.retain),
        "degradations": {m: list(d) for m, d in degradations.items()},
        "n_train_degraded": train.n,
        "train_retain": list(train.retain),
        "train_encode_seconds": train.encode_seconds,
        "floor": {k: float(v) for k, v in trivial_floor(cues.image_y).items()},
        "full_cue": full_cue,
        "full_cue_nn": full_cue_nn,
        "sanity": cues.sanity,
        "curves": curves,
        "within": score_within(cues),
    }
