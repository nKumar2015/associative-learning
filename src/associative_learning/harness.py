"""Degraded-cue evaluation: subsample, leakage checks, re-encode, score.

The cached `.npz` embeddings cannot express a masked input, so test cues are
degraded in input space and pushed through the frozen encoder. Degraded
embeddings are written to `data/degraded/` and reused on later runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config, datasets, degrade, encoders, pipeline
from .baselines.linear import fit_maps, trivial_floor
from .datasets import Sample

DEFAULT_N = 1000
DEFAULT_RETAIN = (1.0, 0.75, 0.5, 0.25, 0.1)
SANITY_COSINE = 0.99
MEAN_IMAGE_N = 512
MEAN_AUDIO_N = 256
DEGRADATION = {"image": "patch", "audio": "time"}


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
) -> Path:
    # The seed picks both the test subsample and the masks, so it must key the cache.
    return config.DEGRADED_DIR / f"{modality}_{degradation}_{impute}_r{r}_{n}_s{seed}.npz"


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
    degraded = degrade.degrade_images(imgs, r, fill, seed, indices)
    emb = encoders.encode_image_arrays(
        degraded, batch_size=batch_size, desc=f"image patch r={r}",
    )
    _save_cache(cache_path, emb, keys)
    return emb


def encode_degraded_audio(
    samples: list[Sample],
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
    base = degrade.fbank_time_mask_transform(r, fill, seed)

    def transform(values, n_samples, indices):
        mapped = [orig[i] for i in indices]
        return base(values, n_samples, mapped)

    emb = encoders.encode_audio(
        [s.payload for s in samples],
        batch_size=batch_size,
        desc=f"audio time r={r}",
        fbank_transform=transform,
    )
    _save_cache(cache_path, emb, keys)
    return emb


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


def run(
    n: int = DEFAULT_N,
    retain: tuple[float, ...] = DEFAULT_RETAIN,
    seed: int = 0,
    full: bool = False,
    skip_sanity: bool = False,
) -> dict:
    """Fit the linear map on clean train embeddings and score a degraded test set."""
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

    print("  [fit] ridge maps on clean train embeddings")
    maps = fit_maps(
        image_train["embeddings"], image_train["label"],
        audio_train["embeddings"], audio_train["label"],
        seed=seed,
    )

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

    print("  [fill] train-mean image / fbank (and silence) for imputation")
    mean_img = train_image_mean(seed=seed)
    silence = encoders.silence_fbank()
    mean_fbank = train_audio_fbank_mean(seed=seed)

    floor = {k: float(v) for k, v in trivial_floor(img_y).items()}
    full_cue = {
        "img2aud": float(maps.score_i2a(img_cached, img_y)),
        "aud2img": float(maps.score_a2i(aud_cached, aud_y)),
    }
    print(
        f"  [full-cue] img->aud={full_cue['img2aud']:.3f}  "
        f"aud->img={full_cue['aud2img']:.3f}"
    )
    if full_cue["img2aud"] < 0.85 or full_cue["aud2img"] < 0.85:
        print(
            "  [warn] full-cue is well below the ~0.94 / ~0.93 alignment-study "
            "numbers; the map or subsample may be wrong"
        )

    curves: list[dict] = []

    def record(r: float, impute: str, direction: str, acc: float) -> None:
        row = {
            "r": float(r), "impute": impute, "direction": direction,
            "acc": float(acc),
        }
        curves.append(row)
        print(f"  [{direction} {impute} r={r}] acc={acc:.3f}")

    # r=1.0 uses the clean cached embeddings (sanity already checked the encode path).
    retain_levels = tuple(sorted(retain, reverse=True))
    for r in retain_levels:
        for impute in degrade.IMPUTATIONS:
            if r >= 1.0:
                img_emb = img_cached
                aud_emb = aud_cached
            else:
                img_emb = encode_degraded_images(
                    img_samples, r, _image_fill(impute, mean_img), seed,
                    _cache_path("image", DEGRADATION["image"], impute, r, len(img_idx), seed),
                    img_keys, img_bs,
                )
                aud_emb = encode_degraded_audio(
                    aud_samples, r, _audio_fill(impute, silence, mean_fbank), seed,
                    _cache_path("audio", DEGRADATION["audio"], impute, r, len(aud_idx), seed),
                    aud_keys, aud_bs,
                )
            record(r, impute, "img2aud", maps.score_i2a(img_emb, img_y))
            record(r, impute, "aud2img", maps.score_a2i(aud_emb, aud_y))

    return {
        "n_image": int(len(img_idx)),
        "n_audio": int(len(aud_idx)),
        "seed": seed,
        "full": full,
        "retain": [float(r) for r in retain_levels],
        "floor": floor,
        "full_cue": full_cue,
        "sanity": {k: float(v) for k, v in sanity.items()},
        "curves": curves,
    }
