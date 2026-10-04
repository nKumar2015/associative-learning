"""Generation pipeline: raw datasets -> frozen embeddings + manifest.

Flow:
  1. download raw MNIST / AudioMNIST snapshots if needed
  2. build a speaker-disjoint, gender-balanced audio split
  3. encode images (ViT) then audio (AST), sequentially to bound GPU memory
  4. write .npz embeddings + MANIFEST.json
  5. optionally push to the HuggingFace dataset repo

Re-running is safe: outputs are reused when the manifest matches, unless
--force is given.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from . import config, datasets
from .datasets import Sample


# --------------------------------------------------------------------------
# Raw dataset download
# --------------------------------------------------------------------------
def _flatten_parquet(dest: Path) -> list[Path]:
    """Move nested parquet files to `dest` root.

    snapshot_download preserves the repo's internal layout (e.g. `mnist/` or
    `data/`), but our loaders expect a flat directory.
    """
    flat: list[Path] = []
    for p in sorted(dest.rglob("*.parquet")):
        target = dest / p.name
        if p != target:
            p.replace(target)
        if target not in flat:
            flat.append(target)
    # drop now-empty subdirectories (keep .cache)
    for d in sorted((x for x in dest.rglob("*") if x.is_dir()), reverse=True):
        if ".cache" in d.parts:
            continue
        try:
            d.rmdir()
        except OSError:
            pass
    return flat


def download_raw(force: bool = False) -> None:
    from huggingface_hub import list_repo_files, snapshot_download

    from .hf import with_retries

    targets = [
        (config.IMAGES_REPO, config.RAW_IMAGES_DIR / "mnist"),
        (config.AUDIO_REPO, config.RAW_AUDIO_DIR / "audiomnist"),
    ]
    for repo, dest in targets:
        existing = list(dest.glob("*.parquet")) if dest.exists() else []
        if existing and not force:
            print(f"  [skip] {repo}: {len(existing)} parquet cached")
            continue
        from tqdm.auto import tqdm

        print(f"  [download] {repo} -> {dest}")
        dest.mkdir(parents=True, exist_ok=True)
        files = [
            f for f in with_retries(
                lambda repo=repo: list_repo_files(
                    repo, repo_type="dataset", token=config.HF_TOKEN
                ),
                repo,
            )
            if f.endswith(".parquet")
        ]
        for f in tqdm(files, desc=f"  {repo.split('/')[-1]}", unit="file",
                      dynamic_ncols=True):
            def fetch(f: str = f, repo: str = repo, dest: Path = dest) -> None:
                snapshot_download(
                    repo, repo_type="dataset", allow_patterns=[f], local_dir=dest,
                    token=config.HF_TOKEN,
                )
                # Unreachable Hub makes snapshot_download return without the file.
                if not (dest / f).is_file() and not (dest / Path(f).name).is_file():
                    raise FileNotFoundError(f"{repo}/{f} not downloaded")

            with_retries(fetch, f"{repo}/{f}")
        flat = _flatten_parquet(dest)
        print(f"  [download] {repo}: {len(flat)} parquet flattened")



# --------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------
def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=config.PROJECT_ROOT, stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def build_manifest(
    splits: dict, split_info: dict, counts: dict, shapes: dict
) -> dict:
    return {
        "version": 1,
        "created_utc": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(),
        "encoders": {
            "image": config.IMAGE_ENCODER,
            "audio": config.AUDIO_ENCODER,
            "frozen": True,
            "pooling": config.POOLING,
            "audio_mask_padding": config.AUDIO_MASK_PADDING,
        },
        "embedding": {
            "dim": config.EMBEDDING_DIM,
            "dtype": config.EMBEDDING_DTYPE,
        },
        "source_datasets": {
            "images": config.IMAGES_REPO,
            "audio": config.AUDIO_REPO,
        },
        "split": split_info,
        "counts": counts,
        "shapes": shapes,
        "hf_dataset_repo": config.HF_DATASET_REPO,
        "hf_dataset_revision": config.HF_DATASET_REVISION,
    }


def manifest_matches(path: Path) -> bool:
    """True when a manifest exists and was built with the current config."""
    if not path.exists():
        return False
    try:
        m = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return False
    return (
        m.get("encoders", {}).get("image") == config.IMAGE_ENCODER
        and m.get("encoders", {}).get("audio") == config.AUDIO_ENCODER
        and m.get("encoders", {}).get("pooling") == config.POOLING
        and m.get("encoders", {}).get("audio_mask_padding")
        == config.AUDIO_MASK_PADDING
        and m.get("embedding", {}).get("dim") == config.EMBEDDING_DIM
        and m.get("embedding", {}).get("dtype") == config.EMBEDDING_DTYPE
    )


def _artifacts_present() -> bool:
    """True when every expected .npz exists and is non-empty."""
    expected = ["image_train", "image_test", "audio_train", "audio_test"]
    return all(
        (p := config.EMBEDDINGS_DIR / f"{n}.npz").exists() and p.stat().st_size > 0
        for n in expected
    )


def _load_manifest_and_upload() -> None:
    """Upload existing local embeddings using the current manifest."""
    from . import hf

    manifest = json.loads(config.MANIFEST_PATH.read_text())
    hf.upload(config.EMBEDDINGS_DIR, manifest)


# --------------------------------------------------------------------------
# Encode + write
# --------------------------------------------------------------------------
def _save(split_name: str, modality: str, emb: np.ndarray, meta: dict) -> Path:
    config.EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.EMBEDDINGS_DIR / f"{modality}_{split_name}.npz"
    np.savez_compressed(path, embeddings=emb, **meta)
    size_mb = path.stat().st_size / 1e6
    print(f"  [write] {path.name}: {emb.shape} ({size_mb:.1f} MB)")
    return path


def _audio_meta(samples: list[Sample]) -> dict:
    return {
        "label": np.array([s.label for s in samples], dtype=np.int32),
        "speaker_id": np.array([s.speaker_id or "" for s in samples]),
        "gender": np.array(
            [-1 if s.gender is None else s.gender for s in samples], dtype=np.int8
        ),
        "key": np.array([s.key for s in samples]),
    }


def _image_meta(samples: list[Sample]) -> dict:
    return {
        "label": np.array([s.label for s in samples], dtype=np.int32),
        "key": np.array([s.key for s in samples]),
    }


def run(force: bool = False, upload: bool = False, check: bool = False) -> None:
    print("=" * 62)
    print("Associative learning — embedding generation")
    print("=" * 62)

    # -- check mode -------------------------------------------------------
    if check:
        ok = manifest_matches(config.MANIFEST_PATH)
        present = _artifacts_present()
        print(f"manifest: {'valid' if ok else 'missing or stale'} ({config.MANIFEST_PATH})")
        print(f"artifacts present: {present}")
        local = sorted(config.EMBEDDINGS_DIR.glob("*.npz")) if config.EMBEDDINGS_DIR.exists() else []
        print(f"local .npz files: {len(local)}")
        for p in local:
            print(f"  - {p.name} ({p.stat().st_size/1e6:.1f} MB)")
        print(f"cache usable: {ok and present}")
        print(f"target HF repo: {config.HF_DATASET_REPO}")
        print(f"HF token: {'present' if config.HF_TOKEN else 'MISSING'}")
        return

    # Reuse cached embeddings whenever they are current, regardless of whether
    # we then upload. (Previously `and not upload` here forced a full ~25 min
    # regeneration before every upload.)
    cache_ok = (
        not force
        and manifest_matches(config.MANIFEST_PATH)
        and _artifacts_present()
    )

    if cache_ok:
        if upload:
            print("Embeddings present and manifest matches — uploading as-is.")
            _load_manifest_and_upload()
        else:
            print("Embeddings present and manifest matches. Use --force to regenerate.")
        return

    # -- 1. raw data ------------------------------------------------------
    print("\n[1/5] raw datasets")
    download_raw(force=False)

    # -- 2. splits --------------------------------------------------------
    print("\n[2/5] building speaker-disjoint split")
    audio_all = datasets.load_audiomnist()
    train_spk, test_spk = datasets.choose_test_speakers(
        audio_all, config.TEST_SPEAKERS, config.SPLIT_SEED
    )
    audio_train, audio_test = datasets.partition_audio(audio_all, train_spk, test_spk)
    split_info = {
        "method": "speaker-disjoint, gender-balanced",
        "seed": config.SPLIT_SEED,
        "test_speakers": test_spk,
        "train_speakers": train_spk,
        "audio": datasets.describe_split(audio_train, audio_test, "audiomnist"),
    }
    print(f"  train speakers ({len(train_spk)}): {', '.join(train_spk)}")
    print(f"  test  speakers ({len(test_spk)}): {', '.join(test_spk)}")
    g = split_info["audio"]["test"]["gender_counts"]
    print(f"  test gender balance: {g['female']}F / {g['male']}M, "
          f"{split_info['audio']['test']['n_samples']} clips")

    image_train = datasets.load_mnist("train")
    image_test = datasets.load_mnist("test")
    print(f"  images: {len(image_train)} train / {len(image_test)} test")

    # -- 3/4. encode ------------------------------------------------------
    from . import encoders  # deferred so libfix ordering is established

    print(f"\n[3/5] encoding images (ViT) on {encoders.resolve_device()}")
    img_tr = encoders.encode_images(
        [s.payload for s in image_train], desc="image train (ViT)"
    )
    img_te = encoders.encode_images(
        [s.payload for s in image_test], desc="image test  (ViT)"
    )

    print("\n[4/5] encoding audio (AST) — this is the slow stage")
    aud_tr = encoders.encode_audio(
        [s.payload for s in audio_train], desc="audio train (AST)"
    )
    aud_te = encoders.encode_audio(
        [s.payload for s in audio_test], desc="audio test  (AST)"
    )

    # -- 5. write ---------------------------------------------------------
    print("\n[5/5] writing outputs")
    from tqdm.auto import tqdm

    shapes = {}
    outputs = [
        ("image_train", img_tr, image_train),
        ("image_test", img_te, image_test),
        ("audio_train", aud_tr, audio_train),
        ("audio_test", aud_te, audio_test),
    ]
    for name, emb, src in tqdm(outputs, desc="saving", unit="file", dynamic_ncols=True):
        meta = _audio_meta(src) if "audio" in name else _image_meta(src)
        _save(name.split("_")[1], name.split("_")[0], emb, meta)
        shapes[name] = list(emb.shape)

    counts = {
        "image_train": len(image_train), "image_test": len(image_test),
        "audio_train": len(audio_train), "audio_test": len(audio_test),
        "train_speakers": len(train_spk), "test_speakers": len(test_spk),
    }
    manifest = build_manifest(
        {"train": train_spk, "test": test_spk}, split_info, counts, shapes
    )
    config.MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(f"  [write] {config.MANIFEST_PATH.name}")

    if upload:
        from . import hf
        hf.upload(config.EMBEDDINGS_DIR, manifest)

    print("\nDone.")


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        description="Generate and publish frozen cross-modal embeddings."
    )
    p.add_argument("--force", action="store_true",
                   help="regenerate from scratch, ignoring any cached embeddings")
    p.add_argument("--upload", action="store_true",
                   help="push generated embeddings to the HuggingFace dataset repo")
    p.add_argument("--check", action="store_true",
                   help="report what exists without generating anything")
    args = p.parse_args(argv)

    try:
        run(force=args.force, upload=args.upload, check=args.check)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
