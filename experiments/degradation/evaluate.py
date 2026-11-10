"""Degradation evaluation: retrieval accuracy vs retained fraction, both directions.

This is the one thing the model team calls. It needs only the cached .npz files:
no encoders, no raw data.

    from evaluate import evaluate
    rows = evaluate(img_to_aud=my_model.img_to_aud, aud_to_img=my_model.aud_to_img)

Contract for a model function:
    input : (N, 768) float32 embeddings, exactly as stored in the .npz (raw, not centred)
    output: (N, 768) predicted embeddings in the OTHER modality's raw .npz space
Pass None for a direction that isn't ready yet; it is skipped.

How accuracy is scored (matches the alignment study in TODO.md):
  - centre predictions and targets with the TRAIN mean of the target modality
  - compare by cosine to the 10 digit centroids of the CLEAN held-out target set
  - correct if the nearest centroid's digit equals the cue's digit

Run it directly to score the ridge baseline (sanity check: r = 1.0 img->aud should be ~0.94):

    uv run python experiments/degradation/evaluate.py
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable

import numpy as np

EMB_DIR = Path("data/embeddings")
DEG_DIR = Path("data/degraded")

Model = Callable[[np.ndarray], np.ndarray]


def _load(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def load_all(emb_dir: Path = EMB_DIR) -> dict:
    return {name: _load(emb_dir / f"{name}.npz") for name in ("image_train", "image_test", "audio_train", "audio_test")}


def assert_no_leakage(d: dict, cues: dict | None = None) -> None:
    """Crash if anything held out for testing is visible in training."""
    for mod in ("image", "audio"):
        shared = set(d[f"{mod}_train"]["key"]) & set(d[f"{mod}_test"]["key"])
        assert not shared, f"{len(shared)} {mod} items are in both train and test, e.g. {sorted(shared)[:3]}"
    shared_spk = set(d["audio_train"]["speaker_id"]) & set(d["audio_test"]["speaker_id"])
    assert not shared_spk, f"speakers in both train and test: {sorted(shared_spk)}"
    assert len(set(d["audio_test"]["speaker_id"])) == 12, "expected 12 held-out speakers"
    for mod, c in (cues or {}).items():
        stray = set(c["key"]) - set(d[f"{mod}_test"]["key"])
        assert not stray, f"{len(stray)} degraded {mod} cues are not held-out test items"


def _unit(e: np.ndarray) -> np.ndarray:
    return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)


def _accuracy(pred: np.ndarray, cue_y: np.ndarray, bank: np.ndarray, bank_y: np.ndarray, train_mean: np.ndarray) -> float:
    cents = _unit(np.stack([(bank[bank_y == c] - train_mean).mean(0) for c in range(10)]))
    return float((np.argmax(_unit(pred - train_mean) @ cents.T, axis=1) == cue_y).mean())


def evaluate(
    img_to_aud: Model | None = None,
    aud_to_img: Model | None = None,
    emb_dir: Path = EMB_DIR,
    deg_dir: Path = DEG_DIR,
) -> list[dict]:
    d = load_all(emb_dir)
    cues = {mod: _load(deg_dir / f"{mod}_test_degraded.npz") for mod in ("image", "audio") if (deg_dir / f"{mod}_test_degraded.npz").exists()}
    assert_no_leakage(d, cues)

    directions = {
        "img->aud": (img_to_aud, "image", "audio"),
        "aud->img": (aud_to_img, "audio", "image"),
    }
    rows = []
    for name, (model, src, tgt) in directions.items():
        if model is None:
            continue
        bank, bank_y = d[f"{tgt}_test"]["embeddings"], d[f"{tgt}_test"]["label"]
        train_mean = d[f"{tgt}_train"]["embeddings"].mean(0)

        # r = 1.0: the clean held-out cues straight from the cache.
        clean = d[f"{src}_test"]
        acc = _accuracy(model(clean["embeddings"]), clean["label"], bank, bank_y, train_mean)
        rows.append({"direction": name, "method": "clean", "retained": 1.0, "accuracy": acc, "n": len(clean["label"])})

        if src not in cues:
            print(f"[{name}] no degraded {src} cache yet, only the clean point was scored")
            continue
        c = cues[src]
        for method in dict.fromkeys(c["method"]):
            for r in sorted(set(c["retained"][c["method"] == method]), reverse=True):
                m = (c["method"] == method) & (c["retained"] == r)
                acc = _accuracy(model(c["embeddings"][m]), c["label"][m], bank, bank_y, train_mean)
                rows.append({"direction": name, "method": str(method), "retained": float(r), "accuracy": acc, "n": int(m.sum())})
    return rows


def print_table(rows: list[dict]) -> None:
    print(f"{'direction':10} {'method':14} {'r':>5} {'accuracy':>9} {'n':>6}")
    for row in rows:
        print(f"{row['direction']:10} {row['method']:14} {row['retained']:>5.2f} {row['accuracy']:>9.3f} {row['n']:>6}")


def save_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {path}")


def ridge_baseline(d: dict, src: str, tgt: str, n_pairs: int = 20_000, lam: float = 1.0, seed: int = 0) -> Model:
    """The linear baseline from TODO.md (~0.94 img->aud on clean cues). Fit on TRAIN only."""
    rng = np.random.default_rng(seed)
    S, T = d[f"{src}_train"], d[f"{tgt}_train"]
    s_mean, t_mean = S["embeddings"].mean(0), T["embeddings"].mean(0)
    si = rng.integers(0, len(S["label"]), n_pairs)
    by_digit = {c: np.flatnonzero(T["label"] == c) for c in range(10)}
    ti = np.array([rng.choice(by_digit[y]) for y in S["label"][si]])
    X = _unit(S["embeddings"][si] - s_mean)
    Y = _unit(T["embeddings"][ti] - t_mean)
    W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
    return lambda e: _unit(e - s_mean) @ W + t_mean


if __name__ == "__main__":
    d = load_all()
    rows = evaluate(img_to_aud=ridge_baseline(d, "image", "audio"), aud_to_img=ridge_baseline(d, "audio", "image"))
    print_table(rows)
    save_csv(rows, Path("results/degradation_ridge_baseline.csv"))
