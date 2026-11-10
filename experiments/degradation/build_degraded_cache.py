"""Build the degraded-cue cache so the model team never has to touch the encoders.

Run from the repo root (same folder as before, experiments/degradation/):

    uv run python experiments/degradation/build_degraded_cache.py images

What it does:
  1. Re-encodes the first 100 clean MNIST test images and checks them against
     data/embeddings/image_test.npz. Stops if they don't match, because then
     every degraded embedding would be wrong too.
  2. Picks a balanced subset of the test images (default 100 per digit = 1,000),
     damages each one with every method at every retained fraction, and runs it
     through the frozen ViT.
  3. Saves everything to data/degraded/image_test_degraded.npz with arrays:
     embeddings (M, 768), key, label, method, retained, ink_kept.

Use --per-digit 1000 for the full 10k test set (slow on a CPU).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from degradation_harness import IMAGE_DEGRADATIONS, ink_retained  # noqa: E402

RETENTION_LEVELS = [0.9, 0.75, 0.5, 0.25, 0.1]  # r = 1.0 is the clean cache itself
EMB_DIR = Path("data/embeddings")
OUT_DIR = Path("data/degraded")
SEED = 0


class ViTEncoder:
    """Same recipe as generate_embeddings.py per TODO.md: grey -> RGB, ViTImageProcessor,
    mean-pool last_hidden_state (never pooler_output). The startup check proves it matches."""

    def __init__(self, batch_size: int = 64):
        import torch
        from transformers import ViTImageProcessor, ViTModel

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        name = "google/vit-base-patch16-224"
        self.proc = ViTImageProcessor.from_pretrained(name)
        self.model = ViTModel.from_pretrained(name).eval().to(self.device)
        self.batch_size = batch_size
        print(f"ViT on {self.device}")

    def __call__(self, imgs: np.ndarray) -> np.ndarray:
        """(N, 28, 28) floats in [0, 1] -> (N, 768) float32."""
        out = []
        for i in range(0, len(imgs), self.batch_size):
            chunk = imgs[i : i + self.batch_size]
            rgb = [np.repeat((np.clip(im, 0, 1) * 255).round().astype(np.uint8)[..., None], 3, axis=-1) for im in chunk]
            inputs = self.proc(images=rgb, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                h = self.model(**inputs).last_hidden_state
            out.append(h.mean(dim=1).float().cpu().numpy())
        return np.concatenate(out)


def load_mnist_test() -> tuple[np.ndarray, np.ndarray]:
    from datasets import load_dataset

    ds = load_dataset("ylecun/mnist", split="test")
    imgs = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in ds["image"]])
    return imgs, np.asarray(ds["label"])


def check_reencode(enc: ViTEncoder, imgs: np.ndarray, cached: np.ndarray, n: int = 100) -> None:
    fresh = enc(imgs[:n])
    ref = cached[:n].astype(np.float32)
    cos = (fresh * ref).sum(1) / (np.linalg.norm(fresh, axis=1) * np.linalg.norm(ref, axis=1))
    print(f"re-encode check on {n} clean images: cosine min={cos.min():.5f} mean={cos.mean():.5f}")
    if cos.min() < 0.999:
        sys.exit(
            "STOP: re-encoded images don't match the cache. Paste this output in the thread, "
            "together with the image-encoding function from generate_embeddings.py."
        )
    print("PASS")


def build_images(per_digit: int) -> None:
    clean = np.load(EMB_DIR / "image_test.npz", allow_pickle=True)
    imgs, labels = load_mnist_test()
    assert (labels == clean["label"]).all(), "MNIST test order differs from image_test.npz"
    assert clean["key"][0] == "mnist:test:0" and clean["key"][-1] == f"mnist:test:{len(labels) - 1}"

    enc = ViTEncoder()
    check_reencode(enc, imgs, clean["embeddings"])

    rng = np.random.default_rng(SEED)
    idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == d), per_digit, replace=False) for d in range(10)]))
    print(f"degrading {len(idx)} test images x {len(IMAGE_DEGRADATIONS)} methods x {len(RETENTION_LEVELS)} levels")

    rows = {k: [] for k in ("embeddings", "key", "label", "method", "retained", "ink_kept")}
    t0 = time.time()
    for method, fn in IMAGE_DEGRADATIONS.items():
        for r in RETENTION_LEVELS:
            # One seed per (method, r) so every rerun produces the identical damaged cues.
            g = np.random.default_rng([SEED, list(IMAGE_DEGRADATIONS).index(method), int(r * 1000)])
            damaged = np.stack([fn(imgs[i], r, g) for i in idx])
            rows["embeddings"].append(enc(damaged))
            rows["key"].append(clean["key"][idx])
            rows["label"].append(labels[idx])
            rows["method"].append(np.full(len(idx), method))
            rows["retained"].append(np.full(len(idx), r, dtype=np.float32))
            rows["ink_kept"].append(np.array([ink_retained(imgs[i], d) for i, d in zip(idx, damaged)], dtype=np.float32))
            print(f"  {method:14} r={r:<5} ink kept={rows['ink_kept'][-1].mean():.2f}  ({time.time() - t0:.0f}s)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "image_test_degraded.npz"
    np.savez_compressed(out, **{k: np.concatenate(v) for k, v in rows.items()})
    print(f"saved {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    im = sub.add_parser("images")
    im.add_argument("--per-digit", type=int, default=100)
    sub.add_parser("audio", help="not written yet: needs the AST code from generate_embeddings.py")
    args = p.parse_args()
    if args.cmd == "images":
        build_images(args.per_digit)
    else:
        sys.exit("Audio isn't wired up yet. Share generate_embeddings.py in the thread so it can be.")
