"""First steps for the degradation harness.

Put this file and degradation_harness.py in the same folder inside the repo,
e.g. experiments/degradation/, then run from the repo root:

    uv run python experiments/degradation/first_steps.py picture
    uv run python experiments/degradation/first_steps.py inspect
    uv run python experiments/degradation/first_steps.py check --npz data/embeddings/<file>.npz

`picture` -> saves degradation_grid.png (one digit, 4 methods x 4 retention levels)
`inspect` -> lists every cached .npz and the arrays inside it
`check`   -> re-encodes 100 clean MNIST test images and compares with the cached ones
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from degradation_harness import IMAGE_DEGRADATIONS, ink_retained  # noqa: E402

LEVELS = [1.0, 0.75, 0.5, 0.25]


def load_mnist_test(n: int) -> tuple[np.ndarray, np.ndarray]:
    """First n MNIST test images as (n, 28, 28) floats in [0, 1], plus labels."""
    from datasets import load_dataset

    ds = load_dataset("ylecun/mnist", split=f"test[:{n}]")
    imgs = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in ds["image"]])
    return imgs, np.asarray(ds["label"])


def cmd_picture(_args) -> None:
    import matplotlib.pyplot as plt

    imgs, labels = load_mnist_test(1)
    x = imgs[0]
    fig, axes = plt.subplots(len(IMAGE_DEGRADATIONS), len(LEVELS), figsize=(8, 8))
    for row, (name, fn) in enumerate(IMAGE_DEGRADATIONS.items()):
        rng = np.random.default_rng(0)
        for col, r in enumerate(LEVELS):
            ax = axes[row, col]
            ax.imshow(fn(x, r, rng), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(f"r = {r}")
            if col == 0:
                ax.set_ylabel(name)
    fig.suptitle(f"MNIST test #0 (digit {labels[0]})")
    fig.tight_layout()
    fig.savefig("degradation_grid.png", dpi=120)
    print("saved degradation_grid.png")

    # Numeric check: fraction of the digit's ink that survives should be about r,
    # averaged over 100 test digits x 20 random draws.
    many, _ = load_mnist_test(100)
    for name, fn in IMAGE_DEGRADATIONS.items():
        if name == "noise":
            continue
        rng = np.random.default_rng(0)
        fracs = [np.mean([ink_retained(d, fn(d, r, rng)) for d in many for _ in range(20)]) for r in LEVELS]
        print(f"{name:14} ink kept: " + ", ".join(f"{f:.2f}" for f in fracs))


def cmd_inspect(_args) -> None:
    files = sorted(Path("data").rglob("*.npz"))
    if not files:
        print("No .npz under data/ - run: uv run generate_embeddings.py --download")
        return
    for f in files:
        print(f"\n{f}")
        with np.load(f, allow_pickle=True) as z:
            for k in z.files:
                print(f"  {k:20} shape={z[k].shape} dtype={z[k].dtype}  first={z[k].ravel()[:3]}")


def encode_images_vit(imgs: np.ndarray) -> np.ndarray:
    """Re-implementation from TODO.md notes. PREFER importing the repo's own function
    from generate_embeddings.py if it has one - then this check tests the real code."""
    import torch
    from transformers import ViTImageProcessor, ViTModel

    name = "google/vit-base-patch16-224"
    proc = ViTImageProcessor.from_pretrained(name)
    model = ViTModel.from_pretrained(name).eval()
    rgb = [np.repeat((im * 255).astype(np.uint8)[..., None], 3, axis=-1) for im in imgs]
    with torch.no_grad():
        out = model(**proc(images=rgb, return_tensors="pt"))
    return out.last_hidden_state.mean(dim=1).numpy()  # mean-pool, never pooler_output


def cmd_check(args) -> None:
    with np.load(args.npz, allow_pickle=True) as z:
        cached = z[args.key].astype(np.float32)
    imgs, _ = load_mnist_test(args.n)
    fresh = encode_images_vit(imgs)
    cached = cached[: args.n]

    cos = (fresh * cached).sum(1) / (np.linalg.norm(fresh, axis=1) * np.linalg.norm(cached, axis=1))
    print(f"cosine(fresh, cached): min={cos.min():.5f} mean={cos.mean():.5f}")
    print(f"max abs diff: {np.abs(fresh - cached).max():.5f}")
    if cos.min() > 0.999:
        print("PASS - re-encoding reproduces the cached embeddings")
    else:
        print("FAIL - see the troubleshooting notes in the thread")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("picture")
    sub.add_parser("inspect")
    c = sub.add_parser("check")
    c.add_argument("--npz", required=True, help="cached MNIST *test* image embeddings file")
    c.add_argument("--key", default="embeddings", help="array name inside the .npz (see `inspect`)")
    c.add_argument("--n", type=int, default=100)
    args = p.parse_args()
    {"picture": cmd_picture, "inspect": cmd_inspect, "check": cmd_check}[args.cmd](args)
