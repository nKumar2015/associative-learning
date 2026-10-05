"""Input-space degradations, parameterised by the retained fraction `r`.

Degradation is applied to raw inputs *before* the frozen encoder, so masked
content is genuinely absent (cached embeddings cannot express this).

Masks are nested across `r`: everything random about a sample's mask is drawn
once from `(seed, index)`, and `r` only sets how much of it is kept. The
retained set at r=0.5 is therefore a subset of r=0.75, and every imputation
mode sees identical masks, so curves compare like with like.

* image `patch`: random 4x4 patches; a fixed per-sample patch ordering.
* image `occlusion`: one square block over ~(1 - r) of the image, at a fixed
  per-sample relative position, so a smaller r gives a containing block.
* audio `time`: random 4-frame chunks of the real frames; a fixed ordering.
* audio `truncation`: only the first r fraction of the real frames.

Audio masks never touch AST's padding frames. `keep` masks are boolean with
True = retained.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

IMAGE_PATCH = 4  # 28x28 MNIST -> 7x7 grid of 4x4 patches
AUDIO_CHUNK = 4  # fbank frames per masking unit (40 ms at a 10 ms hop)

IMPUTATIONS = ("none", "mean")


def _n_keep(n_units: int, r: float) -> int:
    if not 0.0 <= r <= 1.0:
        raise ValueError(f"retained fraction must be in [0, 1], got {r}")
    return n_units if r >= 1.0 else max(1 if r > 0 else 0, round(r * n_units))


def _unit_order(n_units: int, seed: int, index: int) -> np.ndarray:
    return np.random.default_rng([seed, index]).permutation(n_units)


def impute(x: np.ndarray, keep: np.ndarray, fill: np.ndarray | float) -> np.ndarray:
    """Replace non-retained entries of `x` with `fill` (broadcast)."""
    return np.where(keep, x, np.broadcast_to(fill, x.shape)).astype(x.dtype)


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------
def patch_mask(img: np.ndarray, r: float, seed: int, index: int) -> np.ndarray:
    """Keep mask hiding random 4x4 patches of a (28, 28) image; retains round(r*49)."""
    g = img.shape[0] // IMAGE_PATCH
    order = _unit_order(g * g, seed, index)
    grid = np.zeros(g * g, dtype=bool)
    grid[order[: _n_keep(g * g, r)]] = True
    return np.kron(grid.reshape(g, g), np.ones((IMAGE_PATCH, IMAGE_PATCH), dtype=bool))


def occlusion_mask(img: np.ndarray, r: float, seed: int, index: int) -> np.ndarray:
    """Keep mask hiding one square block of side round(H * sqrt(1 - r)).

    The block's top-left is floor(u * (H - side)) for a per-sample u in [0, 1)
    per axis. For a larger side the start moves left by at most the growth in
    side, so the block at a smaller r always contains the one at a larger r.
    """
    if not 0.0 <= r <= 1.0:
        raise ValueError(f"retained fraction must be in [0, 1], got {r}")
    h, w = img.shape[:2]
    side = round(h * np.sqrt(1.0 - r))
    u, v = np.random.default_rng([seed, index]).random(2)
    top, left = int(u * (h - side)), int(v * (w - side))
    keep = np.ones((h, w), dtype=bool)
    keep[top : top + side, left : left + side] = False
    return keep


IMAGE_MASKS = {"patch": patch_mask, "occlusion": occlusion_mask}


def degrade_images(
    imgs: list[np.ndarray], r: float, fill: np.ndarray | float, seed: int,
    indices: list[int] | None = None, kind: str = "patch",
) -> list[np.ndarray]:
    """Mask each (28, 28) uint8 image with `IMAGE_MASKS[kind]` and fill hidden pixels."""
    mask_fn = IMAGE_MASKS[kind]
    indices = indices if indices is not None else list(range(len(imgs)))
    out = []
    for img, i in zip(imgs, indices, strict=True):
        keep = mask_fn(img, r, seed, i)
        filled = impute(img.astype(np.float32), keep, fill)
        out.append(np.clip(np.rint(filled), 0, 255).astype(np.uint8))
    return out


# --------------------------------------------------------------------------
# Audio (operates on AST's normalised fbank, (1024, 128))
# --------------------------------------------------------------------------
def time_mask(fbank: np.ndarray, n_real_frames: int, r: float, seed: int, index: int) -> np.ndarray:
    """Keep mask over the real frames only, in 4-frame chunks; padding is untouched."""
    n_chunks = -(-n_real_frames // AUDIO_CHUNK)
    order = _unit_order(n_chunks, seed, index)
    kept = np.zeros(n_chunks, dtype=bool)
    kept[order[: _n_keep(n_chunks, r)]] = True
    frames = np.repeat(kept, AUDIO_CHUNK)[:n_real_frames]
    keep = np.ones(fbank.shape, dtype=bool)
    keep[:n_real_frames] = frames[:, None]
    return keep


def truncation_mask(
    fbank: np.ndarray, n_real_frames: int, r: float, seed: int, index: int,
) -> np.ndarray:
    """Keep only the first r fraction of the real frames; padding is untouched.

    Deterministic, so `seed` / `index` are unused (kept for a uniform signature).
    """
    keep = np.ones(fbank.shape, dtype=bool)
    keep[_n_keep(n_real_frames, r) : n_real_frames] = False
    return keep


AUDIO_MASKS = {"time": time_mask, "truncation": truncation_mask}


def fbank_mask_transform(r: float, fill: np.ndarray | float, seed: int, kind: str = "time"):
    """Build an `encoders.encode_audio` fbank_transform applying `AUDIO_MASKS[kind]`."""
    from .encoders import n_fbank_frames

    mask_fn = AUDIO_MASKS[kind]

    def transform(values: torch.Tensor, n_samples: list[int], indices: Sequence[int]) -> torch.Tensor:
        arr = values.cpu().numpy()
        for b, (n, i) in enumerate(zip(n_samples, indices, strict=True)):
            keep = mask_fn(arr[b], n_fbank_frames(n), r, seed, i)
            arr[b] = impute(arr[b], keep, fill)
        return torch.from_numpy(arr).to(values.device, values.dtype)

    return transform
