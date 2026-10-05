"""Shared configuration: env loading, paths, constants.

Import this before torch wherever CUDA is used, so the Linux library
bootstrap runs first.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

LIBFIX_DONE = "_ASSOC_LIBFIX_DONE"


def apply_cuda_libfix() -> None:
    """Prepend torch's bundled CUDA libs on Linux and re-exec once.

    Nix puts its cuda12.9 cuDNN (9.22) on LD_LIBRARY_PATH, which shadows the
    cuDNN 9.24 that torch 2.14+cu130 bundles and breaks every cuDNN-backed op
    (e.g. ViT's patch-embedding conv). Re-executing with torch's own lib dirs
    first resolves it. No-op on Windows/macOS.
    """
    if not sys.platform.startswith("linux") or os.environ.get(LIBFIX_DONE):
        return
    # Under pytest, skip the re-exec: it happens after pytest redirects stdout,
    # so pytest's own output is discarded and the run looks silently successful.
    # Tests do not need cuDNN, so this is safe; GPU tests should run as scripts
    # (or set _ASSOC_LIBFIX_DONE=1 after applying the fix themselves).
    if "pytest" in sys.modules:
        return
    try:
        import nvidia
    except ImportError:
        return

    import glob

    dirs = sorted(
        d
        for d in glob.glob(os.path.join(os.path.dirname(nvidia.__file__), "*", "lib"))
        if os.path.isdir(d)
    )
    if not dirs:
        return

    cur = os.environ.get("LD_LIBRARY_PATH", "")
    if dirs[0] in cur.split(os.pathsep):
        return
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(dirs + ([cur] if cur else []))
    os.environ[LIBFIX_DONE] = "1"

    # Flush before exec: os.execv replaces the process, so anything still
    # buffered would be silently discarded (this made `pytest` print nothing).
    sys.stdout.flush()
    sys.stderr.flush()

    # Rebuild argv from sys.orig_argv rather than sys.argv: the latter is only
    # valid for normal script runs (-c includes the code as an element, and
    # callers may have overwritten it).
    orig = getattr(sys, "orig_argv", None)
    if orig:
        os.execv(sys.executable, list(orig))
    elif sys.argv and sys.argv[0] and not sys.argv[0].startswith("-"):
        os.execv(sys.executable, [sys.executable, *sys.argv])
    # No usable argv: fall back to ctypes preloading, already attempted above.
    # (Not executing anything is safer than exec'ing a bad command line.)


apply_cuda_libfix()


def load_env() -> None:
    """Load .env if present (does not override real environment variables)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    root = Path(__file__).resolve().parents[2]
    load_dotenv(root / ".env", override=False)


load_env()

# Quiet the libraries' own noisy output so our tqdm bars are legible.
# (Must be set before huggingface_hub / transformers are imported.)
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# --- paths -----------------------------------------------------------------
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
EMBEDDINGS_DIR = Path(os.getenv("EMBEDDINGS_DIR", DATA_DIR / "embeddings"))
DEGRADED_DIR = Path(os.getenv("DEGRADED_DIR", DATA_DIR / "degraded"))
MANIFEST_PATH = EMBEDDINGS_DIR / "MANIFEST.json"
RAW_IMAGES_DIR = DATA_DIR / "images"
RAW_AUDIO_DIR = DATA_DIR / "audio"

# --- HuggingFace -----------------------------------------------------------
HF_TOKEN = os.getenv("HF_TOKEN") or None
HF_DATASET_REPO = os.getenv("HF_DATASET_REPO", "")
HF_DATASET_REVISION = os.getenv("HF_DATASET_REVISION", "main")

# source datasets
IMAGES_REPO = "ylecun/mnist"
AUDIO_REPO = "gilkeyio/AudioMNIST"

# --- frozen encoders -------------------------------------------------------
IMAGE_ENCODER = os.getenv("IMAGE_ENCODER", "google/vit-base-patch16-224")
AUDIO_ENCODER = os.getenv("AUDIO_ENCODER", "MIT/ast-finetuned-audioset-10-10-0.4593")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))
EMBEDDING_DTYPE = os.getenv("EMBEDDING_DTYPE", "float32")

# How `last_hidden_state` (B, T, D) is reduced to (B, D). "mean" is the default
# because the ViT/AST checkpoints we use ship classification heads with no
# pooler weights — their `pooler_output` is randomly initialised.
POOLING = os.getenv("POOLING", "mean")

# Audio: mask out AST's padding before pooling. AST pads every clip to 10.24 s
# while AudioMNIST clips are ~0.65 s (~94% padding), which otherwise dominates
# the pooled vector. Measured effect: audio digit probe 0.779 -> 0.819.
AUDIO_MASK_PADDING = os.getenv("AUDIO_MASK_PADDING", "1").lower() not in ("0", "false", "no")

# --- audio front-end -------------------------------------------------------
AUDIO_TARGET_SR = 16000  # AST expects 16 kHz

# --- split -----------------------------------------------------------------
TEST_SPEAKERS = int(os.getenv("TEST_SPEAKERS", "12"))
SPLIT_SEED = int(os.getenv("SPLIT_SEED", "0"))

# --- batching --------------------------------------------------------------
IMAGE_BATCH = int(os.getenv("IMAGE_BATCH", "128"))
AUDIO_BATCH = int(os.getenv("AUDIO_BATCH", "32"))

# --- experiment tracking (optional) ----------------------------------------
# wandb is opt-in: with no API key, or WANDB_MODE=disabled, tracking no-ops and
# training proceeds normally. See tracking.py.
# Entity and project are fixed team-wide so all runs share one dashboard.
# `group`/`tags`/`name` are per-experiment and passed at launch, not read here.
WANDB_API_KEY = os.getenv("WANDB_API_KEY") or None
WANDB_PROJECT = os.getenv("WANDB_PROJECT", "eq_prop")
WANDB_ENTITY = os.getenv("WANDB_ENTITY", "associative-learning")
WANDB_MODE = os.getenv("WANDB_MODE", "online")

# --- results ---------------------------------------------------------------
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", PROJECT_ROOT / "results"))

NUM_DIGITS = 10

# --- EqProp core (see eqprop.py) -------------------------------------------
# Defaults only; experiments override these per run (e.g. beta sweeps) rather
# than editing this file, exactly as group/tags are passed at launch.
#   beta      nudging factor. Finite beta biases the gradient; symmetric nudging
#             cancels the O(beta) term but small beta keeps it tiny.
#   eta       Forward-Euler step. Stability needs eta * ||W||_2 < 2 (tanh slope
#             <= 1); the contractive init keeps ||W||_2 well below 1.
#   max_iters hard cap on the equilibrium solve, so a bad batch can't hang.
CORE_BETA = float(os.getenv("CORE_BETA", "0.1"))
CORE_ETA = float(os.getenv("CORE_ETA", "0.5"))
CORE_MAX_ITERS = int(os.getenv("CORE_MAX_ITERS", "100"))
CORE_TOL = float(os.getenv("CORE_TOL", "1e-5"))
CORE_LR = float(os.getenv("CORE_LR", "3e-4"))
# Weight decay on W, which also keeps the relaxation contractive: the learned
# cross-modal map wants ||W|| near 1, and without decay a long run can push the
# spectral radius above eta's stability bound (measured: ~1.1 after 150 steps).
CORE_WEIGHT_DECAY = float(os.getenv("CORE_WEIGHT_DECAY", "1e-4"))
# W ~ gain/sqrt(N) keeps the spectral radius below 1 (contractive init).
# A symmetric random matrix with entry std gain/sqrt(N) has radius ~2*gain,
# so 0.3 gives ~0.6: comfortably contractive under eta=0.5.
CORE_INIT_GAIN = float(os.getenv("CORE_INIT_GAIN", "0.3"))
