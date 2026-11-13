"""Build the degraded-cue cache (`data/degraded/`) on Modal GPUs, in parallel.

Re-encoding degraded cues through the frozen ViT / AST encoders is the slow part
of every baseline and core evaluation (~2.5 h per seed on a laptop). The cache
files are independent per (modality, degradation, impute, r, n, seed, split), so
this fans one container out per (seed, split, degradation group) and writes into
a Modal Volume. Pull the results back with the `modal volume get` line below and
every local run (`run_linear_baseline.py`, `run_infonce_baseline.py`, core
scoring) reads them as `[cache]` hits.

The work is exactly `harness.build_test_cues` / `harness.build_train_cues` with
their defaults (n=1000 test, n=3000 train, the same retain levels and seeds), so
cache keys match local runs. Encoder weights are baked into the image.

One-time setup (raw data + clean embeddings into the volume):

    uv run --with modal modal volume create associative-learning-data
    for d in embeddings images audio; do
      uv run --with modal modal volume put associative-learning-data data/$d /data/$d
    done

Run (every implemented degradation, seeds 0-2, test + train cues):

    uv run --with modal modal run experiments/modal_build_cues.py
    uv run --with modal modal run experiments/modal_build_cues.py --smoke   # tiny n, 1 seed

Pull the cache back (into data/degraded/):

    uv run --with modal modal volume get --force associative-learning-data /data/degraded data/
"""

from __future__ import annotations

import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
VOLUME = "associative-learning-data"
DATA_DIR = "/vol/data"

# Each group is one container per (seed, split). Every group needs >= 1 type per
# modality (harness.check_degradations), and no two groups share a type, so no two
# containers ever write the same cache file. Audio (AST) dominates the cost, so the
# audio types are spread one per group and the cheap image types fill in around them.
GROUPS = (
    {"image": ("patch", "noise"), "audio": ("time",)},
    {"image": ("occlusion",), "audio": ("truncation",)},
    {"image": ("pixel",), "audio": ("freq",)},
)

ENV = {
    "DATA_DIR": DATA_DIR,
    "HF_HOME": "/models",
    "WANDB_MODE": "disabled",
    "PYTHONUNBUFFERED": "1",
    # config.apply_cuda_libfix re-execs to dodge a Nix cuDNN clash; not needed here.
    "_ASSOC_LIBFIX_DONE": "1",
}


def _download_encoders() -> None:
    from transformers import ASTFeatureExtractor, ASTModel, ViTImageProcessor, ViTModel

    vit = "google/vit-base-patch16-224"
    ast = "MIT/ast-finetuned-audioset-10-10-0.4593"
    ViTImageProcessor.from_pretrained(vit)
    ViTModel.from_pretrained(vit)
    ASTFeatureExtractor.from_pretrained(ast)
    ASTModel.from_pretrained(ast)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(str(ROOT))
    .env(ENV)
    .run_function(_download_encoders)
    .add_local_python_source("associative_learning")
)

app = modal.App("associative-learning-cues", image=image)
volume = modal.Volume.from_name(VOLUME, create_if_missing=True)


# Fallback list: Modal takes the first type with capacity. All three fit AST at
# batch 32 easily; the encoders run under fp16 autocast, which T4 supports.
# max_containers=10 matches the account's concurrent-GPU limit; the rest queue.
@app.function(
    gpu=["A10G", "L4", "T4"], cpu=8.0, max_containers=10, memory=16384, volumes={"/vol": volume}, timeout=4 * 3600,
)
def build(
    split: str, seed: int, image_degs: list[str], audio_degs: list[str],
    n: int, n_train: int, sanity: bool,
) -> dict:
    from associative_learning import config, encoders, harness

    degs = {"image": tuple(image_degs), "audio": tuple(audio_degs)}
    print(f"[{split} s{seed}] {degs} on {encoders.resolve_device()}")
    before = set(p.name for p in config.DEGRADED_DIR.glob("*.npz"))
    t0 = time.perf_counter()
    info: dict = {}
    if split == "test":
        cues = harness.build_test_cues(
            n=n, seed=seed, degradations=degs, skip_sanity=not sanity,
        )
        info["sanity"] = cues.sanity
    else:
        harness.build_train_cues(n=n_train, seed=seed, degradations=degs)
    volume.commit()
    after = set(p.name for p in config.DEGRADED_DIR.glob("*.npz"))
    return {
        "split": split, "seed": seed, **degs,
        "minutes": round((time.perf_counter() - t0) / 60, 1),
        "new_files": len(after - before), **info,
    }


@app.local_entrypoint()
def main(
    seeds: str = "0,1,2", splits: str = "test,train",
    n: int = 1000, n_train: int = 3000, smoke: bool = False,
) -> None:
    seed_list = [int(s) for s in seeds.split(",")]
    split_list = splits.split(",")
    groups = GROUPS
    if smoke:
        seed_list, n, n_train, groups = [0], 20, 20, GROUPS[:1]
    jobs = [
        (split, seed, list(g["image"]), list(g["audio"]), n, n_train, gi == 0)
        for seed in seed_list for split in split_list for gi, g in enumerate(groups)
    ]
    print(f"launching {len(jobs)} containers (n={n}, n_train={n_train})")
    failed = 0
    for res in build.starmap(jobs, return_exceptions=True, order_outputs=False):
        if isinstance(res, BaseException):
            failed += 1
            print(f"FAILED: {res!r}")
        else:
            print(res)
    print(f"done: {len(jobs) - failed}/{len(jobs)} ok")
    print(f"pull with: modal volume get --force {VOLUME} /data/degraded data/")
