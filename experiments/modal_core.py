"""Run `run_core_baseline.py` configurations on Modal GPUs, one container each.

A core run is ~30 min of GPU time per seed (H=512 hidden units, eta 0.25), so
sweeps and multi-seed confirmations go much faster in parallel. Each job is just
the runner's argv; it reads the degraded-cue cache and clean embeddings from the
same Volume as `modal_build_cues.py` (so every cue must already be cached there)
and writes `results/<out>.json` and the trained core into the Volume.

    uv run --with modal modal run experiments/modal_core.py --sweep hardsig
    uv run --with modal modal run --detach experiments/modal_core.py --sweep hardsig4 --spawn
    uv run --with modal modal volume get --force associative-learning-data /results/core results/modal/
    uv run --with modal modal volume get --force associative-learning-data /checkpoints checkpoints/

Sweeps are named in SWEEPS below; each entry is (out_name, extra argv).
"""

from __future__ import annotations

import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
VOLUME = "associative-learning-data"

ENV = {
    "DATA_DIR": "/vol/data",
    "RESULTS_DIR": "/vol/results/core",
    "CHECKPOINT_DIR": "/vol/checkpoints",
    "WANDB_MODE": "disabled",
    "PYTHONUNBUFFERED": "1",
    "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    "_ASSOC_LIBFIX_DONE": "1",
}

ALL7 = ["--degradations", "patch", "occlusion", "pixel", "noise", "time", "truncation", "freq"]
# The best seed-0 configuration so far: 512 hard-sigmoid hidden units, eta 0.25.
HARDSIG_A = ["--methods", "core_degtrained", "--steps", "2000", "--diag-every", "250",
             "--hidden", "512", "--hidden-act", "hardsig", "--eta", "0.25",
             "--max-iters", "500", "--skip-sanity", "--save-core", *ALL7]

# Config C: A with eta 0.15 (floor -8.5) and 4k steps.
HARDSIG_C = [*HARDSIG_A, "--eta", "0.15", "--max-iters", "800", "--steps", "4000"]

# Config D: C with a cosine learning-rate schedule (round 2's loss plateaued, noisy).
HARDSIG_D = [*HARDSIG_C, "--lr-schedule", "cosine"]

# Config E: D with batch 512 and 8k steps (round 3's two best seed-0 variants).
HARDSIG_E = [*HARDSIG_D, "--batch", "512", "--steps", "8000"]

# Config F: E with a quarter of each batch drawn from clean train cues (clean
# sources are only ~4% of the degraded train cues, and E trails on full cues).
HARDSIG_F = [*HARDSIG_E, "--clean-frac", "0.25"]

SWEEPS: dict[str, list[tuple[str, list[str]]]] = {
    "smoke": [("core_modal_smoke", [*HARDSIG_A, "--seeds", "0", "--steps", "20",
                                    "--hidden", "64"])],
    "hardsig": [
        # 3-seed confirmation of config A, one container per seed.
        *((f"core_hsA_s{s}", [*HARDSIG_A, "--seeds", str(s)]) for s in (0, 1, 2)),
        # Seed-0 variants around A.
        ("core_hsA_h1024", [*HARDSIG_A, "--seeds", "0", "--hidden", "1024"]),
        ("core_hsA_eta015", [*HARDSIG_A, "--seeds", "0", "--eta", "0.15", "--max-iters", "800"]),
        ("core_hsA_lr1e-3", [*HARDSIG_A, "--seeds", "0", "--lr", "1e-3"]),
        ("core_hsA_4k", [*HARDSIG_A, "--seeds", "0", "--steps", "4000"]),
    ],
    # Round 2: combine round 1's two winners (eta 0.15, 4k steps).
    "hardsig2": [
        *((f"core_hsC_s{s}", [*HARDSIG_C, "--seeds", str(s)]) for s in (0, 1, 2)),
        ("core_hsC_h1024", [*HARDSIG_C, "--seeds", "0", "--hidden", "1024"]),
        ("core_hsC_eta010", [*HARDSIG_C, "--seeds", "0", "--eta", "0.1", "--max-iters", "1200"]),
        ("core_hsC_8k", [*HARDSIG_C, "--seeds", "0", "--steps", "8000"]),
        ("core_hsC_beta02", [*HARDSIG_C, "--seeds", "0", "--beta", "0.2"]),
    ],
    # Round 3: learning-rate decay, batch size, and decay + the round-2 seed-0 winners.
    "hardsig3": [
        *((f"core_hsD_s{s}", [*HARDSIG_D, "--seeds", str(s)]) for s in (0, 1, 2)),
        ("core_hsD_b512", [*HARDSIG_D, "--seeds", "0", "--batch", "512"]),
        ("core_hsD_lr6e-4", [*HARDSIG_D, "--seeds", "0", "--lr", "6e-4"]),
        ("core_hsD_h1024", [*HARDSIG_D, "--seeds", "0", "--hidden", "1024"]),
        ("core_hsD_8k", [*HARDSIG_D, "--seeds", "0", "--steps", "8000"]),
    ],
    # Round 4: combine batch 512 + 8k steps; ~4.5 h per container.
    "hardsig4": [
        *((f"core_hsE_s{s}", [*HARDSIG_E, "--seeds", str(s)]) for s in (0, 1, 2)),
        ("core_hsE_lr6e-4", [*HARDSIG_E, "--seeds", "0", "--lr", "6e-4"]),
    ],
    # Round 5 (seed 0): clean-cue oversampling for the full-cue gap, and combos.
    "hardsig5": [
        ("core_hsF_cf10", [*HARDSIG_E, "--seeds", "0", "--clean-frac", "0.1"]),
        ("core_hsF_s0", [*HARDSIG_F, "--seeds", "0"]),
        ("core_hsF_lr6e-4", [*HARDSIG_F, "--seeds", "0", "--lr", "6e-4"]),
        ("core_hsF_h1024", [*HARDSIG_F, "--seeds", "0", "--hidden", "1024"]),
    ],
    # Round 6: 3-seed confirmation of F + H=1024 (seed 0 is core_hsF_h1024).
    "hardsig6": [
        *((f"core_hsF_h1024_s{s}", [*HARDSIG_F, "--seeds", str(s), "--hidden", "1024"])
          for s in (1, 2)),
    ],
}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(str(ROOT))
    .env(ENV)
    .add_local_python_source("associative_learning")
    .add_local_dir(str(ROOT / "experiments"), "/root/experiments")
)

app = modal.App("associative-learning-core", image=image)
volume = modal.Volume.from_name(VOLUME)


# A10G first; L4 as fallback. max_containers=10 is the account's GPU limit.
@app.function(gpu=["A10G", "L4"], cpu=4.0, max_containers=10, memory=16384,
              volumes={"/vol": volume}, timeout=12 * 3600)
def run(out: str, argv: list[str]) -> dict:
    import sys

    sys.path.insert(0, "/root/experiments")
    import jax
    import run_core_baseline

    print(f"[{out}] devices={jax.devices()} argv={argv}")
    t0 = time.perf_counter()
    code = run_core_baseline.main([*argv, "--out", out])
    volume.commit()
    return {"out": out, "exit": code, "minutes": round((time.perf_counter() - t0) / 60, 1)}


@app.local_entrypoint()
def main(sweep: str = "hardsig", only: str = "", spawn: bool = False) -> None:
    """`--spawn` (with `modal run --detach`) submits the jobs and exits, so the
    sweep keeps running if this machine disconnects; otherwise wait for results."""
    jobs = SWEEPS[sweep]
    if only:
        keep = set(only.split(","))
        jobs = [j for j in jobs if j[0] in keep]
    print(f"launching {len(jobs)} containers: {[j[0] for j in jobs]}")
    if spawn:
        for out, argv in jobs:
            print(f"spawned {out}: {run.spawn(out, argv).object_id}")
        print(f"detached; pull later with: modal volume get --force {VOLUME} /results/core results/modal/")
        return
    for res in run.starmap(jobs, return_exceptions=True, order_outputs=False):
        print(f"FAILED: {res!r}" if isinstance(res, BaseException) else res)
    print(f"pull with: modal volume get --force {VOLUME} /results/core results/modal/")
