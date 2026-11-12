# TASKS — Cross-Modal Associative Memory

**Goal.** Train a symmetric recurrent core (Equilibrium Propagation) that maps between frozen
image and audio embeddings, such that it can recover one modality from a **degraded** cue of
the other — and generalize to **unseen** items.

Full technical detail and debugging history: `TODO.md`. Proposal (frozen, read-only):
`research.md`.

---

## Status at a glance

| Area | Status |
|---|---|
| Embedding pipeline (generate, verify, publish) | ✅ Done |
| Decoder feasibility | ✅ Prototyped |
| **The core (EqProp)** | 🟡 **Implemented (`eqprop.py`); degraded-cue scoring through the harness pending** |
| Degradation harness | ✅ Done for 7 types (image patch / occlusion / pixel dropout / noise, audio time / truncation / frequency band); baselines scored on the original 4 only |
| Baselines | 🟡 Linear + InfoNCE done (clean + degradation-trained); DEQ, ESN not started |
| Evaluation + writeup | ⬜ Not started |

**Foundation is ready.** 100k verified embeddings (70k MNIST images, 30k AudioMNIST clips,
768-d) are on HuggingFace. You do **not** need a GPU to start — a Read token is enough.

## Quick start

```bash
git clone <repo> && cd associative-learning
uv sync
cp .env.example .env        # add your HF_TOKEN (Read token is enough)

uv run generate_embeddings.py --download   # ~285 MB, one time
uv run pytest                              # 12 sanity checks, ~1s
uv run ruff check .                        # lint
```

First thing to try — a smoke run of the training template (verifies data, tracking and
result-writing all work on your machine, in seconds):

```bash
uv run python src/associative_learning/train_template.py --smoke --group smoke --tag <you>
```

### What's in the box (use it, don't rebuild it)

| Import | Use |
|---|---|
| `from associative_learning import data` | `data.load_all("train")` → (image, audio); `data.sample_pairs(...)` → digit-matched batches |
| `from associative_learning import tracking` | `Tracker(...)` for wandb, `save_result(...)` for durable records, `METRIC_*` canonical names |
| `from associative_learning import config` | every setting, loaded from `.env` |
| `src/associative_learning/train_template.py` | **copy this** rather than writing a training loop from scratch |

**Do not write your own loader or pairing logic.** Pairing is a Cartesian product over digits
(see `TODO.md`); if experiments pair differently, their results stop being comparable.

`experiments/` holds the analysis scripts behind the numbers in `TODO.md`
(alignment study, encoder ablation, decoder feasibility) — they are throwaway-style
scripts, excluded from lint, and are useful as worked examples of the data API.

---

## A. The core — Equilibrium Propagation  ← critical path

The main research contribution. Highest risk: the proposal itself flags convergence stability
as the primary failure mode.

- [ ] Energy function + symmetric weight matrix over the joint 1,536-d state
- [ ] `jax.lax.while_loop` equilibrium solver (with iteration cap so a bad batch can't hang)
- [ ] `jax.custom_vjp` — free phase in forward, nudged phase in backward
- [ ] **Symmetric nudging** (free, +β, −β) — required to cancel finite-β gradient bias
- [ ] `vmap` + `jit` the training step
- [ ] Truncated-BPTT fallback (if EqProp proves unstable)
- [ ] Convergence diagnostics: iterations to equilibrium, divergence rate

## B. Degradation harness  ← required to measure the actual claim

Without this, there is no way to test the project's goal.

- Degradation functions (`degrade.py`), parameterised by *retained fraction*, masks nested
  across r and seeded per sample:
  - [x] images: patch masking, occlusion
  - [x] images: pixel dropout, noise
  - [x] audio: time-frame masking, truncation
  - [x] audio: frequency-band masking
- [x] Re-encode path: degrade **before** the frozen encoder (cached `.npz` can't express masking);
  degraded embeddings cached in `data/degraded/`, keyed by seed and checked by key on load
- [x] Held-out protocol: unseen speakers **and** unseen images, with leakage assertions
  (`harness.assert_no_leakage`; degraded-train cues use a separate seed and train keys only)
- [x] Metrics: target-modality retrieval accuracy vs retention, both directions — `centroid`
  (nearest train-class centroid) and `nn` (1-NN on the clean test gallery), plus a
  within-modality, no-map reference (`harness.score_within`)
- [x] `--degradations` bug fixed: both runners rejected `noise` (choices were built from
  `IMAGE_MASKS` only). Valid names now come from one place, `harness.DEGRADATION_CHOICES` /
  `harness.split_degradations` (derived from `ALL_DEGRADATIONS`); guarded by `tests/test_runners.py`.
  The default stays the original 4 types, so committed results and caches are unchanged.
- [ ] Score linear + InfoNCE baselines on pixel dropout, noise, frequency band. The existing
  baseline results were **degtrained and scored on the original 4 types only**. `*_degtrained`
  always trains on exactly the `--degradations` set it is scored on (one dict feeds both
  `build_test_cues` and `build_train_cues`), so the 7-type run retrains it on all 7. That
  changes the original-4 numbers too, so it writes to new result files. Run linear first: it
  encodes and caches every degraded cue (needs a GPU and `data/degraded/` space; ~2.5 h per seed for
  4 types on an RTX 4050, so expect more for 7). InfoNCE then reuses the caches on the same machine:
  ```bash
  uv run experiments/run_linear_baseline.py --seeds 0 1 2 --n 1000 --n-train-degraded 3000 \
      --degradations patch occlusion pixel noise time truncation freq --result-name baseline_linear_all7
  XLA_PYTHON_CLIENT_PREALLOCATE=false uv run experiments/run_infonce_baseline.py \
      --seeds 0 1 2 --n 1000 --n-train-degraded 3000 \
      --degradations patch occlusion pixel noise time truncation freq \
      --result-name baseline_infoNCE_all7 --linear-result baseline_linear_all7
  ```

New methods plug in through `harness.build_test_cues` + `harness.score`; see "How to score a
new method" in `src/associative_learning/harness.py`.

## C. Decoders  ← mildly specified, feasibility proven

Turns embeddings back into something human-checkable. Already prototyped at 0.54–0.62
variance explained.

- [ ] Image decoder head (ViT 768 → 28×28 pixels)
- [ ] Audio decoder head (AST 768 → log-mel)
- [ ] Mel → waveform (pseudo-inverse + Griffin-Lim — no new model needed)
- [ ] Reconstruction quality metrics (spectral distance, digit-preservation probe)

## D. Baselines  ← required for any credible claim

- [x] **Linear map + imputation** — the fair partial-cue comparison
  (`baselines/linear.py`, `experiments/run_linear_baseline.py`, `results/baseline_linear.json`).
  Two variants, scored on identical cues:
  - `linear_clean`: ridge map fitted on clean label-matched train pairs; degraded cues get
    only imputation (zero/silence or train-mean fill).
  - `linear_degtrained`: ridge map fitted on degraded, re-encoded TRAIN cues (3,000 per
    modality, every degradation type, r ∈ {1, 0.75, 0.5, 0.25, 0.1}, both fills) mapped to clean
    label-matched targets. Was the bar for the core; `infonce_degtrained` (below) is now higher.

### Linear baseline results

Original 4 degradation types (`linear_degtrained` trained and scored on these only). Mean ± std
over seeds 0, 1, 2; n = 1,000 test items per modality (unseen images, unseen
speakers). Centroid metric, 1-NN in brackets, better of the two fills at each point. "Own
modality" scores the degraded cue against its own modality's centroids with no map: a no-map
reference, **not** an upper bound (the label-mediated ridge map acts as a supervised projection
and beats it even on full cues). Chance is 0.10. Full record: `results/baseline_linear.json`.

| Cue (direction) | r | `linear_clean` | `linear_degtrained` | Own modality |
|---|---|---|---|---|
| Image, full cue (img→aud) | 1.0 | 0.939 ± 0.005 [0.898] | 0.877 ± 0.010 [0.820] | 0.810 ± 0.011 |
| Image patch | 0.5 | 0.300 ± 0.008 [0.275] | **0.516 ± 0.007** [0.476] | 0.232 ± 0.008 |
| Image patch | 0.1 | 0.139 ± 0.020 [0.128] | **0.206 ± 0.004** [0.201] | 0.112 ± 0.006 |
| Image occlusion | 0.5 | 0.108 ± 0.006 [0.104] | **0.311 ± 0.003** [0.284] | 0.104 ± 0.002 |
| Image occlusion | 0.1 | 0.100 ± 0.000 [0.100] | 0.108 ± 0.001 [0.108] | 0.100 ± 0.000 |
| Audio, full cue (aud→img) | 1.0 | 0.925 ± 0.014 [0.902] | 0.881 ± 0.006 [0.853] | 0.824 ± 0.009 |
| Audio time mask | 0.5 | 0.413 ± 0.005 [0.359] | **0.673 ± 0.020** [0.644] | 0.343 ± 0.006 |
| Audio time mask | 0.1 | 0.148 ± 0.020 [0.133] | **0.335 ± 0.009** [0.308] | 0.152 ± 0.004 |
| Audio truncation | 0.5 | 0.611 ± 0.013 [0.565] | **0.811 ± 0.005** [0.771] | 0.570 ± 0.010 |
| Audio truncation | 0.1 | 0.128 ± 0.020 [0.113] | **0.238 ± 0.019** [0.223] | 0.152 ± 0.016 |

Training on degraded cues costs ~0.05 on full cues and gains 0.1–0.3 under degradation. A single
contiguous occlusion is far harder than scattered patches at the same r. Reproduce with
`uv run experiments/run_linear_baseline.py --seeds 0 1 2 --n 1000 --n-train-degraded 3000`
(~2.5 h per seed on an RTX 4050 laptop on first run; cached re-encodes make reruns minutes).

- [x] **InfoNCE dual encoder** (proposal's standard baseline)
  (`baselines/infonce.py`, `experiments/run_infonce_baseline.py`, `results/baseline_infoNCE.json`).
  MLP heads 768 → 512 → 128, symmetric InfoNCE with learnable τ and **label-aware positives**
  (every same-digit item in the batch counts as a match, since pairing is label-mediated).
  Predictions reach the target's prepared space by **retrieval decode**: a softmax at τ over a
  10k clean-train bank of the target modality, returning the weighted mean of the bank's prepared
  vectors. Same two variants as linear (`infonce_clean`, `infonce_degtrained`), same cues and
  metrics. Ablation flags: `--positives diag` (plain CLIP), `--decode ridge`. Run with
  `XLA_PYTHON_CLIENT_PREALLOCATE=false uv run experiments/run_infonce_baseline.py --seeds 0 1 2`
  (reuses the linear run's cached cues; writes `results/baseline_infoNCE.json`).

### InfoNCE baseline results

Same protocol, cues, seeds and format as the linear table: original 4 types, used for both
degtrained training and scoring (centroid, 1-NN in brackets, better
fill). **Bold** = best of the three. Default settings (2,000 steps, batch 256, d = 128); each
variant trains in ~1 min per seed on an RTX 4050 laptop.

| Cue (direction) | r | `linear_degtrained` | `infonce_clean` | `infonce_degtrained` |
|---|---|---|---|---|
| Image, full cue (img→aud) | 1.0 | 0.877 ± 0.010 [0.820] | **0.983 ± 0.004** [0.957] | 0.975 ± 0.006 [0.969] |
| Image patch | 0.5 | 0.516 ± 0.007 [0.476] | 0.330 ± 0.008 [0.316] | **0.632 ± 0.005** [0.613] |
| Image patch | 0.1 | 0.206 ± 0.004 [0.201] | 0.122 ± 0.002 [0.112] | **0.236 ± 0.021** [0.229] |
| Image occlusion | 0.5 | 0.311 ± 0.003 [0.284] | 0.136 ± 0.018 [0.130] | **0.381 ± 0.033** [0.355] |
| Image occlusion | 0.1 | 0.108 ± 0.001 [0.108] | 0.100 ± 0.000 [0.100] | 0.110 ± 0.002 [0.110] |
| Audio, full cue (aud→img) | 1.0 | 0.881 ± 0.006 [0.853] | **0.975 ± 0.006** [0.972] | 0.960 ± 0.012 [0.955] |
| Audio time mask | 0.5 | 0.673 ± 0.020 [0.644] | 0.496 ± 0.023 [0.480] | **0.806 ± 0.003** [0.796] |
| Audio time mask | 0.1 | 0.335 ± 0.009 [0.308] | 0.143 ± 0.014 [0.138] | **0.402 ± 0.016** [0.395] |
| Audio truncation | 0.5 | 0.811 ± 0.005 [0.771] | 0.714 ± 0.012 [0.706] | **0.891 ± 0.004** [0.880] |
| Audio truncation | 0.1 | 0.238 ± 0.019 [0.223] | 0.139 ± 0.022 [0.127] | 0.248 ± 0.024 [0.222] |

Against `linear_degtrained`, `infonce_degtrained` wins clearly on full cues (0.975 vs 0.877,
0.960 vs 0.881), at r = 0.5 (+0.07 to +0.13) and on audio time mask r = 0.1 (+0.07). At r = 0.1 it
ties within noise on image occlusion and audio truncation (gaps smaller than one std) and is
borderline on image patch (+0.03, std 0.021). **It is now the bar the core must beat.** Caveat for the
writeup: part of the gain is the retrieval decode. It returns a soft average of clean train items,
which pulls each prediction toward a class prototype, a clean-up step the ridge map lacks.
`--decode ridge` isolates that effect (not yet run).
- [ ] DEQ via `jaxopt.Broyden` (proposal's Alternative A)
- [ ] Echo State Network (proposal's Alternative B)

## E. Evaluation & writeup

- [ ] Degradation curves for all methods on the same protocol
- [ ] Reconstruction examples (listenable audio, viewable images)
- [ ] Ablations: symmetric vs plain nudging, energy function variants
- [ ] Writeup, including the stated limitations below

---

## F. Infrastructure & conventions

- [x] Embedding pipeline, HF dataset, env template
- [x] Experiment tracking (see below)
- [x] Shared data API (`associative_learning.data`) + training template
- [x] Test suite (`tests/`, 12 fast checks) and lint (`ruff`)
- [ ] Result comparison script (`results/*.json` → tables/plots)

### Testing

```bash
uv run pytest        # fast, no GPU, no network (skips data checks if not downloaded)
uv run ruff check .  # lint
```

`tests/test_sanity.py` guards invariants already broken once: mask padding on,
don't use `pooler_output`, the split is speaker-disjoint and gender-balanced, pairs are
digit-matched. Add a test when you fix a bug; several of these exist for exactly that reason.

### Experiment tracking — how we all log to one place

Two mechanisms, deliberately separate:

| | Tool | Purpose | Survives without |
|---|---|---|---|
| Live runs | **wandb** | Watch training, compare hyperparameters, sweeps | nothing — opt-in |
| Final numbers | **`results/*.json`** | The comparison tables in the writeup | account, network, dashboard |

**wandb is optional.** With no `WANDB_API_KEY`, or `WANDB_MODE=disabled`, tracking
silently no-ops and training runs normally. Never block work on it.

```bash
# one-time per person (or set WANDB_API_KEY in .env)
uv run wandb login
```

`WANDB_ENTITY` and `WANDB_PROJECT` are **fixed team-wide** (`associative-learning` /
`eq_prop`) so every run lands in one dashboard. Don't change them.

Per-experiment values are passed at launch, not edited into `.env`:

```bash
uv run train_core.py --group beta-sweep --tag <yourname> --tag core
```

- `group` = one experiment or sweep (so seeds/runs of a config collapse together)
- `tags` = your name + workstream, so runs are filterable by person

**Canonical metric names** live in `src/associative_learning/tracking.py` as `METRIC_*`
constants — use them rather than raw strings. Adding a name is fine; renaming one breaks
comparability across everyone's runs.

Beyond loss/accuracy, log the EqProp-specific diagnostics that reveal failure *before* the
loss does: `iters_free`, `iters_nudged`, `diverged_frac`, `energy_free`, `energy_nudged`,
`grad_signal` (‖s_free − s_nudged‖), `beta`.

**Anything that goes in the writeup must also be written with `save_result()`** — that file
records the config and git sha alongside the numbers, which is what makes a result
reproducible after the run is gone.

---

## Decisions already settled (don't relitigate)

| Decision | Choice | Why |
|---|---|---|
| Target | Robust degraded-cue completion on **unseen** items | Full-cue retrieval is solved by a linear map |
| Audio dataset | AudioMNIST (60 speakers, 48M/12F) | FSDD is all-male; AudioMNIST is what the proposal names |
| Encoders | ViT + AST, **frozen** | Doc-faithful; ResNet-18 scores the same (0.947 vs 0.949) |
| Core state | **Pooled 768-d vectors** | Token-level `W` would be 173 GB vs 9 MB |
| Reconstruction | Trained decoder heads | No pretrained decoder exists for ViT/AST |

## Things we learned the hard way (save yourself the time)

- **Never use `pooler_output`.** Neither checkpoint ships pooler weights — it would be a
  *random* projection. We mean-pool `last_hidden_state`.
- **AST padding must be masked.** Clips are 0.65 s but AST pads to 10.24 s; unmasked pooling is
  94% silence and collapses all clips together (audio probe 0.78 → 0.67).
- **Mean-centre before comparing cosines.** Raw embeddings sit in a narrow cone (+0.66 image /
  +0.87 audio), so raw cosines are meaningless and *not comparable between modalities*.
- **Both shipped dataset splits leak speakers.** We rebuilt ours (48 train / 12 test speakers,
  gender-balanced). The upstream AudioMNIST test set is 8% female.
- **Report against the linear baseline (0.94), not chance (0.10).** Quoting chance would be
  misleading — a single linear layer already aligns the two spaces.

## Known limitations (must appear in the writeup)

- MNIST and AudioMNIST share only a **label**, never an instance — this is *label-mediated*
  association, not true instance-level binding. Genuine pairing would need e.g. Flickr-SoundNet.
- Degradation is **synthetic** (masks/noise), not real sensor failure.
- 10 classes in 768-d is linearly easy; the core's advantage rests on degraded cues, not
  full-cue retrieval.
